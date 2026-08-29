import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import random

from data import PelvicDataset
from model import BaseUNet, DeepSupervisionUNet
from utils import (
    calculate_dice, 
    compute_per_class_metrics, 
    visualize_comparison, 
    CLASS_NAMES_L3
)

# === Configuration ===
DATA_DIR = './data'
HISTORY_DIR = './history'
TEST_SAVE_DIR = './test_results'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

if not os.path.exists(TEST_SAVE_DIR):
    os.makedirs(TEST_SAVE_DIR)

def load_model(exp_name, mode, guidance, lr=1e-4, epochs=50):
    """Helper to load a model and return it."""
    full_exp_name = f"{exp_name}_lr{lr}_ep{epochs}"
    model_path = os.path.join(HISTORY_DIR, f"{full_exp_name}_best.pth")
    
    if not os.path.exists(model_path):
        print(f"Warning: Model checkpoint not found at {model_path}")
        return None

    # Init Architecture
    if mode == 'baseline':
        model = BaseUNet(n_channels=1, n_classes=3, start_filts=32).to(DEVICE)
    else:
        model = DeepSupervisionUNet(n_channels=1, start_filts=32, use_guidance=guidance).to(DEVICE)

    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()
    return model

def run_quantitative_eval(exp_name, mode, guidance, lr, epochs):
    """
    Runs quantitative evaluation (Metrics Calculation) for a SINGLE model.
    Prints detailed tables for all hierarchy levels.
    """
    full_exp_name = f"{exp_name}_lr{lr}_ep{epochs}"
    print(f"\n{'='*20} Quantitative Eval: {full_exp_name} {'='*20}")
    
    model = load_model(exp_name, mode, guidance, lr, epochs)
    if model is None: return

    # Data
    test_set = PelvicDataset(DATA_DIR, mode='test')
    test_loader = DataLoader(test_set, batch_size=1, shuffle=False, num_workers=4)

    # Determine Levels
    levels = [3] if mode == 'baseline' else [1, 2, 3]
    
    # Metrics Container: {level: {class: {'dice': [], 'iou': []}}}
    metrics = {lvl: {c: {'dice': [], 'iou': []} for c in range(3)} for lvl in levels}

    with torch.no_grad():
        for i, (imgs, masks) in enumerate(tqdm(test_loader, desc="Evaluating")):
            imgs = imgs.to(DEVICE)
            masks = [m.to(DEVICE) for m in masks]
            
            outputs = model(imgs)
            
            # Format outputs
            if mode == 'baseline':
                preds_list = [outputs]
                targets_list = [masks[2]]
            else:
                preds_list = outputs # [L1, L2, L3]
                targets_list = masks

            # Calculate metrics per level
            for idx, lvl in enumerate(levels):
                pred = preds_list[idx]
                target = targets_list[idx]
                d_dict, i_dict = compute_per_class_metrics(pred, target, n_classes=3)
                
                for c in range(3):
                    metrics[lvl][c]['dice'].append(d_dict[c])
                    metrics[lvl][c]['iou'].append(i_dict[c])

    # Print Report
    print(f"\n>>> Test Report: {full_exp_name} <<<")
    for lvl in levels:
        print(f"\n--- Hierarchy Level L{lvl} ---")
        print(f"{'Class Name':<15} | {'Dice':<10} | {'IoU':<10}")
        print("-" * 45)
        
        mDice_fg, mIoU_fg = [], []
        for c in range(3):
            avg_dice = np.mean(metrics[lvl][c]['dice'])
            avg_iou = np.mean(metrics[lvl][c]['iou'])
            c_name = CLASS_NAMES_L3[c] if lvl == 3 else f"L{lvl}_Class_{c}"
            
            print(f"{c_name:<15} | {avg_dice:.4f}     | {avg_iou:.4f}")
            if c > 0:
                mDice_fg.append(avg_dice)
                mIoU_fg.append(avg_iou)
        
        print("-" * 45)
        print(f"{'mDice (FG)':<15} | {np.mean(mDice_fg):.4f}")
        print(f"{'mIoU (FG)':<15} | {np.mean(mIoU_fg):.4f}")

def run_qualitative_viz(configs, lr, epochs, num_samples=10):
    """
    Runs qualitative visualization.
    Loads ALL models, picks RANDOM slices, and plots them side-by-side.
    Overlay ONLY the final Level 3 result.
    """
    print(f"\n{'='*20} Generating Visual Comparison (All Models) {'='*20}")
    
    # 1. Load All Models
    models = {}
    for name, mode, guidance in configs:
        m = load_model(name, mode, guidance, lr, epochs)
        if m:
            models[name] = m # Store model with exp name as key

    if not models:
        print("No models loaded for visualization.")
        return

    # 2. Pick Random Samples
    test_set = PelvicDataset(DATA_DIR, mode='test')
    total_len = len(test_set)
    indices = random.sample(range(total_len), num_samples) if total_len > num_samples else list(range(total_len))
    
    samples_to_plot = []

    # 3. Inference Loop
    with torch.no_grad():
        for idx in indices:
            img, masks = test_set[idx]
            img = img.unsqueeze(0).to(DEVICE)
            gt_l3 = masks[2].to(DEVICE) # Only care about L3 GT
            
            # Base data dictionary
            res_dict = {
                'img': img,
                'gt': gt_l3
            }
            
            # Predict with each model
            for name, model in models.items():
                outputs = model(img)
                
                # Extract L3 prediction
                if isinstance(outputs, tuple): # Proposed (tuple of 3 levels)
                    pred_l3_logits = outputs[2] 
                else: # Baseline (single tensor)
                    pred_l3_logits = outputs
                
                pred_mask = torch.argmax(pred_l3_logits, dim=1)
                
                # Simplify name for plot title (e.g. "M0_Baseline" -> "M0")
                short_name = name.split('_')[0] + "_" + name.split('_')[1]
                res_dict[short_name] = pred_mask
            
            samples_to_plot.append(res_dict)

    # 4. Save Plot
    save_filename = f"Comparison_Overlay_lr{lr}_ep{epochs}.png"
    save_path = os.path.join(TEST_SAVE_DIR, save_filename)
    visualize_comparison(samples_to_plot, save_path)

if __name__ == "__main__":
    # Settings (Must match training)
    LR = 1e-4
    EPOCHS = 50
    
    # Experiment Configs: (Name, Mode, Guidance)
    test_configs = [
        ('M0_Baseline', 'baseline', False),
        # ('M1_Implicit', 'proposed', False),
        # ('M2_Guided',   'proposed', True),
        # ('M3_Proposed', 'proposed', True)
    ]
    
    # Step 1: Quantitative Evaluation (Metrics Table for EACH model)
    # This ensures no results are omitted.
    for name, mode, guide in test_configs:
        run_quantitative_eval(name, mode, guide, LR, EPOCHS)
        
    # Step 2: Qualitative Visualization (Overlay comparison of ALL models)
    # Random 10 slices, L3 overlay only.
    run_qualitative_viz(test_configs, LR, EPOCHS, num_samples=10)