import os
import time
import datetime
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import random

from data import PelvicDataset
from model import BaseUNet, DeepSupervisionUNet
from utils import HierarchicalConsistencyLoss, ComboLoss, calculate_dice, plot_history

# === Configuration ===
DATA_DIR = './data' 
HISTORY_DIR = './history'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# === Hyperparameters ===
BATCH_SIZE = 16
LR = 1e-4     # 1e-3 5e-4    
EPOCHS = 50      
NUM_WORKERS = 8

# Loss Weights
L1_W = 0.2
L2_W = 0.5 
L3_W = 1.0
CONSISTENCY_W = 1.0

def format_time(seconds):
    return str(datetime.timedelta(seconds=int(seconds)))

def train_epoch(model, loader, optimizer, criterion, epoch_idx, device, is_baseline=False):
    model.train()
    tracker = {
        'loss_total': 0.0, 'loss_l1': 0.0, 'loss_l2': 0.0, 'loss_l3': 0.0,
        'dice_l1': 0.0, 'dice_l2': 0.0, 'dice_l3': 0.0,
        'base_loss': 0.0, 'base_dice': 0.0 
    }
    total_steps = len(loader)
    start_time = time.time()
    
    for step, (imgs, masks) in enumerate(loader):
        imgs = imgs.to(device)
        masks = [m.to(device) for m in masks]
        target_l3 = masks[2]
        
        optimizer.zero_grad()
        outputs = model(imgs)
        
        if is_baseline:
            loss = criterion(outputs, target_l3)
            pred_fine = outputs
            tracker['base_loss'] += loss.item()
            tracker['base_dice'] += calculate_dice(pred_fine, target_l3)
        else:
            loss, sub_losses = criterion(outputs, masks)
            loss_l1, loss_l2, loss_l3 = sub_losses
            pred_l1, pred_l2, pred_l3 = outputs
            
            tracker['loss_total'] += loss.item()
            tracker['loss_l1'] += loss_l1.item()
            tracker['loss_l2'] += loss_l2.item()
            tracker['loss_l3'] += loss_l3.item()
            tracker['dice_l1'] += calculate_dice(pred_l1, masks[0])
            tracker['dice_l2'] += calculate_dice(pred_l2, masks[1])
            tracker['dice_l3'] += calculate_dice(pred_l3, masks[2])

        loss.backward()
        optimizer.step()

        if (step + 1) % 100 == 0:
            elapsed = time.time() - start_time
            speed = (step + 1) / elapsed
            eta = (total_steps - (step + 1)) / speed
            if is_baseline:
                curr_dice = calculate_dice(pred_fine, target_l3)
                print(f"[Ep {epoch_idx+1}] Step {step+1} | Loss: {loss.item():.4f} | Dice: {curr_dice:.4f} | ETA: {format_time(eta)}")
            else:
                curr_dice = calculate_dice(pred_l3, masks[2])
                print(f"[Ep {epoch_idx+1}] Step {step+1} | Loss: {loss.item():.4f} | Dice: {curr_dice:.4f} | ETA: {format_time(eta)}")
            
    avg_tracker = {k: v / total_steps for k, v in tracker.items()}
    epoch_time = time.time() - start_time
    return avg_tracker, epoch_time

def validate_epoch(model, loader, criterion, epoch_idx, device, is_baseline=False):
    model.eval()
    tracker = { 'loss_total': 0.0, 'dice_l3': 0.0 }
    with torch.no_grad():
        for step, (imgs, masks) in enumerate(loader):
            imgs = imgs.to(device)
            masks = [m.to(device) for m in masks]
            target_l3 = masks[2]
            outputs = model(imgs)
            if is_baseline:
                loss = criterion(outputs, target_l3)
                pred_fine = outputs
            else:
                loss, _ = criterion(outputs, masks)
                pred_fine = outputs[2]
            tracker['loss_total'] += loss.item()
            tracker['dice_l3'] += calculate_dice(pred_fine, target_l3)
    avg_loss = tracker['loss_total'] / len(loader)
    avg_dice = tracker['dice_l3'] / len(loader)
    epoch_time = 0 
    return avg_loss, avg_dice, epoch_time

def run_experiment(exp_name, mode, guidance, cons_w):
    full_exp_name = f"{exp_name}_lr{LR}_ep{EPOCHS}"
    print(f"\n{'='*20} Starting: {full_exp_name} {'='*20}")
    
    if not os.path.exists(DATA_DIR):
        print(f"ERROR: Data dir not found at {DATA_DIR}")
        return

    train_set = PelvicDataset(DATA_DIR, mode='train')
    val_set = PelvicDataset(DATA_DIR, mode='val')
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=False)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=False)
    
    is_baseline = (mode == 'baseline')
    if is_baseline:
        model = BaseUNet(n_channels=1, n_classes=3, start_filts=32).to(DEVICE)
        criterion = ComboLoss(n_classes=3).to(DEVICE)
    else:
        model = DeepSupervisionUNet(n_channels=1, start_filts=32, use_guidance=guidance).to(DEVICE)
        criterion = HierarchicalConsistencyLoss(weights=[L1_W, L2_W, L3_W], consistency_weight=cons_w).to(DEVICE)
        
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)
    
    history = {'train_loss': [], 'train_fine_dice': [], 'val_loss': [], 'val_fine_dice': []}
    best_dice = 0.0
    save_path = os.path.join(HISTORY_DIR, f"{full_exp_name}_best.pth")
    os.makedirs(HISTORY_DIR, exist_ok=True)
    total_start_time = time.time()

    for epoch in range(EPOCHS):
        t_metrics, t_time = train_epoch(model, train_loader, optimizer, criterion, epoch, DEVICE, is_baseline)
        v_loss, v_dice, v_time = validate_epoch(model, val_loader, criterion, epoch, DEVICE, is_baseline)
        scheduler.step(v_dice)
        
        if is_baseline:
            history['train_loss'].append(t_metrics['base_loss'])
            history['train_fine_dice'].append(t_metrics['base_dice'])
        else:
            history['train_loss'].append(t_metrics['loss_total'])
            history['train_fine_dice'].append(t_metrics['dice_l3'])
        history['val_loss'].append(v_loss)
        history['val_fine_dice'].append(v_dice)
        
        print(f"\n>>> {full_exp_name} | Ep {epoch+1}/{EPOCHS} <<<")
        if is_baseline:
             print(f"Train | Base Loss: {t_metrics['base_loss']:.4f} | Base Dice: {t_metrics['base_dice']:.4f}")
        else:
            print(f"Train | Total Loss: {t_metrics['loss_total']:.4f} | L3 Dice: {t_metrics['dice_l3']:.4f}")
        print(f"Val   | Loss: {v_loss:.4f} | Dice: {v_dice:.4f} | LR: {optimizer.param_groups[0]['lr']:.2e}")
        
        if v_dice > best_dice:
            best_dice = v_dice
            torch.save(model.state_dict(), save_path)
            print(">>> Best model saved!")
        print("-" * 40)
            
    total_duration = time.time() - total_start_time
    print(f"{full_exp_name} Finished. Total Time: {format_time(total_duration)}")
    plot_history(history, HISTORY_DIR, full_exp_name)

if __name__ == "__main__":
    experiments = [
        ('M0_Baseline', 'baseline', False, 0.0),
        # ('M1_Implicit', 'proposed', False, 0.0),
        # ('M2_Guided',   'proposed', True,  0.0),
        # ('M3_Proposed', 'proposed', True,  CONSISTENCY_W),
    ]
    for exp in experiments:
        run_experiment(*exp)
    print("\nAll experiments completed.")