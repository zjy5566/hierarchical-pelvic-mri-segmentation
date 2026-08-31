import os
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

CLASS_NAMES = {
    1: {0: 'BG', 1: 'Foreground'},
    2: {0: 'BG', 1: 'Target', 2: 'Danger'},
    3: {0: 'BG', 1: 'TZ', 2: 'CG'},
}
CLASS_NAMES_L3 = CLASS_NAMES[3]


def seed_everything(seed=42):
    """Seed Python, NumPy, and PyTorch for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, 'cudnn'):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def seed_worker(worker_id):
    """Give each DataLoader worker a deterministic NumPy/Python RNG state."""
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def compute_per_class_metrics(pred_logits, target, n_classes=None):
    available_classes = pred_logits.shape[1]
    if n_classes is None:
        n_classes = available_classes
    if n_classes != available_classes:
        raise ValueError(
            f"Requested {n_classes} metric classes for logits with "
            f"{available_classes} channels"
        )
    pred = torch.argmax(pred_logits, dim=1)
    smooth = 1e-5
    dice_per_class = {}
    iou_per_class = {}
    
    for c in range(n_classes):
        p = (pred == c).float()
        t = (target == c).float()
        intersection = (p * t).sum()
        union_dice = p.sum() + t.sum()
        union_iou = p.sum() + t.sum() - intersection
        
        dice = (2. * intersection + smooth) / (union_dice + smooth)
        iou = (intersection + smooth) / (union_iou + smooth)
        
        dice_per_class[c] = dice.item()
        iou_per_class[c] = iou.item()
        
    return dice_per_class, iou_per_class

def calculate_dice(pred_logits, target):
    """Macro Dice for monitoring training."""
    pred = torch.argmax(pred_logits, dim=1)
    smooth = 1e-5
    dice_scores = []
    classes = range(1, pred_logits.shape[1]) 
    for c in classes:
        p = (pred == c).float()
        t = (target == c).float()
        intersection = (p * t).sum()
        union = p.sum() + t.sum()
        dice = (2. * intersection + smooth) / (union + smooth)
        dice_scores.append(dice.item())
    return np.mean(dice_scores) if len(dice_scores) > 0 else 0.0

class FocalLoss(nn.Module):
    def __init__(self, alpha=1, gamma=2, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        if self.reduction == 'mean': return focal_loss.mean()
        else: return focal_loss.sum()

class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-5):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, logits, targets, n_classes):
        probs = F.softmax(logits, dim=1)
        targets_one_hot = F.one_hot(targets, num_classes=n_classes).permute(0, 3, 1, 2).float()
        intersection = (probs * targets_one_hot).sum(dim=(2, 3))
        union = probs.sum(dim=(2, 3)) + targets_one_hot.sum(dim=(2, 3))
        dice = 2.0 * intersection / (union + self.smooth)
        return 1.0 - dice.mean()

class ComboLoss(nn.Module):
    def __init__(self, n_classes=3):
        super(ComboLoss, self).__init__()
        self.n_classes = n_classes
        self.focal = FocalLoss(gamma=2.0)
        self.dice = DiceLoss()
        
    def forward(self, logits, target):
        return self.focal(logits, target) + self.dice(logits, target, self.n_classes)

class HierarchicalConsistencyLoss(nn.Module):
    def __init__(self, weights=None, consistency_weight=1.0):
        super(HierarchicalConsistencyLoss, self).__init__()
        if weights is None:
            weights = (0.2, 0.5, 1.0)
        if len(weights) != 3:
            raise ValueError("weights must contain exactly three level weights")
        self.weights = tuple(float(weight) for weight in weights)
        if any(weight < 0 for weight in self.weights):
            raise ValueError("level weights must be non-negative")
        self.cons_w = float(consistency_weight)
        if self.cons_w < 0:
            raise ValueError("consistency_weight must be non-negative")
        self.loss_l1 = DiceLoss()
        self.loss_l2 = ComboLoss(n_classes=3)
        self.loss_l3 = ComboLoss(n_classes=3)

    def forward(self, outputs, targets):
        l1 = self.loss_l1(outputs[0], targets[0], 2)
        l2 = self.loss_l2(outputs[1], targets[1])
        l3 = self.loss_l3(outputs[2], targets[2])
        
        base_total = (self.weights[0] * l1 + 
                      self.weights[1] * l2 + 
                      self.weights[2] * l3)

        cons_loss = 0.0
        if self.cons_w > 0:
            p2 = F.softmax(outputs[1], dim=1) 
            p3 = F.softmax(outputs[2], dim=1) 
            p3_prostate_sum = p3[:, 1] + p3[:, 2] 
            p2_target = p2[:, 1]
            cons_loss = torch.mean((p3_prostate_sum - p2_target) ** 2)

        return base_total + self.cons_w * cons_loss, (l1, l2, l3)

def plot_history(history, save_dir, filename_prefix):
    epochs = range(1, len(history['train_loss']) + 1)
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history['train_loss'], label='Train Loss')
    plt.plot(epochs, history['val_loss'], label='Val Loss')
    plt.title('Loss')
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history['train_fine_dice'], label='Train L3 Dice')
    plt.plot(epochs, history['val_fine_dice'], label='Val L3 Dice')
    plt.title('Dice Score')
    plt.legend()
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    plt.savefig(os.path.join(save_dir, f"{filename_prefix}_metrics.png"))
    plt.close()

def visualize_comparison(samples, save_path):
    """
    Visualizes Input, GT, and Multiple Model Predictions.
    Uses Alpha Blending (Overlay) for masks onto the image.
    Color Scheme:
    - 0: Transparent
    - 1: Red (TZ)
    - 2: Cyan (CG)
    """
    n_samples = len(samples)
    if n_samples == 0: return

    # Dynamically determine keys to plot (excluding img and gt)
    model_keys = [k for k in samples[0].keys() if k not in ['img', 'gt']]
    num_cols = 2 + len(model_keys) # Input + GT + Models...
    
    # Adjust figure size based on columns
    fig, axes = plt.subplots(n_samples, num_cols, figsize=(3*num_cols, 3*n_samples))
    
    # === UNIFIED COLOR MAP ===
    colors = [(0,0,0,0), (1,0,0,0.5), (0,1,1,0.5)] 
    cmap_overlay = ListedColormap(colors)
    
    # Helper to get ax safely
    def get_ax(row, col):
        if n_samples == 1: return axes[col]
        return axes[row, col]

    for i, sample in enumerate(samples):
        # Normalize image to 0-1 for display
        img = sample['img'].squeeze().cpu().numpy()
        img_min = img.min()
        img_range = img.max() - img_min
        if img_range > 0:
            img = (img - img_min) / img_range
        else:
            img = np.zeros_like(img, dtype=np.float32)
        
        gt = sample['gt'].squeeze().cpu().numpy()
        
        # 1. Input Image
        ax0 = get_ax(i, 0)
        ax0.imshow(img, cmap='gray')
        ax0.axis('off')
        if i==0: ax0.set_title("Input Image", fontsize=10)
        
        # 2. GT Overlay
        ax1 = get_ax(i, 1)
        ax1.imshow(img, cmap='gray')
        ax1.imshow(gt, cmap=cmap_overlay, vmin=0, vmax=2, interpolation='nearest')
        ax1.axis('off')
        if i==0: ax1.set_title("Ground Truth", fontsize=10)
        
        # 3. Model Predictions (Dynamic Columns)
        for col_idx, model_name in enumerate(model_keys, start=2):
            pred = sample[model_name].squeeze().cpu().numpy()
            ax = get_ax(i, col_idx)
            ax.imshow(img, cmap='gray')
            ax.imshow(pred, cmap=cmap_overlay, vmin=0, vmax=2, interpolation='nearest')
            ax.axis('off')
            if i==0: ax.set_title(model_name, fontsize=10)
            
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Visualization saved to {save_path}")
