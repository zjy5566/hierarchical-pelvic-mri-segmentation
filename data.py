import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset
import nibabel as nib
from scipy.ndimage import zoom, rotate, shift

# === 1. Label Mapping (Prostate-Centric 3-Class) ===
def map_labels(mask_original):
    # L1: Macro Detection
    mask_l1 = (mask_original > 0).astype(np.int64)
    # L2: Risk Zones (0=Bg, 1=Target, 2=Danger)
    mask_l2 = np.zeros_like(mask_original)
    mask_l2[np.isin(mask_original, [4, 5])] = 1
    mask_l2[np.isin(mask_original, [7, 8])] = 2
    # L3: Fine Anatomy (0=Bg, 1=TZ, 2=CG)
    mask_l3 = np.zeros_like(mask_original)
    mask_l3[mask_original == 4] = 1
    mask_l3[mask_original == 5] = 2
    return mask_l1, mask_l2, mask_l3

# === 2. Augmentation Helper (Scipy) ===
def apply_augmentation(img, mask):
    # 1. Random Rotation
    angle = np.random.uniform(-5, 5)
    img = rotate(img, angle, reshape=False, order=1, mode='nearest')
    mask = rotate(mask, angle, reshape=False, order=0, mode='nearest')
    # 2. Random Translation
    dx = np.random.uniform(-15, 15)
    dy = np.random.uniform(-15, 15)
    img = shift(img, (dx, dy), order=1, mode='nearest')
    mask = shift(mask, (dx, dy), order=0, mode='nearest')
    # 3. Random Scaling
    scale_factor = np.random.uniform(0.9, 1.1)
    img_zoomed = zoom(img, scale_factor, order=1, mode='nearest')
    mask_zoomed = zoom(mask, scale_factor, order=0, mode='nearest')
    # Pad or Crop
    h, w = img.shape
    zh, zw = img_zoomed.shape
    img_out = np.zeros((h, w), dtype=img.dtype)
    mask_out = np.zeros((h, w), dtype=mask.dtype)
    pad_h = (h - zh) // 2
    pad_w = (w - zw) // 2
    if scale_factor < 1.0:
        img_out[pad_h:pad_h+zh, pad_w:pad_w+zw] = img_zoomed
        mask_out[pad_h:pad_h+zh, pad_w:pad_w+zw] = mask_zoomed
    else:
        start_h = (zh - h) // 2
        start_w = (zw - w) // 2
        img_out = img_zoomed[start_h:start_h+h, start_w:start_w+w]
        mask_out = mask_zoomed[start_h:start_h+h, start_w:start_w+w]
    return img_out, mask_out

# === 3. Dataset Class ===
class PelvicDataset(Dataset):
    def __init__(self, data_dir, mode='train', img_size=256, val_split=0.15, test_split=0.15):
        self.mode = mode
        self.img_size = img_size
        search_pattern = os.path.join(data_dir, "**", "*.nii*")
        self.file_list = sorted(glob.glob(search_pattern, recursive=True))
        if len(self.file_list) == 0:
            raise FileNotFoundError(f"No .nii files found in {data_dir}")
        self.images = [f for f in self.file_list if ('image' in os.path.basename(f).lower() or 'img' in os.path.basename(f).lower()) and 'mask' not in os.path.basename(f).lower()]
        self.masks = [f for f in self.file_list if 'mask' in os.path.basename(f).lower() or 'seg' in os.path.basename(f).lower()]
        assert len(self.images) == len(self.masks)
        n_total = len(self.images)
        indices = list(range(n_total))
        np.random.seed(42)
        np.random.shuffle(indices)
        n_test = int(n_total * test_split)
        n_val = int(n_total * val_split)
        if mode == 'test':
            self.indices = indices[:n_test]
        elif mode == 'val':
            self.indices = indices[n_test:n_test+n_val]
        else:
            self.indices = indices[n_test+n_val:]
        if mode == 'train':
            print(f"[{mode.upper()}] Dataset ready: {len(self.indices)} volumes.")
        self.samples = self._scan_slices()

    def _scan_slices(self):
        samples = []
        for idx in self.indices:
            img_path = self.images[idx]
            mask_path = self.masks[idx]
            try:
                proxy_img = nib.load(img_path)
                n_slices = proxy_img.shape[-1]
                if self.mode == 'train':
                    mask_data = nib.load(mask_path).get_fdata()
                    for z in range(n_slices):
                        if np.any(mask_data[:, :, z] > 0):
                            samples.append((idx, z))
                else:
                    for z in range(n_slices):
                        samples.append((idx, z))
            except Exception as e:
                print(f"Skipping {img_path}: {e}")
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        file_idx, slice_idx = self.samples[idx]
        img_obj = nib.load(self.images[file_idx])
        mask_obj = nib.load(self.masks[file_idx])
        img_slice = img_obj.dataobj[..., slice_idx]
        mask_slice = mask_obj.dataobj[..., slice_idx]
        img_slice = np.nan_to_num(img_slice)
        # 1. Resize
        h, w = img_slice.shape
        scale_h = self.img_size / h
        scale_w = self.img_size / w
        img_slice = zoom(img_slice, (scale_h, scale_w), order=1)
        mask_slice = zoom(mask_slice, (scale_h, scale_w), order=0)
        # 2. Augmentation
        if self.mode == 'train':
            if np.random.rand() < 0.8:
                img_slice, mask_slice = apply_augmentation(img_slice, mask_slice)
        # 3. Robust Z-Score Normalization
        lower = np.percentile(img_slice, 0.5)
        upper = np.percentile(img_slice, 99.5)
        img_slice = np.clip(img_slice, lower, upper)
        mean = np.mean(img_slice)
        std = np.std(img_slice)
        if std > 1e-6:
            img_slice = (img_slice - mean) / std
        else:
            img_slice = img_slice - mean
        img_slice = np.clip(img_slice, -5.0, 5.0)
        # 4. Label Mapping
        mask_raw = mask_slice.astype(np.int64)
        mask_l1, mask_l2, mask_l3 = map_labels(mask_raw)
        img_tensor = torch.from_numpy(img_slice).float().unsqueeze(0)
        mask_l1 = torch.from_numpy(mask_l1).long()
        mask_l2 = torch.from_numpy(mask_l2).long()
        mask_l3 = torch.from_numpy(mask_l3).long()
        return img_tensor, (mask_l1, mask_l2, mask_l3)