"""Dataset discovery, validation, preprocessing, and label mapping."""

from __future__ import annotations

import re
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from scipy.ndimage import rotate, shift, zoom
from torch.utils.data import Dataset


_NIFTI_SUFFIXES = (".nii", ".nii.gz")
_ROLE_WORDS = (
    "image",
    "images",
    "img",
    "mask",
    "masks",
    "seg",
    "segs",
    "segment",
    "segments",
    "segmentation",
    "segmentations",
    "label",
    "labels",
)
_ROLE_TOKEN_RE = re.compile(
    rf"(?:^|[_.\-])(?:{'|'.join(_ROLE_WORDS)})(?=$|[_.\-])",
    re.IGNORECASE,
)


def map_labels(mask_original):
    """Map the original eight-label ontology to the three learning levels."""
    mask_l1 = (mask_original > 0).astype(np.int64)
    mask_l2 = np.zeros_like(mask_original, dtype=np.int64)
    mask_l2[np.isin(mask_original, [4, 5])] = 1
    mask_l2[np.isin(mask_original, [7, 8])] = 2
    mask_l3 = np.zeros_like(mask_original, dtype=np.int64)
    mask_l3[mask_original == 4] = 1
    mask_l3[mask_original == 5] = 2
    return mask_l1, mask_l2, mask_l3


def apply_augmentation(img, mask, rng=None):
    """Apply the original paired 2D augmentation using a supplied RNG."""
    rng = np.random if rng is None else rng

    angle = rng.uniform(-5, 5)
    img = rotate(img, angle, reshape=False, order=1, mode="nearest")
    mask = rotate(mask, angle, reshape=False, order=0, mode="nearest")

    dx = rng.uniform(-15, 15)
    dy = rng.uniform(-15, 15)
    img = shift(img, (dx, dy), order=1, mode="nearest")
    mask = shift(mask, (dx, dy), order=0, mode="nearest")

    scale_factor = rng.uniform(0.9, 1.1)
    img_zoomed = zoom(img, scale_factor, order=1, mode="nearest")
    mask_zoomed = zoom(mask, scale_factor, order=0, mode="nearest")

    h, w = img.shape
    zh, zw = img_zoomed.shape
    img_out = np.zeros((h, w), dtype=img.dtype)
    mask_out = np.zeros((h, w), dtype=mask.dtype)
    pad_h = (h - zh) // 2
    pad_w = (w - zw) // 2
    if scale_factor < 1.0:
        img_out[pad_h : pad_h + zh, pad_w : pad_w + zw] = img_zoomed
        mask_out[pad_h : pad_h + zh, pad_w : pad_w + zw] = mask_zoomed
    else:
        start_h = (zh - h) // 2
        start_w = (zw - w) // 2
        img_out = img_zoomed[start_h : start_h + h, start_w : start_w + w]
        mask_out = mask_zoomed[start_h : start_h + h, start_w : start_w + w]
    return img_out, mask_out


def _strip_nifti_suffix(filename: str) -> str:
    lower = filename.lower()
    for suffix in _NIFTI_SUFFIXES:
        if lower.endswith(suffix):
            return filename[: -len(suffix)]
    return filename


def _is_ignored_path(path: Path) -> bool:
    """Ignore macOS metadata without attempting to parse it as NIfTI."""
    return path.name.startswith("._") or "__MACOSX" in path.parts


def _role_from_text(text: str):
    """Return image/mask for an explicit filename or directory role marker."""
    lower = text.lower()
    tokens = {token for token in re.split(r"[_.\-]+", lower) if token}
    has_image = bool(tokens.intersection({"image", "images", "img"}))
    has_mask = bool(
        tokens.intersection(
            {
                "mask",
                "masks",
                "seg",
                "segs",
                "segment",
                "segments",
                "segmentation",
                "segmentations",
                "label",
                "labels",
            }
        )
    )
    has_image = has_image or bool(re.fullmatch(r"images?(?:tr|ts)?", lower))
    has_mask = has_mask or bool(
        re.fullmatch(r"(?:masks?|labels?|segs?|segmentations?)(?:tr|ts)?", lower)
    )
    if has_image and has_mask:
        raise ValueError(f"Ambiguous image/mask role marker in '{text}'")
    if has_image:
        return "image"
    if has_mask:
        return "mask"
    return None


def _classify_path(path: Path, root: Path):
    """Classify a NIfTI path using its filename first, then its directories."""
    stem_role = _role_from_text(_strip_nifti_suffix(path.name))
    if stem_role:
        return stem_role

    roles = {
        role
        for part in path.relative_to(root).parent.parts
        if (role := _role_from_text(part)) is not None
    }
    if len(roles) > 1:
        raise ValueError(f"Conflicting image/mask directory markers for '{path}'")
    return next(iter(roles), None)


def _normalise_key_component(component: str) -> str:
    component = _ROLE_TOKEN_RE.sub("_", component.lower())
    component = re.sub(
        r"^(?:image|img|mask|seg(?:mentation)?|label)(?=(?:case)?\d)",
        "",
        component,
    )
    return re.sub(r"[_.\-]+", "_", component).strip("_")


def _case_key(path: Path, root: Path) -> str:
    """Build a stable key while discarding image/mask role components."""
    relative = path.relative_to(root)
    components = []
    for part in relative.parent.parts:
        if _role_from_text(part) is not None:
            continue
        normalised = _normalise_key_component(part)
        if normalised:
            components.append(normalised)

    stem = _normalise_key_component(_strip_nifti_suffix(relative.name))
    if stem:
        components.append(stem)
    if not components:
        raise ValueError(f"Could not derive a case ID from '{path}'")
    return "/".join(components)


def discover_pairs(data_dir):
    """Discover and pair image/mask volumes by normalized case ID.

    AppleDouble and ``__MACOSX`` files are ignored. Duplicate, unclassified,
    or unmatched volumes raise a descriptive error rather than being paired by
    independently sorted positions.
    """
    root = Path(data_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Data directory not found: {root}")

    candidates = sorted(
        path
        for path in root.rglob("*")
        if path.is_file()
        and path.name.lower().endswith(_NIFTI_SUFFIXES)
        and not _is_ignored_path(path)
    )
    if not candidates:
        raise FileNotFoundError(f"No NIfTI files found in {root}")

    by_role = {"image": {}, "mask": {}}
    unclassified = []
    for path in candidates:
        role = _classify_path(path, root)
        if role is None:
            unclassified.append(str(path.relative_to(root)))
            continue
        key = _case_key(path, root)
        if key in by_role[role]:
            previous = by_role[role][key]
            raise ValueError(
                f"Duplicate {role} for case '{key}': '{previous}' and '{path}'"
            )
        by_role[role][key] = path

    if unclassified:
        preview = ", ".join(unclassified[:5])
        extra = " ..." if len(unclassified) > 5 else ""
        raise ValueError(
            "NIfTI files must contain an image/img or mask/seg/label role "
            f"marker in their filename or parent directory: {preview}{extra}"
        )

    image_keys = set(by_role["image"])
    mask_keys = set(by_role["mask"])
    if image_keys != mask_keys:
        missing_masks = sorted(image_keys - mask_keys)
        missing_images = sorted(mask_keys - image_keys)
        details = []
        if missing_masks:
            details.append(f"missing masks for {missing_masks[:5]}")
        if missing_images:
            details.append(f"missing images for {missing_images[:5]}")
        raise ValueError("Unmatched NIfTI cases: " + "; ".join(details))

    return [
        (key, by_role["image"][key], by_role["mask"][key])
        for key in sorted(image_keys)
    ]


def _validate_pair(case_id: str, image_path: Path, mask_path: Path):
    """Validate the geometry available in the two NIfTI headers."""
    try:
        image = nib.load(str(image_path))
        mask = nib.load(str(mask_path))
    except Exception as exc:
        raise ValueError(f"Could not read case '{case_id}': {exc}") from exc

    if len(image.shape) != 3 or len(mask.shape) != 3:
        raise ValueError(
            f"Case '{case_id}' must contain two 3D volumes; got "
            f"image {image.shape} and mask {mask.shape}"
        )
    if image.shape != mask.shape:
        raise ValueError(
            f"Shape mismatch for case '{case_id}': image {image.shape}, "
            f"mask {mask.shape}"
        )
    if not np.allclose(image.affine, mask.affine, rtol=1e-5, atol=1e-4):
        raise ValueError(f"Affine mismatch for case '{case_id}'")


class PelvicDataset(Dataset):
    """Slice-based view of paired pelvic MRI and annotation volumes."""

    def __init__(
        self,
        data_dir,
        mode="train",
        img_size=256,
        val_split=0.15,
        test_split=0.15,
        seed=42,
    ):
        if mode not in {"train", "val", "test"}:
            raise ValueError("mode must be one of: train, val, test")
        if val_split < 0 or test_split < 0 or val_split + test_split >= 1:
            raise ValueError("val_split and test_split must be non-negative and sum to < 1")
        if img_size <= 0:
            raise ValueError("img_size must be positive")

        self.mode = mode
        self.img_size = int(img_size)
        self.seed = int(seed)
        self.pairs = discover_pairs(data_dir)
        for case_id, image_path, mask_path in self.pairs:
            _validate_pair(case_id, image_path, mask_path)

        self.case_ids = [case_id for case_id, _, _ in self.pairs]
        self.images = [str(image_path) for _, image_path, _ in self.pairs]
        self.masks = [str(mask_path) for _, _, mask_path in self.pairs]

        n_total = len(self.pairs)
        indices = np.arange(n_total)
        # RandomState preserves the original seed-42 case ordering without
        # mutating NumPy's process-wide augmentation RNG.
        np.random.RandomState(self.seed).shuffle(indices)
        n_test = int(n_total * test_split)
        n_val = int(n_total * val_split)
        if mode == "test":
            self.indices = indices[:n_test].tolist()
        elif mode == "val":
            self.indices = indices[n_test : n_test + n_val].tolist()
        else:
            self.indices = indices[n_test + n_val :].tolist()

        if not self.indices:
            raise ValueError(
                f"The {mode} split is empty for {n_total} cases. Add more paired "
                "volumes or adjust val_split/test_split."
            )
        print(f"[{mode.upper()}] Dataset ready: {len(self.indices)} volumes.")
        self.samples = self._scan_slices()
        if not self.samples:
            raise ValueError(f"The {mode} split contains no usable slices")

    def _scan_slices(self):
        samples = []
        for idx in self.indices:
            image_path = self.images[idx]
            mask_path = self.masks[idx]
            image = nib.load(image_path)
            n_slices = image.shape[-1]
            if self.mode == "train":
                mask_data = np.asanyarray(nib.load(mask_path).dataobj)
                for z in range(n_slices):
                    if np.any(mask_data[:, :, z] > 0):
                        samples.append((idx, z))
            else:
                samples.extend((idx, z) for z in range(n_slices))
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        file_idx, slice_idx = self.samples[idx]
        image = nib.load(self.images[file_idx])
        mask = nib.load(self.masks[file_idx])
        img_slice = np.asanyarray(image.dataobj[..., slice_idx])
        mask_slice = np.asanyarray(mask.dataobj[..., slice_idx])
        img_slice = np.nan_to_num(img_slice)

        h, w = img_slice.shape
        img_slice = zoom(
            img_slice,
            (self.img_size / h, self.img_size / w),
            order=1,
        )
        mask_slice = zoom(
            mask_slice,
            (self.img_size / h, self.img_size / w),
            order=0,
        )

        if self.mode == "train" and np.random.rand() < 0.8:
            img_slice, mask_slice = apply_augmentation(img_slice, mask_slice)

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

        mask_raw = mask_slice.astype(np.int64)
        mask_l1, mask_l2, mask_l3 = map_labels(mask_raw)
        img_tensor = torch.from_numpy(np.asarray(img_slice)).float().unsqueeze(0)
        return img_tensor, (
            torch.from_numpy(mask_l1).long(),
            torch.from_numpy(mask_l2).long(),
            torch.from_numpy(mask_l3).long(),
        )
