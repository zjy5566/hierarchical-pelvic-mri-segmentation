"""Evaluate trained models and render qualitative L3 comparisons."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data import PelvicDataset
from model import BaseUNet, DeepSupervisionUNet
from utils import (
    CLASS_NAMES,
    compute_per_class_metrics,
    seed_everything,
    seed_worker,
    visualize_comparison,
)


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EXPERIMENTS = {
    "M0_Baseline": ("baseline", False),
    "M1_Implicit": ("proposed", False),
    "M2_Guided": ("proposed", True),
    "M3_Proposed": ("proposed", True),
}
LEVEL_CLASS_COUNTS = {1: 2, 2: 3, 3: 3}


def _loader(dataset, batch_size, workers, seed):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        worker_init_fn=seed_worker,
        generator=generator,
    )


def load_model(
    exp_name,
    mode,
    guidance,
    history_dir,
    device=DEVICE,
    lr=1e-4,
    epochs=50,
):
    """Load one trained model, or return ``None`` if its checkpoint is absent."""
    full_exp_name = f"{exp_name}_lr{lr}_ep{epochs}"
    model_path = Path(history_dir) / f"{full_exp_name}_best.pth"
    if not model_path.is_file():
        print(f"Warning: model checkpoint not found at {model_path}")
        return None

    if mode == "baseline":
        model = BaseUNet(n_channels=1, n_classes=3, start_filts=32).to(device)
    else:
        model = DeepSupervisionUNet(
            n_channels=1,
            start_filts=32,
            use_guidance=guidance,
        ).to(device)

    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def run_quantitative_eval(
    exp_name,
    mode,
    guidance,
    *,
    data_dir,
    history_dir,
    lr,
    epochs,
    batch_size=1,
    workers=0,
    seed=42,
    device=DEVICE,
):
    """Print per-class Dice and IoU with each level's true class count."""
    full_exp_name = f"{exp_name}_lr{lr}_ep{epochs}"
    print(f"\n{'=' * 20} Quantitative Eval: {full_exp_name} {'=' * 20}")

    model = load_model(
        exp_name,
        mode,
        guidance,
        history_dir,
        device=device,
        lr=lr,
        epochs=epochs,
    )
    if model is None:
        return None

    test_set = PelvicDataset(data_dir, mode="test", seed=seed)
    test_loader = _loader(test_set, batch_size, workers, seed)
    levels = [3] if mode == "baseline" else [1, 2, 3]
    metrics = {
        level: {
            class_id: {"dice": [], "iou": []}
            for class_id in range(LEVEL_CLASS_COUNTS[level])
        }
        for level in levels
    }

    with torch.no_grad():
        for imgs, masks in tqdm(test_loader, desc="Evaluating"):
            imgs = imgs.to(device)
            masks = [mask.to(device) for mask in masks]
            outputs = model(imgs)

            if mode == "baseline":
                predictions = [outputs]
                targets = [masks[2]]
            else:
                predictions = list(outputs)
                targets = masks

            for prediction, target, level in zip(predictions, targets, levels):
                n_classes = LEVEL_CLASS_COUNTS[level]
                # Preserve slice-wise reporting regardless of evaluation batch
                # size. Computing one score across the whole batch and then
                # averaging batches would otherwise make the result depend on
                # how slices happened to be grouped.
                for sample_index in range(prediction.shape[0]):
                    dice, iou = compute_per_class_metrics(
                        prediction[sample_index : sample_index + 1],
                        target[sample_index : sample_index + 1],
                        n_classes=n_classes,
                    )
                    for class_id in range(n_classes):
                        metrics[level][class_id]["dice"].append(dice[class_id])
                        metrics[level][class_id]["iou"].append(iou[class_id])

    print(f"\n>>> Test Report: {full_exp_name} <<<")
    for level in levels:
        print(f"\n--- Hierarchy Level L{level} ---")
        print(f"{'Class Name':<15} | {'Dice':<10} | {'IoU':<10}")
        print("-" * 45)

        foreground_dice = []
        foreground_iou = []
        for class_id in range(LEVEL_CLASS_COUNTS[level]):
            avg_dice = np.mean(metrics[level][class_id]["dice"])
            avg_iou = np.mean(metrics[level][class_id]["iou"])
            class_name = CLASS_NAMES[level][class_id]
            print(f"{class_name:<15} | {avg_dice:.4f}     | {avg_iou:.4f}")
            if class_id > 0:
                foreground_dice.append(avg_dice)
                foreground_iou.append(avg_iou)

        print("-" * 45)
        print(f"{'mDice (FG)':<15} | {np.mean(foreground_dice):.4f}")
        print(f"{'mIoU (FG)':<15} | {np.mean(foreground_iou):.4f}")
    return metrics


def run_qualitative_viz(
    configs,
    *,
    data_dir,
    history_dir,
    output_dir,
    lr,
    epochs,
    num_samples=10,
    seed=42,
    device=DEVICE,
):
    """Render deterministic random test slices with each model's L3 output."""
    print(f"\n{'=' * 20} Generating Visual Comparison {'=' * 20}")
    models = {}
    for name, mode, guidance in configs:
        model = load_model(
            name,
            mode,
            guidance,
            history_dir,
            device=device,
            lr=lr,
            epochs=epochs,
        )
        if model is not None:
            models[name] = model
    if not models:
        print("No models loaded for visualization.")
        return None

    test_set = PelvicDataset(data_dir, mode="test", seed=seed)
    total_len = len(test_set)
    sample_count = min(num_samples, total_len)
    indices = random.Random(seed).sample(range(total_len), sample_count)
    samples_to_plot = []

    with torch.no_grad():
        for idx in indices:
            img, masks = test_set[idx]
            img = img.unsqueeze(0).to(device)
            result = {"img": img, "gt": masks[2].to(device)}
            for name, model in models.items():
                outputs = model(img)
                logits_l3 = outputs[2] if isinstance(outputs, tuple) else outputs
                result[name] = torch.argmax(logits_l3, dim=1)
            samples_to_plot.append(result)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_path = output_dir / f"Comparison_Overlay_lr{lr}_ep{epochs}.png"
    visualize_comparison(samples_to_plot, str(save_path))
    return save_path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--history-dir", type=Path, default=Path("history"))
    parser.add_argument("--output-dir", type=Path, default=Path("test_results"))
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-samples", type=int, default=10)
    parser.add_argument(
        "--experiments",
        nargs="+",
        choices=sorted(EXPERIMENTS),
        default=["M0_Baseline"],
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.batch_size <= 0 or args.epochs <= 0 or args.num_samples < 0:
        raise ValueError("batch size/epochs must be positive; num-samples must be >= 0")
    seed_everything(args.seed)
    configs = [
        (name, EXPERIMENTS[name][0], EXPERIMENTS[name][1])
        for name in args.experiments
    ]
    for name, mode, guidance in configs:
        run_quantitative_eval(
            name,
            mode,
            guidance,
            data_dir=args.data_dir,
            history_dir=args.history_dir,
            lr=args.lr,
            epochs=args.epochs,
            batch_size=args.batch_size,
            workers=args.workers,
            seed=args.seed,
        )
    if args.num_samples:
        run_qualitative_viz(
            configs,
            data_dir=args.data_dir,
            history_dir=args.history_dir,
            output_dir=args.output_dir,
            lr=args.lr,
            epochs=args.epochs,
            num_samples=args.num_samples,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
