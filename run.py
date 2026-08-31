"""Train baseline or hierarchical pelvic MRI segmentation models."""

from __future__ import annotations

import argparse
import datetime
import time
from pathlib import Path

import torch
import torch.optim as optim
from torch.utils.data import DataLoader

from data import PelvicDataset
from model import BaseUNet, DeepSupervisionUNet
from utils import (
    ComboLoss,
    HierarchicalConsistencyLoss,
    calculate_dice,
    plot_history,
    seed_everything,
    seed_worker,
)


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
L1_W = 0.2
L2_W = 0.5
L3_W = 1.0
CONSISTENCY_W = 1.0
EXPERIMENTS = {
    "M0_Baseline": ("baseline", False, 0.0),
    "M1_Implicit": ("proposed", False, 0.0),
    "M2_Guided": ("proposed", True, 0.0),
    "M3_Proposed": ("proposed", True, CONSISTENCY_W),
}


def format_time(seconds):
    return str(datetime.timedelta(seconds=int(seconds)))


def _loader(dataset, batch_size, shuffle, workers, seed, device):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        worker_init_fn=seed_worker,
        generator=generator,
        persistent_workers=workers > 0,
    )


def train_epoch(model, loader, optimizer, criterion, epoch_idx, device, is_baseline=False):
    model.train()
    tracker = {
        "loss_total": 0.0,
        "loss_l1": 0.0,
        "loss_l2": 0.0,
        "loss_l3": 0.0,
        "dice_l1": 0.0,
        "dice_l2": 0.0,
        "dice_l3": 0.0,
        "base_loss": 0.0,
        "base_dice": 0.0,
    }
    total_steps = len(loader)
    if total_steps == 0:
        raise ValueError("Training loader is empty")
    start_time = time.time()

    for step, (imgs, masks) in enumerate(loader):
        imgs = imgs.to(device)
        masks = [mask.to(device) for mask in masks]
        target_l3 = masks[2]

        optimizer.zero_grad()
        outputs = model(imgs)
        if is_baseline:
            loss = criterion(outputs, target_l3)
            pred_fine = outputs
            tracker["base_loss"] += loss.item()
            tracker["base_dice"] += calculate_dice(pred_fine, target_l3)
        else:
            loss, sub_losses = criterion(outputs, masks)
            loss_l1, loss_l2, loss_l3 = sub_losses
            pred_l1, pred_l2, pred_l3 = outputs
            tracker["loss_total"] += loss.item()
            tracker["loss_l1"] += loss_l1.item()
            tracker["loss_l2"] += loss_l2.item()
            tracker["loss_l3"] += loss_l3.item()
            tracker["dice_l1"] += calculate_dice(pred_l1, masks[0])
            tracker["dice_l2"] += calculate_dice(pred_l2, masks[1])
            tracker["dice_l3"] += calculate_dice(pred_l3, masks[2])

        loss.backward()
        optimizer.step()

        if (step + 1) % 100 == 0:
            elapsed = time.time() - start_time
            speed = (step + 1) / elapsed
            eta = (total_steps - step - 1) / speed
            if is_baseline:
                current_dice = calculate_dice(pred_fine, target_l3)
            else:
                current_dice = calculate_dice(pred_l3, masks[2])
            print(
                f"[Ep {epoch_idx + 1}] Step {step + 1} | "
                f"Loss: {loss.item():.4f} | Dice: {current_dice:.4f} | "
                f"ETA: {format_time(eta)}"
            )

    return {key: value / total_steps for key, value in tracker.items()}, time.time() - start_time


def validate_epoch(model, loader, criterion, device, is_baseline=False):
    model.eval()
    if len(loader) == 0:
        raise ValueError("Validation loader is empty")
    total_loss = 0.0
    total_dice = 0.0
    with torch.no_grad():
        for imgs, masks in loader:
            imgs = imgs.to(device)
            masks = [mask.to(device) for mask in masks]
            outputs = model(imgs)
            if is_baseline:
                loss = criterion(outputs, masks[2])
                pred_fine = outputs
            else:
                loss, _ = criterion(outputs, masks)
                pred_fine = outputs[2]
            total_loss += loss.item()
            total_dice += calculate_dice(pred_fine, masks[2])
    return total_loss / len(loader), total_dice / len(loader)


def run_experiment(
    exp_name,
    mode,
    guidance,
    consistency_weight,
    *,
    data_dir,
    history_dir,
    batch_size,
    lr,
    epochs,
    workers,
    seed,
    device=DEVICE,
):
    """Train one configured experiment and save its best checkpoint."""
    full_exp_name = f"{exp_name}_lr{lr}_ep{epochs}"
    print(f"\n{'=' * 20} Starting: {full_exp_name} {'=' * 20}")
    # Reset every experiment so ablations start from comparable RNG states.
    seed_everything(seed)

    train_set = PelvicDataset(data_dir, mode="train", seed=seed)
    val_set = PelvicDataset(data_dir, mode="val", seed=seed)
    train_loader = _loader(train_set, batch_size, True, workers, seed, device)
    val_loader = _loader(val_set, batch_size, False, workers, seed, device)

    is_baseline = mode == "baseline"
    if is_baseline:
        model = BaseUNet(n_channels=1, n_classes=3, start_filts=32).to(device)
        criterion = ComboLoss(n_classes=3).to(device)
    else:
        model = DeepSupervisionUNet(
            n_channels=1,
            start_filts=32,
            use_guidance=guidance,
        ).to(device)
        criterion = HierarchicalConsistencyLoss(
            weights=[L1_W, L2_W, L3_W],
            consistency_weight=consistency_weight,
        ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=5,
    )
    history = {
        "train_loss": [],
        "train_fine_dice": [],
        "val_loss": [],
        "val_fine_dice": [],
    }
    best_dice = float("-inf")
    history_dir = Path(history_dir)
    history_dir.mkdir(parents=True, exist_ok=True)
    save_path = history_dir / f"{full_exp_name}_best.pth"
    total_start_time = time.time()

    for epoch in range(epochs):
        train_metrics, _ = train_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            epoch,
            device,
            is_baseline,
        )
        val_loss, val_dice = validate_epoch(
            model,
            val_loader,
            criterion,
            device,
            is_baseline,
        )
        scheduler.step(val_dice)

        if is_baseline:
            history["train_loss"].append(train_metrics["base_loss"])
            history["train_fine_dice"].append(train_metrics["base_dice"])
        else:
            history["train_loss"].append(train_metrics["loss_total"])
            history["train_fine_dice"].append(train_metrics["dice_l3"])
        history["val_loss"].append(val_loss)
        history["val_fine_dice"].append(val_dice)

        print(f"\n>>> {full_exp_name} | Ep {epoch + 1}/{epochs} <<<")
        if is_baseline:
            print(
                f"Train | Base Loss: {train_metrics['base_loss']:.4f} | "
                f"Base Dice: {train_metrics['base_dice']:.4f}"
            )
        else:
            print(
                f"Train | Total Loss: {train_metrics['loss_total']:.4f} | "
                f"L3 Dice: {train_metrics['dice_l3']:.4f}"
            )
        print(
            f"Val   | Loss: {val_loss:.4f} | Dice: {val_dice:.4f} | "
            f"LR: {optimizer.param_groups[0]['lr']:.2e}"
        )

        if val_dice > best_dice:
            best_dice = val_dice
            torch.save(model.state_dict(), save_path)
            print(">>> Best model saved!")
        print("-" * 40)

    print(
        f"{full_exp_name} finished. Total time: "
        f"{format_time(time.time() - total_start_time)}"
    )
    plot_history(history, str(history_dir), full_exp_name)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--history-dir", type=Path, default=Path("history"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--experiments",
        nargs="+",
        choices=sorted(EXPERIMENTS),
        default=["M0_Baseline"],
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.batch_size <= 0 or args.lr <= 0 or args.epochs <= 0 or args.workers < 0:
        raise ValueError("batch-size, lr, and epochs must be positive; workers must be >= 0")
    seed_everything(args.seed)
    for name in args.experiments:
        mode, guidance, consistency_weight = EXPERIMENTS[name]
        run_experiment(
            name,
            mode,
            guidance,
            consistency_weight,
            data_dir=args.data_dir,
            history_dir=args.history_dir,
            batch_size=args.batch_size,
            lr=args.lr,
            epochs=args.epochs,
            workers=args.workers,
            seed=args.seed,
        )
    print("\nAll experiments completed.")


if __name__ == "__main__":
    main()
