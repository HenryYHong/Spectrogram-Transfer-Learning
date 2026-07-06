#!/usr/bin/env python
"""Train a ConvNeXt sound classifier."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from urbansound_convnext.data import make_train_val_dataloaders
from urbansound_convnext.labels import CLASS_ID_TO_SOUND
from urbansound_convnext.model import build_convnext_classifier, count_parameters
from urbansound_convnext.training import train_model
from urbansound_convnext.utils import ensure_dir, get_device, set_seed
from urbansound_convnext.visualize import plot_history


DEFAULT_LR = {
    "scratch": 2e-4,
    "frozen": 1e-3,
    "finetune": 1e-4,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=Path("data"), type=Path)
    parser.add_argument("--mode", choices=["scratch", "frozen", "finetune"], default="finetune")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--spectrogram-kind", choices=["mel", "linear"], default="linear")
    parser.add_argument("--target-sample-rate", type=int, default=None)
    parser.add_argument("--clip-seconds", type=float, default=None)
    parser.add_argument("--stratify", action="store_true")
    parser.add_argument("--output-dir", default=Path("runs"), type=Path)
    parser.add_argument("--save-model", action="store_true")
    return parser.parse_args()


def save_history_csv(history: dict[str, list[float]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(history.keys()))
        writer.writeheader()
        for row in zip(*history.values()):
            writer.writerow(dict(zip(history.keys(), row)))


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = get_device(args.device)
    lr = args.lr if args.lr is not None else DEFAULT_LR[args.mode]
    run_dir = ensure_dir(args.output_dir / args.mode)

    train_loader, val_loader, dataset = make_train_val_dataloaders(
        audio_dir=args.data_dir / "fold1_train",
        batch_size=args.batch_size,
        val_size=args.val_size,
        seed=args.seed,
        num_workers=args.num_workers,
        spectrogram_kind=args.spectrogram_kind,
        target_sample_rate=args.target_sample_rate,
        clip_seconds=args.clip_seconds,
        stratify=args.stratify,
    )

    model = build_convnext_classifier(mode=args.mode, num_classes=len(CLASS_ID_TO_SOUND))
    total_params, trainable_params = count_parameters(model)
    print(f"Device: {device}")
    print(f"Dataset size: {len(dataset)}")
    print(f"Parameters: total={total_params:,} trainable={trainable_params:,}")

    optimizer = AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=lr,
        weight_decay=args.weight_decay,
    )
    criterion = nn.CrossEntropyLoss()

    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        epochs=args.epochs,
    )

    config = {
        "mode": args.mode,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": lr,
        "weight_decay": args.weight_decay,
        "val_size": args.val_size,
        "seed": args.seed,
        "spectrogram_kind": args.spectrogram_kind,
        "target_sample_rate": args.target_sample_rate,
        "clip_seconds": args.clip_seconds,
        "stratify": args.stratify,
        "total_params": total_params,
        "trainable_params": trainable_params,
    }

    save_history_csv(history, run_dir / "metrics.csv")
    (run_dir / "metrics.json").write_text(
        json.dumps({"config": config, "history": history}, indent=2),
        encoding="utf-8",
    )
    plot_history(history, run_dir / "metrics.png", title=f"ConvNeXt {args.mode}")

    if args.save_model:
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "config": config,
                "class_id_to_sound": CLASS_ID_TO_SOUND,
            },
            run_dir / "checkpoint.pt",
        )

    print(f"Saved run artifacts to {run_dir}")


if __name__ == "__main__":
    main()
