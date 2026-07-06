#!/usr/bin/env python
"""Generate UrbanSound test predictions from a saved checkpoint."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from urbansound_convnext.data import audio_to_model_tensor
from urbansound_convnext.labels import CLASS_ID_TO_SOUND
from urbansound_convnext.model import build_convnext_classifier
from urbansound_convnext.utils import get_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--test-csv", default=Path("data/urbansound8k_test.csv"), type=Path)
    parser.add_argument("--test-audio-dir", default=Path("data/urbansound8k_test"), type=Path)
    parser.add_argument("--output-csv", default=Path("urbansound8k_test_predictions.csv"), type=Path)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def load_model(checkpoint_path: Path, device: torch.device) -> tuple[torch.nn.Module, dict]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = checkpoint.get("config", {})
    mode = config.get("mode", "finetune")

    model = build_convnext_classifier(
        mode=mode,
        num_classes=len(CLASS_ID_TO_SOUND),
        load_imagenet_weights=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, config


def main() -> None:
    args = parse_args()
    device = get_device(args.device)
    model, config = load_model(args.checkpoint, device)
    test_df = pd.read_csv(args.test_csv)

    predictions: list[int] = []
    with torch.no_grad():
        for filename in test_df["filename"]:
            audio_path = args.test_audio_dir / filename
            inputs = audio_to_model_tensor(
                audio_path,
                spectrogram_kind=config.get("spectrogram_kind", "linear"),
                target_sample_rate=config.get("target_sample_rate"),
                clip_seconds=config.get("clip_seconds"),
            ).unsqueeze(0).to(device=device, dtype=torch.float)
            outputs = model(inputs)
            predictions.append(outputs.argmax(dim=1).item())

    output = pd.DataFrame({"ID": test_df["ID"], "class": predictions})
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output_csv, index=False)
    print(f"Saved predictions to {args.output_csv}")


if __name__ == "__main__":
    main()
