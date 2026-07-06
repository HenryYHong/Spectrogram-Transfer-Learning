#!/usr/bin/env python
"""Plot the baseline experiment comparison."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics-csv", default=Path("reports/baseline_metrics.csv"), type=Path)
    parser.add_argument("--output", default=Path("reports/baseline_accuracy.png"), type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = pd.read_csv(args.metrics_csv)
    held_out = metrics[metrics["notes"].eq("Held-out split")].copy()
    held_out["label"] = held_out["experiment"].str.replace("_", " ").str.title()

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(held_out["label"], held_out["final_val_accuracy"] * 100)
    ax.set_ylabel("Held-out accuracy (%)")
    ax.set_ylim(0, 100)
    ax.set_title("ConvNeXt Transfer Learning on UrbanSound8K")
    ax.bar_label(bars, fmt="%.1f%%", padding=3)
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)
    print(f"Saved comparison plot to {args.output}")


if __name__ == "__main__":
    main()

