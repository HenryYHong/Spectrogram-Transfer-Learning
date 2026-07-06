#!/usr/bin/env python
"""Prepare local UrbanSound audio folders from zip archives."""

from __future__ import annotations

import argparse
import os
import shutil
import zipfile
from pathlib import Path


def safe_extract(zip_path: Path, destination: Path, force: bool) -> None:
    if destination.exists() and any(destination.glob("*.wav")) and not force:
        print(f"Skipping existing audio directory: {destination}")
        return

    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()

    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.infolist():
            target = (destination / member.filename).resolve()
            if os.path.commonpath([root, target]) != str(root):
                raise ValueError(f"Blocked unsafe zip member: {member.filename}")
        archive.extractall(destination)

    print(f"Extracted {zip_path.name} -> {destination}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-zip", required=True, type=Path, help="Zip containing labeled training .wav files.")
    parser.add_argument("--test-zip", type=Path, help="Optional zip containing unlabeled test .wav files.")
    parser.add_argument("--test-csv", type=Path, help="Optional CSV mapping test IDs to filenames.")
    parser.add_argument("--data-dir", default=Path("data"), type=Path, help="Output data directory.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing extracted files.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = args.data_dir

    safe_extract(args.train_zip, data_dir / "fold1_train", args.force)

    if args.test_zip is not None:
        safe_extract(args.test_zip, data_dir / "urbansound8k_test", args.force)

    if args.test_csv is not None:
        destination = data_dir / "urbansound8k_test.csv"
        if destination.exists() and not args.force:
            print(f"Skipping existing file: {destination}")
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(args.test_csv, destination)
            print(f"Copied {args.test_csv} -> {destination}")


if __name__ == "__main__":
    main()

