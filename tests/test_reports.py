import csv
from pathlib import Path


def test_baseline_metrics_are_valid_probabilities() -> None:
    metrics_path = Path(__file__).resolve().parents[1] / "reports" / "baseline_metrics.csv"
    with metrics_path.open(newline="") as file:
        rows = list(csv.DictReader(file))

    assert len(rows) >= 3
    for row in rows:
        for column in ("final_train_accuracy", "final_val_accuracy"):
            value = float(row[column])
            assert 0.0 <= value <= 1.0

