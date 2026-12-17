"""Rebuild the paper exhibits from the archived CPU evaluation log."""
import csv
import json
import math
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent


def recover_counts(row, positives):
    """Assume full-precision positive-class F1 and the official test split."""
    total = int(row["test_examples_per_run"])
    accuracy = float(row["accuracy_mean"])
    f1 = float(row["f1_mean"])
    errors = round(total * (1 - accuracy))
    if errors <= 0 or not 0 < f1 < 1:
        raise ValueError("Aggregate scores do not uniquely determine counts")
    tp = round(errors * f1 / (2 * (1 - f1)))
    fn = positives - tp
    fp = errors - fn
    tn = total - positives - fp
    if min(tp, fn, fp, tn) < 0 or not math.isclose(
        2 * tp / (2 * tp + errors), f1, rel_tol=1e-12
    ) or not math.isclose((tp + tn) / total, accuracy, rel_tol=1e-12):
        raise ValueError("Scores inconsistent with binary classification")
    return [tp, fn, fp, tn]


def main():
    metadata = json.loads((ROOT / "data/processed/dataset_metadata.json").read_text())
    reference = ROOT / "data/processed/metrics_summary.csv"
    with TemporaryDirectory(dir=ROOT) as tmp:
        summary = Path(tmp) / "metrics_summary.csv"
        subprocess.run([sys.executable, "src/process_data.py", "--output", str(summary)],
                       cwd=ROOT, check=True)
        with summary.open(newline="") as src, reference.open(newline="") as ref:
            rows = list(csv.DictReader(src))
            expected = list(csv.DictReader(ref))
        if len(rows) != 8 or len(expected) != len(rows):
            raise ValueError("The paper uses eight observed settings")
        counts = []
        for row, original in zip(rows, expected):
            key = [row["model"], row["training_size"]]
            if key != [original["model"], original["training_size"]] or row["successful_runs"] != "1":
                raise ValueError(f"Unexpected evaluation setting: {key}")
            for field in ["accuracy_mean", "f1_mean", "train_seconds_mean",
                          "inference_ms_per_example_mean"]:
                if not math.isclose(float(row[field]), float(original[field]), rel_tol=1e-12):
                    raise ValueError(f"Mismatch in {field} for {key}")
            counts.append(key + recover_counts(row, metadata["test"]["positive_label_1"]))
        output = ROOT / "reports/rebuilt"
        output.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, "src/visualize.py", "--summary", str(summary),
                        "--outdir", str(output)], cwd=ROOT, check=True)
        with (Path(tmp) / "counts.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["model", "training_size", "TP", "FN", "FP", "TN"])
            writer.writerows(counts)
        (Path(tmp) / "counts.csv").replace(output / "derived_counts.csv")
        summary.replace(output / summary.name)
        print("Verified all eight rows against the archived summary.")


if __name__ == "__main__":
    main()
