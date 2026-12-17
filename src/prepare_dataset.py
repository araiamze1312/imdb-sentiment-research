"""
Download and validate the official IMDB sentiment dataset.

Run from the repository root:
    python src/prepare_dataset.py --config configs/experiment.json

The dataset is downloaded through Hugging Face Datasets. CSV exports are local
working copies and should not be committed to Git unless the course explicitly
requires them and the dataset terms have been reviewed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

from importlib.metadata import version


ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export_split(dataset_split, output_path: Path) -> dict:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    counts = {0: 0, 1: 0}
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["text", "label"])
        writer.writeheader()
        for row in dataset_split:
            text = row["text"]
            label = int(row["label"])
            if label not in (0, 1):
                raise ValueError(f"Unexpected label: {label}")
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Dataset contains an empty or invalid review.")
            writer.writerow({"text": text, "label": label})
            counts[label] += 1
    return {
        "path": str(output_path.relative_to(ROOT)),
        "rows": sum(counts.values()),
        "negative_label_0": counts[0],
        "positive_label_1": counts[1],
        "sha256": sha256_file(output_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiment.json")
    parser.add_argument("--parquet-dir", type=Path,
                        help="Directory with official train.parquet and test.parquet files")
    args = parser.parse_args()

    config_path = (ROOT / args.config).resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))

    print(f"Loading dataset: {config['dataset_id']}")
    train_name = config["train_split"]
    test_name = config["test_split"]
    if args.parquet_dir:
        import pyarrow.parquet as parquet

        dataset = {name: parquet.read_table(args.parquet_dir / f"{name}.parquet").to_pylist()
                   for name in (train_name, test_name)}
    else:
        from datasets import load_dataset

        dataset = load_dataset(config["dataset_id"], revision=config.get("dataset_revision"),
                               split=[train_name, test_name])
        dataset = dict(zip((train_name, test_name), dataset))

    if train_name not in dataset or test_name not in dataset:
        raise ValueError(f"Expected splits '{train_name}' and '{test_name}'.")

    train_info = export_split(
        dataset[train_name], (ROOT / config["train_export_path"]).resolve()
    )
    test_info = export_split(
        dataset[test_name], (ROOT / config["test_export_path"]).resolve()
    )

    if train_info["rows"] != 25000 or test_info["rows"] != 25000:
        raise ValueError(
            "Unexpected dataset size. Expected 25,000 train and 25,000 test "
            f"rows; got {train_info['rows']} and {test_info['rows']}."
        )
    if train_info["negative_label_0"] != train_info["positive_label_1"]:
        raise ValueError("Training split is not balanced as expected.")
    if test_info["negative_label_0"] != test_info["positive_label_1"]:
        raise ValueError("Test split is not balanced as expected.")

    metadata = {
        "dataset_id": config["dataset_id"],
        "dataset_revision": config.get("dataset_revision"),
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_paper": (
            "Maas et al. (2011), Learning Word Vectors for Sentiment Analysis, "
            "ACL-HLT, https://aclanthology.org/P11-1015/"
        ),
        "dataset_card": "https://huggingface.co/datasets/stanfordnlp/imdb",
        "label_mapping": {"0": "negative", "1": "positive"},
        "train": train_info,
        "test": test_info,
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "datasets_version": version("datasets"),
        },
        "warning": (
            "This metadata confirms dataset preparation only. It contains no "
            "model benchmark results."
        ),
    }

    metadata_path = ROOT / config["output_dir"] / "local_metadata.json"
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("\nDataset validation successful.")
    print(json.dumps(metadata, indent=2, ensure_ascii=False))
    print(f"\nMetadata saved to: {metadata_path}")


if __name__ == "__main__":
    main()
