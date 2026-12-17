"""Reconstruct the CPU benchmark from the saved protocol, keeping new runs separate."""
import argparse
import hashlib
import json
import math
import platform
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
import psutil
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("naive_bayes", "logistic_regression", "distilbert")


def fit_transformer(texts, labels, options, seed, directory, local_model):
    import torch
    from transformers import (AutoTokenizer, DistilBertForSequenceClassification,
                              get_linear_schedule_with_warmup, set_seed)

    if options["fp16"]:
        raise ValueError("This benchmark uses CPU float32. Set fp16 to false.")
    set_seed(seed)
    source = local_model or options["model_name"]
    revision = None if local_model else options["revision"]
    tokenizer = AutoTokenizer.from_pretrained(source, revision=revision)
    model = DistilBertForSequenceClassification.from_pretrained(
        source, revision=revision, num_labels=2, use_safetensors=True
    )

    def encode(batch):
        return tokenizer(batch, padding=True, truncation=True,
                         max_length=options["max_length"], return_tensors="pt")

    batches = torch.utils.data.DataLoader(
        range(len(texts)), batch_size=options["train_batch_size"], shuffle=True,
        generator=torch.Generator().manual_seed(seed)
    )
    accumulation = options["gradient_accumulation_steps"]
    steps = math.ceil(len(batches) / accumulation) * options["epochs"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=options["learning_rate"],
                                  weight_decay=options["weight_decay"])
    scheduler = get_linear_schedule_with_warmup(
        optimizer, math.ceil(steps * options["warmup_ratio"]), steps
    )
    start = perf_counter()
    model.train()
    for epoch in range(options["epochs"]):
        print(f"Epoch {epoch + 1}/{options['epochs']}", flush=True)
        for i, indices in enumerate(batches):
            inputs = encode([texts[j] for j in indices.tolist()])
            target = torch.tensor(labels[indices.numpy()], dtype=torch.long)
            loss = model(**inputs, labels=target).loss
            group_start = i - i % accumulation
            group_size = min(accumulation, len(batches) - group_start)
            (loss / group_size).backward()
            if (i + 1) % accumulation == 0 or i + 1 == len(batches):
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
    elapsed = perf_counter() - start
    model.eval()
    model.save_pretrained(directory)
    tokenizer.save_pretrained(directory)

    @torch.inference_mode()
    def predict(batch):
        return model(**encode(batch)).logits.argmax(dim=1).tolist()

    return predict, elapsed


def fit(name, texts, labels, config, seed, directory, local_model):
    if name == "distilbert":
        return fit_transformer(texts, labels, config[name], seed, directory, local_model)
    import joblib

    features = dict(config["tfidf"])
    features["ngram_range"] = tuple(features["ngram_range"])
    if name == "naive_bayes":
        classifier = MultinomialNB(**config[name])
    else:
        classifier = LogisticRegression(random_state=seed, **config[name])
    pipeline = make_pipeline(TfidfVectorizer(**features), classifier)
    start = perf_counter()
    pipeline.fit(texts, labels)
    elapsed = perf_counter() - start
    joblib.dump(pipeline, directory / "pipeline.joblib")
    return pipeline.predict, elapsed


def evaluate(predict, test, batch_size, warmup_batches, directory):
    texts = test.text.tolist()
    warmup_count = min(len(texts), batch_size * warmup_batches)
    start = perf_counter()
    for offset in range(0, warmup_count, batch_size):
        predict(texts[offset:offset + batch_size])
    warmup = dict(phase="warmup", request_count=warmup_count,
                  warmup_seconds=perf_counter() - start)
    predictions, durations = [], []
    for offset in range(0, len(texts), batch_size):
        batch = texts[offset:offset + batch_size]
        start = perf_counter()
        result = predict(batch)
        durations.append(perf_counter() - start)
        predictions.extend(result)
    seconds = sum(durations)
    pd.DataFrame({"test_id": test.index, "label": test.label,
                  "prediction": predictions}).to_csv(directory / "predictions.csv", index=False)
    metrics = dict(phase="evaluation", request_count=len(test),
                   accuracy=accuracy_score(test.label, predictions),
                   f1=f1_score(test.label, predictions, pos_label=1, zero_division=0),
                   inference_seconds=seconds, inference_ms_per_example=1000 * seconds / len(test),
                   inference_p95_batch_ms=float(np.percentile(durations, 95)) * 1000)
    return warmup, metrics


def read_data(config, smoke):
    if smoke:
        data = pd.read_csv(ROOT / "data/sample/imdb_micro.csv")
        return data[data.split == "train"], data[data.split == "test"]
    metadata = json.loads((ROOT / config["metadata_path"]).read_text(encoding="utf8"))
    splits = []
    for split in ("train", "test"):
        path = ROOT / config[split + "_export_path"]
        if not path.exists():
            raise FileNotFoundError("Run python src/prepare_dataset.py first.")
        if hashlib.sha256(path.read_bytes()).hexdigest() != metadata[split]["sha256"]:
            raise ValueError(f"{split} CSV differs from the recorded IMDB split")
        data = pd.read_csv(path, keep_default_na=False)
        if data.label.value_counts().to_dict() != {0: 12500, 1: 12500}:
            raise ValueError(f"Unexpected class balance in {split}")
        splits.append(data)
    return splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/experiment.json")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--sizes", nargs="+", type=int)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--local-model", type=Path, help="Local DistilBERT checkpoint directory")
    parser.add_argument("--smoke", action="store_true", help="Use only the ten demonstration rows")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf8"))
    train, test = read_data(config, args.smoke)
    sizes = args.sizes or config["training_sizes"]
    seeds = args.seeds or config["seeds"]
    if args.smoke:
        sizes, seeds = [len(train)], [42]
    if any(size < 1 or size > len(train) for size in sizes):
        parser.error("Training size outside the available split")
    if args.local_model and "distilbert" in args.models:
        with (args.local_model / "model.safetensors").open("rb") as weights:
            config["local_weights_sha256"] = hashlib.file_digest(weights, "sha256").hexdigest()
    config["trainer_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    key = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]
    folder = ROOT / "runs" / ("smoke" if args.smoke else "imdb") / key
    folder.mkdir(parents=True, exist_ok=True)
    print(f"Output: {folder}", flush=True)
    for seed in dict.fromkeys(seeds):
        order = np.random.default_rng(seed).permutation(len(train))
        for size in dict.fromkeys(sizes):
            subset = train.iloc[order[:size]]
            for name in dict.fromkeys(args.models):
                target = folder / f"{name}-{size}-{seed}"
                if target.exists():
                    files = ["run.jsonl", "train_ids.csv", "predictions.csv", "protocol.json"]
                    files.append("model.safetensors" if name == "distilbert" else "pipeline.joblib")
                    if not all((target / file).is_file() for file in files):
                        raise RuntimeError(f"Move the incomplete run out of {folder}: {target.name}")
                    print("Already completed:", target.name)
                    continue
                print("Training", target.name, flush=True)
                with TemporaryDirectory(dir=folder) as tmp:
                    work = Path(tmp)
                    subset.index.to_series().to_csv(work / "train_ids.csv", index=False, header=["train_id"])
                    (work / "protocol.json").write_text(json.dumps(config, indent=2), encoding="utf8")
                    predict, elapsed = fit(name, subset.text.tolist(), subset.label.to_numpy(),
                                           config, seed, work, args.local_model)
                    batch = config["inference"]["batch_size"]
                    if name == "distilbert":
                        batch = config[name]["eval_batch_size"]
                    records = evaluate(predict, test, batch, config["inference"]["warmup_batches"], work)
                    del predict
                    metadata = dict(model=name, training_size=size, seed=seed, device="cpu",
                                    status="success", train_seconds=elapsed, test_examples=len(test),
                                    smoke=args.smoke, timestamp_utc=datetime.now(timezone.utc).isoformat(),
                                    batch_size=batch, platform=platform.platform(), cpu=platform.processor(),
                                    ram_bytes=psutil.virtual_memory().total, python=sys.version,
                                    versions={lib: version(lib) for lib in
                                              ("torch", "transformers", "scikit-learn", "pandas", "numpy")})
                    with (work / "run.jsonl").open("w", encoding="utf8") as out:
                        for record in records:
                            print(json.dumps(metadata | record), file=out)
                    print(records[1], flush=True)
                    work.rename(target)
    with TemporaryDirectory(dir=folder) as tmp:
        log = Path(tmp) / "results.jsonl"
        with log.open("wb") as stream:
            for path in sorted(folder.glob("*-*-*/run.jsonl")):
                stream.write(path.read_bytes())
        log.replace(folder / "results.jsonl")


if __name__ == "__main__":
    main()
