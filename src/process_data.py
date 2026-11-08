"""Process IMDB benchmark JSONL logs without inventing missing runs."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

METRICS = ["accuracy", "f1", "train_seconds", "inference_seconds",
           "inference_ms_per_example", "inference_p95_batch_ms"]

def wilson_interval(success_rate, n, z=1.959963984540054):
    """Wilson 95% CI for a binomial proportion; not a between-seed CI."""
    if n <= 0 or pd.isna(success_rate):
        return (np.nan, np.nan)
    p = float(success_rate)
    den = 1 + z*z/n
    center = (p + z*z/(2*n))/den
    half = z*np.sqrt((p*(1-p)/n) + z*z/(4*n*n))/den
    return max(0.0, center-half), min(1.0, center+half)

def load_records(path):
    records=[]
    with Path(path).open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip(): continue
            try: records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at line {line_no}: {exc}") from exc
    return pd.DataFrame(records)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--input", default="data/raw/test_run.jsonl")
    ap.add_argument("--output", default="data/processed/metrics_summary.csv")
    args=ap.parse_args()
    df=load_records(args.input)
    if df.empty: raise ValueError("No records found.")
    warmups=int(df.phase.eq("warmup").sum()) if "phase" in df else 0
    ev=df[df.phase.eq("evaluation")].copy()
    ev=ev[ev.status.eq("success")].copy()
    for c in METRICS+["training_size","test_examples","seed"]:
        if c in ev: ev[c]=pd.to_numeric(ev[c], errors="coerce")
    if ev.empty: raise ValueError("No successful evaluation records found.")
    # Keep one row per actual run and summarize available repeats only.
    rows=[]
    for (model,size),g in ev.groupby(["model","training_size"], sort=True):
        row={"model":model,"training_size":int(size),"successful_runs":len(g),
             "warmup_records_excluded":warmups,
             "test_examples_per_run":int(g.test_examples.max()) if "test_examples" in g else None}
        for m in METRICS:
            vals=g[m].dropna().to_numpy(dtype=float) if m in g else np.array([])
            row[f"{m}_median"]=float(np.median(vals)) if len(vals) else np.nan
            row[f"{m}_p95"]=float(np.percentile(vals,95)) if len(vals) else np.nan
            row[f"{m}_p99"]=float(np.percentile(vals,99)) if len(vals) else np.nan
            row[f"{m}_mean"]=float(np.mean(vals)) if len(vals) else np.nan
            row[f"{m}_sd"]=float(np.std(vals,ddof=1)) if len(vals)>1 else np.nan
        # A binomial CI uses the fixed test-set count, not the number of repetitions.
        if "accuracy" in g and "test_examples" in g and len(g)==1:
            lo,hi=wilson_interval(g.accuracy.iloc[0], int(g.test_examples.iloc[0]))
            row["accuracy_wilson95_low"]=lo
            row["accuracy_wilson95_high"]=hi
            row["accuracy_ci_method"]="Wilson binomial CI on test examples; not between-seed CI"
        elif "accuracy" in g and "test_examples" in g and len(g)>1:
            # Per-run Wilson intervals are averaged only for descriptive plotting; keep caveat.
            intervals=[wilson_interval(a,n) for a,n in zip(g.accuracy,g.test_examples)]
            row["accuracy_wilson95_low"]=float(np.mean([x[0] for x in intervals]))
            row["accuracy_wilson95_high"]=float(np.mean([x[1] for x in intervals]))
            row["accuracy_ci_method"]="Mean of per-run Wilson intervals; not between-seed CI"
        else:
            row["accuracy_wilson95_low"]=np.nan
            row["accuracy_wilson95_high"]=np.nan
            row["accuracy_ci_method"]="not available"
        rows.append(row)
    out=pd.DataFrame(rows).sort_values(["training_size","model"])
    Path(args.output).parent.mkdir(parents=True,exist_ok=True)
    out.to_csv(args.output,index=False)
    print(f"Warm-up records excluded from metric aggregation: {warmups}")
    print(f"Successful evaluation runs included: {len(ev)}")
    print(f"Summary written to: {args.output}")
    print(out[["model","training_size","successful_runs","accuracy_median",
               "f1_median","train_seconds_median","inference_ms_per_example_median"]].to_string(index=False))
    print("\nWARNING: results are preliminary; missing model/size/seed combinations are not imputed.")

if __name__=="__main__": main()
