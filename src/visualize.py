"""Create scientific plots from the available, successfully measured runs."""
from pathlib import Path
import argparse
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--log", default="data/raw/test_run.jsonl")
    ap.add_argument("--summary",default="data/processed/metrics_summary.csv")
    ap.add_argument("--outdir",default="reports/figures")
    a=ap.parse_args()
    d=pd.read_csv(a.summary)
    out=Path(a.outdir); out.mkdir(parents=True,exist_ok=True)
    sns.set_theme(style="whitegrid", palette="colorblind")
    styles={"naive_bayes":("o","-"),"logistic_regression":("s","--"),"distilbert":("^",":")}
    labels={"naive_bayes":"Naive Bayes","logistic_regression":"Logistic Regression","distilbert":"DistilBERT"}

    # Figure 1: measured accuracy against training-set size, with Wilson intervals.
    fig,ax=plt.subplots(figsize=(8,5))
    for model,g in d.groupby("model"):
        g=g.sort_values("training_size")
        marker,ls=styles.get(model,("o","-"))
        x=g.training_size.to_numpy()
        y=g.accuracy_median.to_numpy()*100
        lo=g.accuracy_wilson95_low.to_numpy()*100
        hi=g.accuracy_wilson95_high.to_numpy()*100
        ax.plot(x,y,marker=marker,linestyle=ls,label=labels.get(model,model))
        # Error bars are Wilson binomial intervals, not between-run CIs.
        single = g.successful_runs.to_numpy() == 1
        if single.any():
            ax.errorbar(x[single], y[single], yerr=[(y-lo)[single], (hi-y)[single]],
                        fmt="none", capsize=4)
    ax.set_xscale("log")
    ax.set_xticks(sorted(d.training_size.unique()))
    ax.set_xticklabels([f"{int(x):,}" for x in sorted(d.training_size.unique())])
    ax.set_xlabel("Training set size (reviews)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("IMDB sentiment accuracy vs. training-set size")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out/"fig1_accuracy_vs_training_size.pdf")
    fig.savefig(out/"fig1_accuracy_vs_training_size.png",dpi=300)
    plt.close(fig)

    # Figure 2: actual run-level inference latency observations; small n is explicitly shown.
    fig,ax=plt.subplots(figsize=(8,5))
    order=[m for m in ["naive_bayes","logistic_regression","distilbert"] if m in d.model.unique()]
    raw=pd.read_json(a.log,lines=True)
    raw=raw[(raw.phase=="evaluation")&(raw.status=="success")].copy()
    raw["model"]=raw.model.map(labels).fillna(raw.model)
    sns.boxplot(data=raw,x="model",y="inference_ms_per_example",
                order=[labels.get(m,m) for m in order],showfliers=True,ax=ax)
    sns.stripplot(data=raw,x="model",y="inference_ms_per_example",
                  order=[labels.get(m,m) for m in order],color="black",size=6,ax=ax)
    ax.set_yscale("log")
    ax.set_xlabel("Model")
    ax.set_ylabel("Inference latency (ms per review, log scale)")
    ax.set_title("Observed inference latency across completed runs")
    ax.text(0.01,-0.23,"Preliminary: only completed runs are shown; sample sizes differ by model.",
            transform=ax.transAxes,fontsize=9)
    fig.tight_layout()
    fig.savefig(out/"fig2_inference_latency_distribution.pdf",bbox_inches="tight")
    fig.savefig(out/"fig2_inference_latency_distribution.png",dpi=300,bbox_inches="tight")
    plt.close(fig)
    print(f"Figures exported to {out}")

if __name__=="__main__": main()
