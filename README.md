# IMDB sentiment classification: accuracy and CPU time

**Authors:** Amze Arailym and Bayan Valikhanova  
**Course deliverables:** Final exam, Tasks 2 and 3
**Research area:** Machine Learning / Natural Language Processing

[Exam paper](IMDB_Paper.pdf) | [Training instructions](#training-code-and-data) | [Saved evaluation log](data/raw/test_run.jsonl)

## 1. Research Overview

This project investigates how model architecture and training-set size affect sentiment classification quality and computational cost on the IMDB movie review dataset.

We compare three models:

- TF-IDF + Multinomial Naive Bayes
- TF-IDF + Logistic Regression
- Fine-tuned DistilBERT

**Research question:** How do model architecture and training-set size affect sentiment classification quality and computational cost on the IMDB dataset?

Training sizes: 1,000, 5,000, and 25,000 reviews.

The official IMDB dataset contains 25,000 training reviews and 25,000 test reviews.

## 2. Task 2: Methodology and Reproducibility

Task 2 established the research methodology, hypotheses, repository structure, and initial reproducible benchmark prototype.

The original methodology document is available at:

`docs/METHODOLOGY_PASSPORT.md`

The initial Task 2 implementation used a synthetic 10-row dataset as a smoke test. Those results are not treated as scientific findings.

## 3. Task 3: Experimental Methodology

The Task 3 experiment uses:

- Dataset: `stanfordnlp/imdb`
- Models: Naive Bayes, Logistic Regression, DistilBERT
- Training sizes: 1,000, 5,000, 25,000
- Planned random seeds: 42, 123, 2024, 7, 99
- Fixed test set: 25,000 reviews
- Evaluation metrics: Accuracy, F1, training time, inference latency
- Hardware: CPU

The full planned experiment contains 45 evaluation runs (3 models Г— 3 training sizes Г— 5 seeds).

## 4. Preliminary Results

The current results contain 8 successful evaluation runs out of 45 planned runs. All completed evaluation runs use seed 42.

| Model | Training size | Accuracy | F1 |
|---|---:|---:|---:|
| Naive Bayes | 1,000 | 79.86% | 0.7713 |
| Naive Bayes | 5,000 | 84.99% | 0.8399 |
| Naive Bayes | 25,000 | 86.89% | 0.8660 |
| Logistic Regression | 1,000 | 80.67% | 0.8051 |
| Logistic Regression | 5,000 | 86.13% | 0.8616 |
| Logistic Regression | 25,000 | 89.48% | 0.8952 |
| DistilBERT | 1,000 | 85.79% | 0.8541 |
| DistilBERT | 5,000 | 89.27% | 0.8948 |
| DistilBERT | 25,000 | Not completed | Not available |

### Training time and inference latency

| Model | Training size | Training time (s) | Inference (ms/example) |
|---|---:|---:|---:|
| Naive Bayes | 1,000 | 1.11 | 0.526 |
| Naive Bayes | 5,000 | 2.64 | 0.241 |
| Naive Bayes | 25,000 | 10.23 | 0.244 |
| Logistic Regression | 1,000 | 1.00 | 0.447 |
| Logistic Regression | 5,000 | 2.37 | 0.228 |
| Logistic Regression | 25,000 | 11.07 | 0.253 |
| DistilBERT | 1,000 | 964.62 | 124.404 |
| DistilBERT | 5,000 | 2233.01 | 65.399 |

These values are preliminary measurements from one run per model and training size.

## 5. Scientific Visualizations

### Figure 1. Accuracy versus training-set size

![Accuracy versus training size](reports/figures/fig1_accuracy_vs_training_size.png)

PDF: `reports/figures/fig1_accuracy_vs_training_size.pdf`

### Figure 2. Inference latency distribution

![Inference latency distribution](reports/figures/fig2_inference_latency_distribution.png)

PDF: `reports/figures/fig2_inference_latency_distribution.pdf`

The figures are generated using `src/visualize.py`.

## 6. Results and Discussion

The preliminary results show that increasing the training-set size improves the accuracy of both classical models.

Logistic Regression achieves the highest completed accuracy among the classical models, reaching 89.48% with 25,000 training examples.

DistilBERT achieves higher accuracy than the classical models at the completed training sizes of 1,000 and 5,000 examples. However, its training and inference costs are substantially higher on the CPU.

These findings suggest a trade-off between predictive quality and computational efficiency.

The experiment is incomplete, so these observations should not be interpreted as final statistical conclusions.

## 7. Limitations

- Only 8 of the 45 planned evaluation runs were completed.
- All completed runs use seed 42.
- DistilBERT with 25,000 training examples has not been completed.
- Results do not yet support comparisons across random seeds or reliable seed-level confidence intervals.
- Experiments were conducted on CPU, which makes DistilBERT computationally expensive.
- The archived classical-model inference timing implementation repeats the initial warm-up examples in the timed full-test prediction pass. This may affect reported latency.
- The latency distribution is based on a small number of completed runs.

## 8. Domain Model

The formal mathematical model, cross-entropy loss function, target metrics, and notation are described in:

`docs/domain_model.md`

## 9. Reproducibility

The experiment configuration is stored in:

`configs/experiment.json`

### Rebuild the published summary and figures from the saved log

From the project root in a fresh Python 3.11 environment, run:

```powershell
python -m pip install -r requirements-report.txt
python reproduce.py
```

Outputs in reports/rebuilt/ include the summary, both figures and derived_counts.csv. Counts assume positive-class binary F1 and 12,500 positives. The script verifies the recovered scores against all eight saved rows. For dataset download, install requirements-train.txt.

The input is [the original CPU log](data/raw/test_run.jsonl). The summary excludes warm-ups. These commands aggregate saved scores and redraw the figures. The log contains no individual predictions for independent scoring.

### Training code and data

The new CPU implementation reconstructs the protocol from the configuration. The original script that produced the eight archived runs was unavailable. The archived results and new runs have separate output directories. Model initialization, subset order, software versions and timing can differ.

Use a clean Python 3.11–3.13 environment. The first run needs internet access for Hugging Face data and model weights. The original Dockerfile and requirements.txt support the earlier ten-row classical demo.

```powershell
python -m pip install -r requirements-train.txt
python src/train.py --smoke
python src/prepare_dataset.py
python src/train.py --models naive_bayes logistic_regression --sizes 1000 --seeds 42
```

The smoke test exercises all three models on six training and four test examples. Its scores are for debugging only. For offline use, supply --parquet-dir PATH to prepare_dataset.py with train.parquet and test.parquet from the pinned dataset, and --local-model PATH to train.py with a local DistilBERT tokenizer, config and model.safetensors. Training checks the exported CSV hashes against the archived metadata.

Run the complete grid with the following command. This involves 45 fits, including 15 transformer runs. Allow substantial CPU time and several GB of disk space.

```powershell
python src/train.py
```

For a single transformer run use python src/train.py --models distilbert --sizes 5000 --seeds 42. Each seed produces one NumPy permutation. All models share nested prefixes. The transformer uses AdamW, linear decay with warm-up and dynamic padding. Fit time includes tokenization during training and excludes model download and saving. Prediction time includes text preprocessing. All models time the entire test set after separate warm-up batches.

### Verification on the pinned IMDB files

The train and test CSVs matched both archived SHA-256 hashes. With seed 42 and 1,000 training reviews, the reconstructed NumPy permutation gave 75.792% accuracy for NB and 79.520% for LR on 25,000 test reviews. The historical log gives 79.856% and 80.672%. The original row IDs are missing. The planning document calls for stratification, while experiment.json specifies shuffled prefixes. This implementation follows experiment.json. A separate stratified check also differed from the archived scores. The exact cause remains unresolved.

DistilBERT completed a two-epoch smoke test with the pinned pretrained checkpoint. The archived transformer measurements are historical results. Rebuilding the report checks aggregation, while training produces a new experiment.

## 10. New results and checkpoints

The script prints the output directory under runs/imdb or runs/smoke. Each completed setting contains training IDs, predictions, environment details, configuration, warm-up and evaluation logs, and a fitted model. Re-running the command skips finished settings. Use one process per output directory. After a successful invocation, results.jsonl combines completed settings in that directory. Use the printed path in place of RUN_DIR below.

```powershell
python src/process_data.py --input RUN_DIR/results.jsonl --output RUN_DIR/summary.csv
python src/visualize.py --log RUN_DIR/results.jsonl --summary RUN_DIR/summary.csv --outdir RUN_DIR/figures
```

The accuracy chart shows median accuracy and Wilson intervals for single-run settings only. The notebook is in notebooks/01_data_analysis.ipynb.

## 11. References

Maas, A. L. et al. (2011). *Learning Word Vectors for Sentiment Analysis*. Proceedings of ACL.

Dataset: `stanfordnlp/imdb` on Hugging Face.

## 12. License

This project is made available under the MIT License. See `LICENSE`.