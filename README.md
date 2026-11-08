# IMDB Sentiment Classification: AccuracyвЂ“Efficiency Trade-offs

**Authors:** Amze Arailym and Bayan Valikhanova  
**Course deliverables:** Task 2 and Task 3 
**Research area:** Machine Learning / Natural Language Processing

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
- The current classical-model inference timing implementation repeats the initial warm-up examples in the timed full-test prediction pass. This may affect reported latency.
- The latency distribution is based on a small number of completed runs.

## 8. Domain Model

The formal mathematical model, cross-entropy loss function, target metrics, and notation are described in:

`docs/domain_model.md`

## 9. Reproducibility

The experiment configuration is stored in:

`configs/experiment.json`

Dataset preparation:

```powershell
python src/prepare_dataset.py
```

Benchmark execution:

```powershell
python src/benchmark.py --config configs/experiment.json
```

Data processing:

```powershell
python src/process_data.py --input data/raw/test_run.jsonl --output data/processed/metrics_summary.csv
```

Visualization:

```powershell
python src/visualize.py
```

Analysis notebook:

`notebooks/01_data_analysis.ipynb`

## 10. Repository Structure

```text
.
в”њв”Ђв”Ђ configs/
в”‚   в””в”Ђв”Ђ experiment.json
в”њв”Ђв”Ђ data/
в”‚   в”њв”Ђв”Ђ raw/
в”‚   в”‚   в””в”Ђв”Ђ test_run.jsonl
в”‚   в””в”Ђв”Ђ processed/
в”‚       в””в”Ђв”Ђ metrics_summary.csv
в”њв”Ђв”Ђ docs/
в”‚   в”њв”Ђв”Ђ METHODOLOGY_PASSPORT.md
в”‚   в””в”Ђв”Ђ domain_model.md
в”њв”Ђв”Ђ notebooks/
в”‚   в””в”Ђв”Ђ 01_data_analysis.ipynb
в”њв”Ђв”Ђ reports/
в”‚   в””в”Ђв”Ђ figures/
в”њв”Ђв”Ђ src/
в”‚   в”њв”Ђв”Ђ benchmark.py
в”‚   в”њв”Ђв”Ђ analyze_results.py
в”‚   в”њв”Ђв”Ђ prepare_dataset.py
в”‚   в”њв”Ђв”Ђ process_data.py
в”‚   в””в”Ђв”Ђ visualize.py
в”њв”Ђв”Ђ README.md
в””в”Ђв”Ђ requirements.txt
```

## 11. References

Maas, A. L. et al. (2011). *Learning Word Vectors for Sentiment Analysis*. Proceedings of ACL.

Dataset: `stanfordnlp/imdb` on Hugging Face.

## 12. License

This project is made available under the MIT License. See `LICENSE`.