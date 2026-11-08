# Domain Model: IMDB Sentiment Classification

## Research scope
This project compares TF-IDF + Multinomial Naive Bayes, TF-IDF + Logistic Regression, and fine-tuned DistilBERT on binary IMDB review sentiment classification. Labels are \(y \in \{0,1\}\), where 0 is negative and 1 is positive.

## Data and prediction model
Let the fixed test set be \(D_{test}=\{(x_i,y_i)\}_{i=1}^{N}\), with \(N=25{,}000\). For a training size \(m \in \{1{,}000,5{,}000,25{,}000\}\) and seed \(s\), a model \(f_{\theta,m,s}\) predicts:
\[
\hat y_i = \arg\max_{c\in\{0,1\}} p_{\theta}(y_i=c\mid x_i).
\]

## DistilBERT loss
For a mini-batch \(B\), the binary classification objective is cross-entropy:
\[
L(\theta;B)=-\frac{1}{|B|}\sum_{i\in B}\sum_{c=0}^{1}
\mathbf{1}[y_i=c]\log p_{\theta}(y_i=c\mid x_i).
\]
The model parameters are updated by AdamW using the configured learning rate, weight decay, and linear warm-up schedule.

## Target metrics
- Accuracy: \(\mathrm{Acc}=\frac{1}{N}\sum_{i=1}^{N}\mathbf{1}[\hat y_i=y_i]\).
- Precision: \(\mathrm{Precision}=\frac{TP}{TP+FP}\).
- Recall: \(\mathrm{Recall}=\frac{TP}{TP+FN}\).
- F1: \(F1=2\frac{\mathrm{Precision}\cdot\mathrm{Recall}}{\mathrm{Precision}+\mathrm{Recall}}\).
- Training time: elapsed wall-clock seconds spent in model fitting/fine-tuning.
- Inference latency: \(\mathrm{Latency}_{example}=\frac{t_{eval}}{N_{timed}}\times1000\) milliseconds per review.
- Batch p95 latency: 95th percentile of measured batch durations, in milliseconds per batch.
- Error rate: \(\mathrm{ErrorRate}=1-\mathrm{Accuracy}\).

## Notation

| Symbol | Meaning |
|---|---|
| \(x_i\) | Input review text |
| \(y_i\) | Ground-truth binary sentiment |
| \(\hat y_i\) | Predicted sentiment |
| \(N\) | Number of test examples |
| \(m\) | Training-set size |
| \(s\) | Random seed |
| \(\theta\) | Trainable model parameters |
| \(p_\theta(y=c\mid x)\) | Predicted probability for class \(c\) |
| \(TP, FP, FN\) | True positives, false positives, false negatives |
| \(t_{eval}\) | Timed inference duration in seconds |
| \(N_{timed}\) | Number of examples included in timed inference |
| \(L\) | Cross-entropy loss |

## Experimental limitation
The uploaded raw log contains only a subset of planned runs. Summary statistics describe completed runs only. A Wilson interval on accuracy quantifies binomial uncertainty over the 25,000 test examples; it is **not** a confidence interval over repeated training seeds. Run-to-run confidence intervals and reliable p95/p99 distributions require additional repetitions. Do not present this partial result as the completed 45-run experiment.
