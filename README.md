# Diabetes prediction

This project revisits a mistake in my [original notebook](Diabetes%20Prediction/main.ipynb). The function `median_by_outcome` used the diabetes label to fill in missing measurements. For a new observation, that would require knowing the answer before making a prediction.

The [revised benchmark](benchmark.py) compares a prevalence baseline and three classifiers on the same five folds. Each pipeline estimates medians and scaling parameters from its training rows alone. The old notebook remains available so the two approaches can be checked side by side.

[Fold results](results/folds.csv) · [Tests](test_benchmark.py) · [Original experiment](Diabetes%20Prediction/) · [Evaluation history](CHANGELOG.md)

## From the notebook to the benchmark

I started this project in March 2025. My [original notebook](https://github.com/Amirh-Alipour/Diabetes-Prediction/blob/a8b17d415f8a3b1c012331fa6db776e3f780bc4a/Diabetes%20Prediction/main.ipynb) covers exploratory analysis, missing values, feature preparation, a random forest and a neural network. It remains available with its original evaluation mistakes.

For the December 2026 revision, AI helped identify leakage, implemented the [fold-by-fold benchmark and tests](https://github.com/Amirh-Alipour/Diabetes-Prediction/commit/76dc976266a1dc6bb2834e79d17c49580ce6fe06), generated the result tables and helped write the documentation. AI also added the [paired comparison across split seeds](https://github.com/Amirh-Alipour/Diabetes-Prediction/pull/2). The results below come from that revision.

## Results

Each of the 768 rows receives one out-of-fold score. The threshold is 0.50 for all models.

| Model | ROC AUC | Average precision | Accuracy | False positives | False negatives |
|---|---:|---:|---:|---:|---:|
| Training prevalence | 0.4978 | 0.3479 | 65.10% | 0 | 268 |
| Logistic regression | 0.8348 | 0.7063 | 77.34% | 59 | 115 |
| Random forest | 0.8236 | 0.6828 | 76.56% | 77 | 103 |
| Neural network (32, 16) | 0.7994 | 0.6303 | 72.53% | 46 | 165 |

Logistic regression had the highest pooled ROC AUC. At the same cutoff, the neural network missed 50 more positives.

The harder choice is between logistic regression and the forest. Their accuracies are less than a percentage point apart. At 0.50, the forest missed 12 fewer positives and raised 18 more false alarms. Choosing a cutoff requires weighing the costs of these two errors.

The training prevalence changes slightly between folds, which explains the baseline AUC of 0.4978. Logistic regression's AUC ranged from 0.810 to 0.868. These results cover one set of five folds and have no external or clinical validation.

## Reproduce

Use Python 3.12 in a clean environment from the repository root.

~~~sh
python -m pip install -r requirements.txt
python -m unittest -v
python benchmark.py --out reproduced
~~~

Compare the two CSV files with [results](results/). GitHub Actions also publishes the metrics as a run artifact. The script runs offline after installation and writes only aggregate metrics.

## Sensitivity to the split

Run `python benchmark.py --compare-seeds 42 101 102 103 104 105` to print a CSV comparison without overwriting the published results. Each seed changes the stratified five-fold partition. The two classifiers use the same folds within each run and the forest keeps its original random seed.

Across these six partitions, the pooled out-of-fold ROC AUC difference (logistic minus forest) ranged from 0.005507 to 0.013470. These runs reuse the same 768 records. The range describes sensitivity to partitioning and cannot serve as a confidence interval for new patients.

## Evaluation design

- The [bundled CSV](Diabetes%20Prediction/dataset.csv) contains eight features, 500 negative labels and 268 positive labels. The original upload did not document the upstream source or redistribution terms. Verify provenance before reuse.
- Treat zeros in glucose, blood pressure, skin thickness, insulin and BMI as missing by convention. Retain zero pregnancies. Insulin alone has 374 missing values under this assumption.
- Use identical stratified folds for all four estimators with seed 42. Each pipeline estimates medians and robust scaling on its training rows alone. No synthetic examples or outlier filtering enter evaluation.
- The forest uses 200 trees. The small MLP uses early stopping within each training fold. See [summary.csv](results/summary.csv) for the full confusion counts.

## Why the labels matter

Suppose four known measurements are 1, 2, 8 and 10. The first two belong to class 0 and the other two to class 1. The old rule would fill two missing entries with 1.5 and 9 solely because their labels differ. With all four measurements in the training fold, the revised rule fills both with 5.

The [regression test](test_benchmark.py#L44-L51) changes the labels while keeping the measurements fixed. Both missing entries must still receive 5. The [benchmark change](https://github.com/Amirh-Alipour/Diabetes-Prediction/commit/76dc976266a1dc6bb2834e79d17c49580ce6fe06) preserves the old notebook for comparison.

## Reading the old notebook

The notebook also included the outcome column in its outlier check and ran scaling and SMOTE before the train/test split. The revised benchmark omits outlier filtering and oversampling. Since the evaluation protocols differ, a score change between the notebook and the benchmark cannot be attributed to a better model.

The saved HDF5 model declares eight inputs, while the notebook also creates dummy features. The pairing is unverified. The benchmark trains fresh models from the CSV and never loads that checkpoint. The original notebook and model remain together for historical review and have separate dependencies.

[MIT license](LICENSE) for project code.
