# Diabetes prediction

How much does a neural network add over a linear baseline on this small table?
Across five held-out folds, logistic regression had the highest pooled ROC AUC.
The forest missed 12 fewer positive labels at the same cutoff, at the cost of 18 more false positives.

[Benchmark](benchmark.py) · [Fold results](results/folds.csv) · [Tests](test_benchmark.py) · [Original experiment](Diabetes%20Prediction/)

## Results

Each of the 768 rows receives one out-of-fold score. The threshold is 0.50 for all models.

| Model | ROC AUC | Average precision | Accuracy | False positives | False negatives |
|---|---:|---:|---:|---:|---:|
| Training prevalence | 0.4978 | 0.3479 | 65.10% | 0 | 268 |
| Logistic regression | 0.8348 | 0.7063 | 77.34% | 59 | 115 |
| Random forest | 0.8236 | 0.6828 | 76.56% | 77 | 103 |
| Neural network (32, 16) | 0.7994 | 0.6303 | 72.53% | 46 | 165 |

The prior varies slightly between training folds, so its pooled AUC differs from 0.5. Logistic regression ranged from 0.810 to 0.868 across folds. One split schedule cannot establish a reliable ranking across populations. This is a classification exercise with no external or clinical validation.

## Reproduce

Use Python 3.12 in a clean environment from the repository root.

~~~sh
python -m pip install -r requirements.txt
python -m unittest -v
python benchmark.py --out reproduced
~~~

Compare the two CSV files with [results](results/). GitHub Actions also publishes the metrics as a run artifact. The script runs offline after installation and writes only aggregate metrics.

## Evaluation design

- The [bundled CSV](Diabetes%20Prediction/dataset.csv) contains eight features, 500 negative labels and 268 positive labels. The original upload did not document the upstream source or redistribution terms. Verify provenance before reuse.
- Treat zeros in glucose, blood pressure, skin thickness, insulin and BMI as missing by convention. Retain zero pregnancies. Insulin alone has 374 missing values under this assumption.
- Use identical stratified folds for all four estimators with seed 42. Each pipeline estimates medians and robust scaling on its training rows alone. No synthetic examples or outlier filtering enter evaluation.
- The forest uses 200 trees. The small MLP uses early stopping within each training fold. See [summary.csv](results/summary.csv) for the full confusion counts.

## What changed since the notebook?

The original notebook fills missing values by outcome, includes the label during outlier detection and applies scaling and SMOTE before splitting. That exposes information unavailable at prediction time. Its scores should be treated as exploratory.

The saved HDF5 model declares eight inputs, while the notebook also creates dummy features. The pairing is unverified. The benchmark trains fresh models from the CSV and never loads that checkpoint. The original notebook and model remain together for historical review and have separate dependencies.

[MIT license](LICENSE) for project code.
