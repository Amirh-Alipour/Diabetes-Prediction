# Diabetes Prediction evaluation history

The following revisions track changes to the evaluation protocol. The repository has no tagged release as of 28 December 2026. Dates use UTC.

## 28 December 2026 · Label independence

The [new regression test](https://github.com/Amirh-Alipour/Diabetes-Prediction/commit/38131a0fd00ce2a4475e5505bfabd59811997198) changes the labels on a fixed set of measurements. In both assignments, the missing values receive the same training median. The test makes the original source of leakage easy to reproduce on a small example.

## 26–27 December 2026 · Revised benchmark

The [benchmark revision](https://github.com/Amirh-Alipour/Diabetes-Prediction/commit/76dc976266a1dc6bb2834e79d17c49580ce6fe06) fits imputation and scaling within each of five training folds. It evaluates a prevalence baseline, logistic regression, a random forest and a small neural network on identical splits. The [evaluation notes](https://github.com/Amirh-Alipour/Diabetes-Prediction/commit/af6a35198a91dfe84023119195e4e40aac325963) explain the change in preprocessing.

At the fixed 0.50 threshold, the forest missed 103 positives compared with 115 for logistic regression. It also raised 77 false alarms compared with 59. [Full confusion counts](results/summary.csv).

To repeat the evaluation, use the [tested snapshot](https://github.com/Amirh-Alipour/Diabetes-Prediction/tree/38131a0fd00ce2a4475e5505bfabd59811997198) with Python 3.12 and the pinned dependencies.

~~~sh
python -m unittest -v
python benchmark.py --out reproduced
~~~

Compare both CSVs with [the stored results](results/). These numbers describe one dataset and one set of folds.

## 28–31 March 2025 · Original experiment

The notebook progressed from [exploration](https://github.com/Amirh-Alipour/Diabetes-Prediction/commit/5bb7983398f929b5a05f2f7a629f3ffc511dc8b0) and [outlier filtering](https://github.com/Amirh-Alipour/Diabetes-Prediction/commit/4a32bbc2f2b069ddf93b2858528aef257d40442f) to a [train/test split](https://github.com/Amirh-Alipour/Diabetes-Prediction/commit/da225c445ed00e305ece973c69bb9c52e2c6ef4a), [random forest](https://github.com/Amirh-Alipour/Diabetes-Prediction/commit/07c22bdddd2cefb7de179a5dbabff5ea29bd0e5f) and [neural network](https://github.com/Amirh-Alipour/Diabetes-Prediction/commit/a8b17d415f8a3b1c012331fa6db776e3f780bc4a).

The [original notebook](https://github.com/Amirh-Alipour/Diabetes-Prediction/blob/a8b17d415f8a3b1c012331fa6db776e3f780bc4a/Diabetes%20Prediction/main.ipynb) used the target label when filling missing values and ran scaling and SMOTE before the split. Those choices make its scores unsuitable as a baseline for measuring improvement. The revised benchmark trains fresh models from the CSV.
