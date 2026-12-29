"""Reproducible, paired out-of-fold evaluation on the bundled table."""
import argparse
import csv
from pathlib import Path

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "Diabetes Prediction" / "dataset.csv"
FIELDS = "Pregnancies Glucose BloodPressure SkinThickness Insulin BMI DiabetesPedigreeFunction Age Outcome".split()
SEED = 42


def load(path=DATA):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream)
        if next(rows, []) != FIELDS:
            raise ValueError("Unexpected columns or order")
        values = np.asarray(list(rows), dtype=float)
    if values.ndim != 2 or values.shape[1] != len(FIELDS) or not np.isfinite(values).all():
        raise ValueError("Expected nine finite numeric columns")
    X, y = values[:, :-1].copy(), values[:, -1]
    if not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("Expected binary Outcome")
    X[:, 1:6] = np.where(X[:, 1:6] == 0, np.nan, X[:, 1:6])
    return X, y.astype(int)


def models():
    return {
        "Prior": DummyClassifier(strategy="prior"),
        "Logistic": LogisticRegression(max_iter=1000),
        "Forest": RandomForestClassifier(n_estimators=200, random_state=SEED),
        "MLP": MLPClassifier(hidden_layer_sizes=(32, 16), early_stopping=True,
                             max_iter=500, random_state=SEED),
    }


def pipeline(model):
    return make_pipeline(SimpleImputer(strategy="median"), RobustScaler(), model)


def splits(X, y, seed=SEED):
    return StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y)


def scores(y, prob):
    pred = prob >= 0.5
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return [f"{v:.4f}" for v in (roc_auc_score(y, prob), average_precision_score(y, prob),
                                 accuracy_score(y, pred))] + [tn, fp, fn, tp]


def predictions(X, y, names, split_seed):
    """Share each train/test partition across the requested models."""
    oof = {key: np.full(len(y), np.nan) for key in names}
    folds = []
    with threadpool_limits(limits=1):
        for fold, (train, test) in enumerate(splits(X, y, split_seed), 1):
            estimators = models()
            for name in names:
                fit = pipeline(estimators[name]).fit(X[train], y[train])
                prob = fit.predict_proba(X[test])[:, 1]
                oof[name][test] = prob
                folds.append([fold, name, *scores(y[test], prob)])
    return oof, folds


def paired_auc(X, y, split_seed):
    oof, _ = predictions(X, y, ("Logistic", "Forest"), split_seed)
    logit = roc_auc_score(y, oof["Logistic"])
    forest = roc_auc_score(y, oof["Forest"])
    return logit, forest, logit - forest


def evaluate(X, y):
    names = list(models())
    oof, folds = predictions(X, y, names, SEED)
    return [[key, *scores(y, oof[key])] for key in names], folds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--out", type=Path, default=ROOT / "results")
    mode.add_argument("--compare-seeds", type=int, nargs="+", metavar="SEED",
                      help="Print paired logistic and forest AUC for each split instead of writing files")
    args = parser.parse_args()
    if args.compare_seeds:
        if any(s < 0 or s >= 2**32 for s in args.compare_seeds):
            parser.error("Split seeds must be unsigned 32-bit integers")
        X, y = load()
        print("split_seed,logistic_auc,forest_auc,logistic_minus_forest")
        for seed in args.compare_seeds:
            values = paired_auc(X, y, seed)
            print(seed, *(f"{v:.6f}" for v in values), sep=",")
        return
    out = args.out
    summary, folds = evaluate(*load())
    out.mkdir(parents=True, exist_ok=True)
    header = "model roc_auc average_precision accuracy tn fp fn tp".split()
    for file, fields, rows in [("summary", header, summary), ("folds", ["fold", *header], folds)]:
        with (out / (file + ".csv")).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(fields)
            writer.writerows(rows)
    print((out / "summary.csv").read_text())


if __name__ == "__main__":
    main()
