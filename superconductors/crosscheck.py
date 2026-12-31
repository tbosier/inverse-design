"""Test whether a formula and pressure alone can identify the high-T tail."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np
from ase.data import atomic_numbers
from ase.formula import Formula
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent


def dataset(rows):
    records = defaultdict(set)
    for row in rows:
        if any(
            row[k] == "n/a"
            for k in ["hydrogen_fraction", "mass_ratio", "electronegativity"]
        ):
            continue
        records[row["formula"], float(row["GPa"])].add(float(row["K"]))
    samples = []
    for (formula, pressure), temps in sorted(records.items()):
        counts = Formula(formula).count()
        frac = np.zeros(max(atomic_numbers.values()) + 1)
        for symbol, n in counts.items():
            frac[atomic_numbers[symbol]] = n / sum(counts.values())
        samples.append(
            (
                formula,
                pressure,
                "-".join(sorted(counts)),
                np.r_[frac, pressure],
                median(temps),
            )
        )
    return samples


def validate(samples):
    X = np.array([s[3] for s in samples])
    y = np.array([s[4] for s in samples])
    groups = np.array([s[2] for s in samples])
    predictions = np.zeros_like(y)
    baseline = np.zeros_like(y)
    folds = np.zeros(len(y), int)
    for fold, (train, test) in enumerate(GroupKFold(5).split(X, y, groups), 1):
        if set(groups[train]) & set(groups[test]):
            raise ValueError("Chemistry in training and test")
        model = ExtraTreesRegressor(
            n_estimators=256, min_samples_leaf=2, random_state=20261231, n_jobs=1
        )
        model.fit(X[train], y[train])
        predictions[test] = model.predict(X[test])
        baseline[test] = np.median(y[train])
        folds[test] = fold
    hot = y >= 300
    summary = {
        "samples": len(y),
        "chemistries": len(set(groups)),
        "mae_K": np.abs(predictions - y).mean(),
        "baseline_mae_K": np.abs(baseline - y).mean(),
        "tail_mae_K": np.abs(predictions[hot] - y[hot]).mean(),
        "at_least_300": int(hot.sum()),
        "detected": int((predictions[hot] >= 300).sum()),
        "false_alarm": int((predictions[~hot] >= 300).sum()),
        "max_prediction_K": predictions.max(),
    }
    return summary, list(zip(folds, groups, y, predictions, baseline))


if __name__ == "__main__":
    with (ROOT / "literature.csv").open() as f:
        samples = dataset(csv.DictReader(f))
    summary, results = validate(samples)
    print(json.dumps(summary, indent=2))
    (ROOT / "validation.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (ROOT / "heldout.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "formula",
                "GPa",
                "fold",
                "group",
                "reported_K",
                "predicted_K",
                "baseline_K",
            ]
        )
        for s, result in zip(samples, results):
            writer.writerow([*s[:2], *result])
