"""Batch generation and validation of a deliberately simple formula surrogate."""

import csv
import math
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import median

import numpy as np
import torch

STUDY = Path(__file__).resolve().parents[1] / "superconductors"
PRESSURES = (0, 1, 10, 25, 50, 75, 100, 125, 150, 175, 200, 250, 300)


def literature():
    grouped = defaultdict(set)
    with (STUDY / "literature.csv").open() as stream:
        for row in csv.DictReader(stream):
            grouped[row["formula"], float(row["GPa"])].add(float(row["K"]))
    return [
        {"formula": f, "GPa": p, "K": median(v)}
        for (f, p), v in sorted(grouped.items())
    ]


def reduced(formula):
    # The only parenthesized integral entry in this particular workbook.
    if formula == "Ba(AuH2)2":
        formula = "BaAu2H4"
    if not re.fullmatch(r"([A-Z][a-z]?[0-9]*){3}", formula):
        return None
    counts = {e: int(q or 1) for e, q in re.findall(r"([A-Z][a-z]?)([0-9]*)", formula)}
    if len(counts) != 3 or "H" not in counts:
        raise ValueError(formula)
    divisor = math.gcd(*counts.values())
    return tuple(sorted((e, v // divisor) for e, v in counts.items()))


def generate(train):
    """Exclude all known reduced stoichiometries at every pressure."""
    seen = {r["composition"] for r in train}
    counts = Counter(e for r in train for e, n in r["composition"] if e != "H")
    pool = sorted(e for e, n in counts.items() if n >= 20)
    for a, b in combinations(pool, 2):
        for i, j in ((1, 1), (2, 1), (1, 2)):
            for h in (6, 8, 12, 18) if i == j else (8, 12, 16, 17, 18, 24):
                composition = tuple(sorted([(a, i), (b, j), ("H", h)]))
                if composition in seen:
                    continue
                f = (
                    a
                    + ("" if i == 1 else str(i))
                    + b
                    + ("" if j == 1 else str(j))
                    + "H"
                    + str(h)
                )
                for p in PRESSURES:
                    yield {"formula": f, "GPa": p, "composition": composition}


def features(rows, columns, device):
    x = np.zeros((len(rows), len(columns) + 2))
    for i, row in enumerate(rows):
        atoms = dict(row["composition"])
        h = atoms.pop("H")
        others = sum(atoms.values())
        for element, n in atoms.items():
            x[i, columns[element]] = n / others
        x[i, -2] = 4 * h / (h + others)
        x[i, -1] = row["GPa"] / 125
    return torch.as_tensor(x, device=device)


@torch.no_grad()
def predict(x, train, y, excluded=None):
    """Isotropic Gaussian regression. The fixed width has no tuned fit parameters."""
    square = torch.cdist(x, train).square()
    if excluded is not None:
        square.masked_fill_(excluded, float("inf"))
    weights = torch.softmax(-8 * square, dim=1)
    # Keep tie-breaking stable between BLAS/CUDA backends for the ablation.
    d = square.amin(dim=1)
    nearest = (square * 1e10).round().argmin(dim=1)
    return (weights @ y).cpu().numpy(), d.sqrt().cpu().numpy(), nearest.cpu().numpy()


def batch(known, device):
    train = [
        {**r, "composition": c}
        for r in known
        if (c := reduced(r["formula"])) is not None
    ]
    columns = {
        e: i
        for i, e in enumerate(
            sorted({e for r in train for e, n in r["composition"] if e != "H"})
        )
    }
    x = features(train, columns, device)
    labels = np.array([r["K"] for r in train])
    y = torch.as_tensor(labels, device=device)
    # Exclude entire element combinations, including every pressure and stoichiometry.
    groups = ["-".join(e for e, n in r["composition"]) for r in train]
    families, ids = np.unique(groups, return_inverse=True)
    forbidden = torch.as_tensor(ids[:, None] == ids[None, :], device=device)
    cv, dist, _ = predict(x, x, y, forbidden)
    # A second test allows other hydrogen ratios in the same family but hides
    # every pressure of the exact reduced composition being evaluated.
    _, form_ids = np.unique([str(r["composition"]) for r in train], return_inverse=True)
    form_cv, _, _ = predict(
        x, x, y, torch.as_tensor(form_ids[:, None] == form_ids[None, :], device=device)
    )
    err = cv - labels
    worst = np.array([np.max(err[ids == i]) for i in range(len(families))])
    penalty = max(float(np.quantile(worst, 0.90, method="higher")), 0.0)
    cutoff = float(np.quantile(dist, 0.9, method="higher"))
    hot = labels >= 300
    stress = {
        "held_out_rows": len(train),
        "families": len(families),
        "MAE_K": float(abs(err).mean()),
        "high_tail_MAE_K": float(abs(err[hot]).mean()),
        "at_least_300K": int(hot.sum()),
        "detected": int(np.sum(hot & (cv >= 300))),
        "false_alarms": int(np.sum((~hot) & (cv >= 300))),
        "penalty_K": penalty,
        "support_radius": cutoff,
        "leave_formula_out": {
            "MAE_K": float(abs(form_cv - labels).mean()),
            "high_tail_MAE_K": float(abs(form_cv[hot] - labels[hot]).mean()),
            "detected": int(np.sum(hot & (form_cv >= 300))),
            "false_alarms": int(np.sum((~hot) & (form_cv >= 300))),
        },
    }
    validation = [
        {
            "formula": r["formula"],
            "GPa": r["GPa"],
            "K": r["K"],
            "held_out_family": g,
            "predicted_K": float(v),
            "formula_holdout_K": float(fv),
        }
        for r, g, v, fv in zip(train, groups, cv, form_cv, strict=True)
    ]
    generated = list(generate(train))
    # Bound temporary memory on CPUs and smaller GPUs.
    estimates = []
    large_gpu = device == "cuda" and torch.cuda.mem_get_info()[0] > 4 * 1024**3
    chunk = len(generated) if large_gpu else 4096
    for j in range(0, len(generated), chunk):
        part = generated[j : j + chunk]
        query = features(part, columns, device)
        tc, nearest, index = predict(query, x, y)
        drop = torch.as_tensor(ids[index, None] == ids[None, :], device=device)
        masked, _, _ = predict(query, x, y, drop)
        for r, temp, d, n, alternative in zip(
            part, tc, nearest, index, masked, strict=True
        ):
            estimates.append(
                {
                    "formula": r["formula"],
                    "GPa": r["GPa"],
                    "predicted_K": float(temp),
                    "score_K": float(temp) - penalty,
                    "distance": float(d),
                    "supported": bool(d <= cutoff),
                    "nearest_formula": train[n]["formula"],
                    "nearest_GPa": train[n]["GPa"],
                    "without_nearest_family_K": float(alternative),
                }
            )
    return estimates, stress, validation
