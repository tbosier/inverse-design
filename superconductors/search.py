"""Rank possible mixed guest sites using only published parent calculations."""

import csv
import re
from itertools import combinations
from pathlib import Path
from statistics import median

from inverse_design import Constraint, Problem, Variable, solve

ROOT = Path(__file__).resolve().parent
TARGET = 300
PRESSURES = {16: 350, 17: 300}


def parents(rows, h):
    pattern = re.compile(r"Li2([A-Z][a-z]?)H" + str(h))
    nearby = {}
    for r in rows:
        match = pattern.fullmatch(r["formula"])
        if not match:
            continue
        p = float(r["GPa"])
        if abs(p - PRESSURES[h]) <= 50:
            nearby.setdefault(match[1], {}).setdefault(p, set()).add(float(r["K"]))
    result = {}
    for name, points in nearby.items():
        p = min(points, key=lambda p: (abs(PRESSURES[h] - p), p))
        result[name] = (p, median(points[p]))
    return result


def design(rows, h):
    baseline = parents(rows, h)
    choices = sorted(baseline)

    def metrics(x):
        a, b = choices[int(x["first"])], choices[int(x["second"])]
        p1, t1 = baseline[a]
        p2, t2 = baseline[b]
        return {
            "different": float(a != b),
            "weaker_parent_K": min(t1, t2),
            "pressure_mismatch_GPa": max(
                abs(PRESSURES[h] - p1), abs(PRESSURES[h] - p2)
            ),
        }

    problem = Problem(
        [Variable(k, 0, len(choices) - 1, step=1) for k in ("first", "second")],
        metrics,
        {"weaker_parent_K": -1},
        constraints=[Constraint("different", low=1)],
    )
    pick = solve(problem, seed=20261231 + h, generations=32)
    pair = sorted(choices[int(pick.design[k])] for k in ("first", "second"))
    table = []
    for i, j in combinations(range(len(choices)), 2):
        a, b = choices[i], choices[j]
        p1, t1 = baseline[a]
        p2, t2 = baseline[b]
        table.append(
            {
                "H": h * 2,
                "GPa": PRESSURES[h],
                "A": a,
                "B": b,
                "parent_A_K": t1,
                "parent_B_K": t2,
                "parent_A_GPa": p1,
                "parent_B_GPa": p2,
                **metrics({"first": i, "second": j}),
                "engine_pick": [a, b] == pair,
            }
        )
    if pick.metrics["weaker_parent_K"] != max(t["weaker_parent_K"] for t in table):
        raise RuntimeError("Search missed the discrete optimum")
    return sorted(table, key=lambda t: -t["weaker_parent_K"])


def output(path, rows):
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    with (ROOT / "parents.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    table = [t for h in PRESSURES for t in design(rows, h)]
    output(ROOT / "pair_search.csv", table)
    for t in table:
        if t["engine_pick"]:
            print(t)
