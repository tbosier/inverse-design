"""Pressure–temperature screening with separate data, prediction and evidence tracks."""

import csv
import json
import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold

from .collect import save_table
from .crosscheck import dataset

ROOT = Path(__file__).resolve().parent
LIMITS = (0.0001, 1, 10, 50, 100, 300)
TARGET = 300.0


def aggregate(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["formula"], float(r["GPa"])].append(r)
    result = []
    for (name, p), observations in groups.items():
        values = sorted({float(r["K"]) for r in observations})
        result.append(
            {
                "formula": name,
                "GPa": p,
                "K": median(values),
                "min_K": values[0],
                "max_K": values[-1],
                "workbook_rows": " ".join(r["row"] for r in observations),
            }
        )
    return result


def pareto(records, key="K", cost="GPa"):
    """Maximize the score and minimize the cost, preserving mutual ties."""
    best = -math.inf
    winners = []
    ordered = sorted(records, key=lambda t: (t[cost], -t[key], t["formula"]))
    for r in ordered:
        if r[key] > best or (
            winners and r[cost] == winners[-1][cost] and r[key] == best
        ):
            winners.append(r)
            best = r[key]
    return winners


def cap_table(points):
    return [
        dict(
            cap_GPa=cap,
            **max(
                (r for r in points if r["GPa"] <= cap),
                key=lambda r: (r["K"], -r["GPa"]),
            ),
        )
        for cap in LIMITS
    ]


def uncertain(samples):
    """Rotate three training folds, a distinct calibration fold, and a test fold.

    Use one maximum overprediction per calibration family to set a one-sided
    empirical penalty. This is a stress test, not a guaranteed coverage bound
    for publication-biased data or a validated uncertainty on experimental Tc.
    """
    x = np.array([s[3] for s in samples])
    y = np.array([s[4] for s in samples])
    groups = np.array([s[2] for s in samples])
    folds = [t for _, t in GroupKFold(5).split(x, y, groups)]
    results = []
    for i, test in enumerate(folds):
        cal = folds[(i + 1) % 5]
        train = np.concatenate([folds[(i + j) % 5] for j in (2, 3, 4)])
        if set(groups[test]) & set(groups[train]) or set(groups[cal]) & set(
            groups[np.r_[train, test]]
        ):
            raise ArithmeticError("Leaked chemistry")
        model = ExtraTreesRegressor(
            n_estimators=256, min_samples_leaf=2, n_jobs=1, random_state=20261231
        )
        model.fit(x[train], y[train])
        err = model.predict(x[cal]) - y[cal]
        per_family = sorted(
            max(err[groups[cal] == group]) for group in set(groups[cal])
        )
        ix = min(len(per_family), math.ceil(0.9 * (len(per_family) + 1))) - 1
        penalty = max(0.0, float(per_family[ix]))
        support = x[train, :-1].max(0) > 0
        for j, estimated in zip(test, model.predict(x[test])):
            name, pressure, chemistry, _, label = samples[j]
            allowed = (
                not ((x[j, :-1] > 0) & ~support).any()
                and x[train, -1].min() <= pressure <= x[train, -1].max()
            )
            results.append(
                {
                    "fold": i + 1,
                    "formula": name,
                    "group": chemistry,
                    "GPa": pressure,
                    "reported_K": label,
                    "predicted_K": float(estimated),
                    "penalty_K": penalty,
                    "score_K": float(estimated) - penalty,
                    "in_support": bool(allowed),
                }
            )
    return results


@dataclass(frozen=True)
class Evidence:
    """All entries must refer to the same composition, phase and pressure.

    Missing evidence is recorded as unknown. A sensitivity lower value must come from
    documented sensitivity tests on the pairing calculation. Neither a central
    estimate nor a formula-model uncertainty penalty can substitute for it.
    """

    formula: str
    GPa: float
    phase: str
    screen_K: float
    source: str
    assessment: str = "published calculation"
    metal: bool | None = None
    hull_consistent: bool | None = None
    phonons_clear: bool | None = None
    nuclear_effects_checked: bool | None = None
    epc: float | None = None
    wlog_K: float | None = None
    sensitivity_low_K: float | None = None

    def assess(self):
        gaps = []
        for k in (
            "metal",
            "hull_consistent",
            "phonons_clear",
            "nuclear_effects_checked",
        ):
            v = getattr(self, k)
            if v is not True:
                gaps.append(k + (" unknown" if v is None else " failed"))
        for k in ("epc", "wlog_K"):
            v = getattr(self, k)
            if v is None or not math.isfinite(v) or v <= 0:
                gaps.append(k + " missing")
        passes_physics = not gaps
        if self.sensitivity_low_K is None or not math.isfinite(self.sensitivity_low_K):
            gaps.append("sensitivity lower value missing")
        elif self.sensitivity_low_K <= TARGET or self.sensitivity_low_K > self.screen_K:
            gaps.append("sensitivity lower value does not clear target")
        if self.screen_K <= TARGET:
            gaps.append("reported or screening value does not clear target")
        return {
            **asdict(self),
            "physics_filters_met": passes_physics,
            "qualifies": not gaps,
            "limitations": " | ".join(gaps),
        }


def screen(rows):
    levels = aggregate(rows)
    envelope = pareto(levels)
    caps = cap_table(levels)
    checked = uncertain(dataset(rows))
    allowed = [r for r in checked if r["in_support"]]
    robust = pareto(allowed, "score_K")
    # Insert audited evidence by hand from sources. A row in the workbook by
    # itself does not provide the full structural, stability and uncertainty data.
    with (ROOT / "evidence.json").open() as f:
        audit = [Evidence(**r).assess() for r in json.load(f)]
    reviewed = {(r["formula"], r["GPa"]) for r in audit}
    for r in levels:
        if r["K"] <= TARGET or (r["formula"], r["GPa"]) in reviewed:
            continue
        audit.append(
            Evidence(
                r["formula"],
                r["GPa"],
                "unverified",
                r["K"],
                "https://zenodo.org/records/14800413",
                assessment="table only, workbook rows " + r["workbook_rows"],
            ).assess()
        )
    assessed = [
        r
        for r in audit
        if r["physics_filters_met"] and r["sensitivity_low_K"] is not None
    ]
    physical = pareto(assessed, "sensitivity_low_K")
    qualified = pareto([r for r in audit if r["qualifies"]], "sensitivity_low_K")
    results = {
        "target_K_strictly_above": TARGET,
        "caps": caps,
        "reported_frontier": envelope,
        "eligible_frontier": qualified,
        "stability_frontier": physical,
        "assessed_rows": len(audit),
        "table_only": sum(r["phase"] == "unverified" for r in audit),
        "groups": len(levels),
        "over_target_pairs": sum(r["K"] > TARGET for r in levels),
        "min_pressure_reported_GPa": min(r["GPa"] for r in levels if r["K"] > TARGET),
        "ml_points": len(checked),
        "outside_support": len(checked) - len(allowed),
        "penalty_by_fold_K": {r["fold"]: r["penalty_K"] for r in checked},
        "max_penalized_K": max(r["score_K"] for r in allowed),
        "ml_over_target_after_penalty": sum(r["score_K"] > TARGET for r in allowed),
    }
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    for name, table in [
        ("stability_frontier", physical),
        ("pressure_frontier", envelope),
        ("pressure_caps", caps),
        ("model_stress_test", checked),
        ("penalized_frontier", robust),
        ("evidence_audit", audit),
        ("over_300", [r for r in levels if r["K"] > TARGET]),
    ]:
        save_table(out / (name + ".csv"), table)
    (out / "frontier.json").write_text(json.dumps(results, indent=2) + "\n")
    return results


if __name__ == "__main__":
    with (ROOT / "literature.csv").open() as stream:
        result = screen(list(csv.DictReader(stream)))
    print(
        {
            k: v
            for k, v in result.items()
            if k not in ("caps", "reported_frontier", "stability_frontier")
        }
    )
