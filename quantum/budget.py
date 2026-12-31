"""Retrospective recovery of tabulated high-Tc entries with a limited review budget."""

import csv
import gzip
import json
import math
import re
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent


def recovery(rows, field):
    ranked = sorted(rows, key=lambda r: -float(r[field]))

    def hot(r):
        return float(r["K"]) >= 300

    result = []
    for budget in [10, 20, math.ceil(0.05 * len(rows)), math.ceil(0.1 * len(rows))]:
        hits = [r for r in ranked[:budget] if hot(r)]
        result.append(
            {
                "reviewed": budget,
                "hits": len(hits),
                "families": len({r["held_out_family"] for r in hits}),
                "random_expected_hits": budget * sum(map(hot, rows)) / len(rows),
                "minimum_hit_GPa": min((float(r["GPa"]) for r in hits), default=None),
            }
        )
    return result


def archived_times():
    times = []
    for file in (ROOT / "data" / "raw").glob("*/pw.out.gz"):
        with gzip.open(file, "rt") as f:
            match = re.search(
                r"PWSCF\s+:.*CPU\s+(?:(\d+)m\s*)?([0-9.]+)s WALL", f.read()
            )
        if match is None:
            raise ValueError(f"Missing wall time in {file}")
        times.append(int(match[1] or 0) * 60 + float(match[2]))
    return {
        "jobs": len(times),
        "minimum_seconds": min(times),
        "median_seconds": median(times),
        "maximum_seconds": max(times),
    }


def analyze():
    with (ROOT / "search_results" / "heldout.csv").open() as f:
        records = list(csv.DictReader(f))
    by_pressure = []
    for start, stop in [(-1, 50), (50, 100), (100, 200), (200, math.inf)]:
        ranked = sorted(
            (r for r in records if start < float(r["GPa"]) <= stop),
            key=lambda r: -float(r["predicted_K"]),
        )
        hits = [i for i, r in enumerate(ranked, 1) if float(r["K"]) >= 300]
        by_pressure.append(
            {
                "above_GPa": start if start >= 0 else None,
                "through_GPa": stop if math.isfinite(stop) else None,
                "entries": len(ranked),
                "hot_entries": len(hits),
                "first_hit_rank": hits[0] if hits else None,
            }
        )
    return {
        "entries": len(records),
        "hot_entries": sum(float(r["K"]) >= 300 for r in records),
        "hold_out_family": recovery(records, "predicted_K"),
        "hold_out_formula": recovery(records, "formula_holdout_K"),
        "hold_out_family_by_pressure": by_pressure,
        "electronic_wall_times": archived_times(),
    }


if __name__ == "__main__":
    print(json.dumps(analyze(), indent=2))
