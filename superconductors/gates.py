"""Replay or budget a zero-pressure search using cached phase and model data."""

import argparse
import csv
import gzip
import json
import math
import re
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "superconductors/results/gates"
FORCE = 0.20
STRESS = 3.0
SITES = 20


def formulas():
    """Retrieve exact proposal labels from the zero-pressure slice only."""
    with gzip.open(ROOT / "quantum/search_results/generated.csv.gz", "rt") as f:
        names = {r["formula"]: "" for r in csv.DictReader(f) if float(r["GPa"]) == 0}
    with (OUT.parent / "ambient_followup/formulas.csv").open() as f:
        names.update((r["formula"], r["HTSC_2025_entry"]) for r in csv.DictReader(f))
    return names


@dataclass(frozen=True)
class Policy:
    hull_meV: float = 50
    gap_eV: float = 0.05
    minimum_cm1: float = 25

    def __post_init__(self):
        if any(not math.isfinite(x) or x < 0 for x in asdict(self).values()):
            raise ValueError("Expected finite nonnegative screening limits")


def level1(row, policy):
    """Return a spending decision. Missing hull or gap data stay unknown."""
    if row.get("target_GPa", 0) != 0:
        raise ValueError("Ambient data only")
    if row.get("previously_checked"):
        return "control"
    for key, limit, reason in (
        ("hull_meV", policy.hull_meV, "hull"),
        ("gap_hint_eV", policy.gap_eV, "gap_hint"),
    ):
        value = row.get(key)
        if value is not None:
            if not math.isfinite(value) or value < 0:
                raise ValueError(key)
            if value > limit:
                return reason
    if not row.get("atoms"):
        return "need_cell"
    return "screen"


def index_by_formula(rows):
    index = defaultdict(list)
    for tag, row in rows.items():
        index[row["formula"]].append((tag, row))
    return index


def filter_index(names, index, policy):
    waiting = []
    decisions = {}
    for name in names:
        matches = index.get(name)
        if not matches:
            waiting.append(name)
            continue
        for tag, row in matches:
            decisions[tag] = level1(row, policy)
    return waiting, decisions


def level2(row, model, policy):
    if not model:
        return "unscored"
    if row["source"] == "prototype":
        side = model.get("a_A")
        if (
            model.get("bracketed") is not True
            or side is None
            or not math.isfinite(side)
            or side <= 0
        ):
            return "volume"
    force, stress = model.get("force_eV_A"), model.get("peak_stress_GPa")
    if force is None or stress is None:
        return "unscored"
    if not all(math.isfinite(x) and x >= 0 for x in (force, stress)):
        raise ValueError("Invalid force or stress")
    if force > FORCE or stress > STRESS:
        return "relax"
    if row["atoms"] > SITES:
        return "large_cell"
    soft = model.get("softest_cm1")
    if soft is None or not math.isfinite(soft):
        return "unscored"
    return "recheck_modes" if soft <= policy.minimum_cm1 else "eligible"


def shortlist(records, budget):
    """Reserve audit and exploration capacity. Fill unused places from the other pool."""
    if budget < 0:
        raise ValueError("Budget must be nonnegative")
    good = [r for r in records if r["level2"] == "eligible"]
    known = [r for r in good if r["source"] != "prototype"]
    trial = [r for r in good if r["source"] == "prototype"]
    flagged = [r for r in records if r["level2"] in {"relax", "recheck_modes"}]

    def prior(r):
        hull = r.get("hull_meV")
        return (
            r.get("gap_hint_eV") is None,
            math.inf if hull is None else hull,
            r["atoms"],
            r["id"],
        )

    known.sort(key=prior)
    trial.sort(key=lambda r: (-r["softest_cm1"], r["id"]))
    flagged.sort(key=prior)
    chosen = []
    seen = set()

    def take(pool, reason, limit):
        for r in pool:
            if len(chosen) >= budget or limit <= 0:
                break
            system = tuple(sorted(re.findall(r"[A-Z][a-z]?", r["formula"])))
            if system not in seen:
                chosen.append(dict(slot=len(chosen) + 1, route=reason, **r))
                limit -= 1
                seen.add(system)

    take(flagged, "audit", budget // 8)
    take(trial, "explore", budget // 4)
    take(known, "catalog", budget)
    take(trial, "explore", budget)
    return chosen


def screen(names, rows, models, policy, budget, completed=frozenset()):
    index = index_by_formula(rows)
    waiting, first = filter_index(names, index, policy)
    if first.keys() != rows.keys() or models.keys() - rows.keys():
        raise ValueError("Phase ID or proposal missing from the input index")
    records = []
    for tag in sorted(rows):
        row = rows[tag]
        m = models.get(tag, {})
        next_step = level2(row, m, policy) if first[tag] == "screen" else "deferred"
        records.append(
            dict(
                id=tag,
                target_GPa=0,
                **{k: v for k, v in row.items() if k != "target_GPa"},
                **m,
                level1=first[tag],
                level2=next_step,
            )
        )
    queue = shortlist([r for r in records if r["id"] not in completed], budget)
    summary = {
        "target_GPa": 0,
        "policy": asdict(policy),
        "max_force_eV_A": FORCE,
        "max_stress_GPa": STRESS,
        "max_probe_atoms": SITES,
        "budget": budget,
        "excluded_from_queue": sorted(rows.keys() & completed),
        "formulas": len(names),
        "awaiting_structure": len(waiting),
        "indexed_formulas": len(index),
        "records": len(rows),
        "by_source": Counter(r["source"] for r in records),
        "level1": Counter(first.values()),
        "level2": Counter(r["level2"] for r in records),
        "eligible_by_source": Counter(
            r["source"] for r in records if r["level2"] == "eligible"
        ),
        "queue": Counter(r["route"] for r in queue),
        "selected": [r["id"] for r in queue],
    }
    return summary, records, queue, waiting


def benchmark(names, rows, policy):
    index = index_by_formula(rows)
    samples = []
    for _ in range(101):
        start = time.perf_counter_ns()
        filter_index(names, index, policy)
        samples.append((time.perf_counter_ns() - start) / 1e6)
    return {"warm_median_ms": median(samples), "repeats": len(samples)}


def write_csv(path, rows, fields):
    with path.open("w", newline="") as f:
        csvfile = csv.DictWriter(f, fieldnames=fields)
        csvfile.writeheader()
        csvfile.writerows(rows)


def write(path, summary, records, queue, waiting):
    path.mkdir(exist_ok=True, parents=True)
    fields = list(dict.fromkeys(key for row in records for key in row))
    write_csv(path / "decisions.csv", records, fields)
    write_csv(path / "queue.csv", queue, ["slot", "route", *fields])
    write_csv(
        path / "unbuilt.csv",
        ({"formula": name} for name in sorted(waiting)),
        ["formula"],
    )
    (path / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument(
        "--out", type=Path, help="Optionally write decisions and queue here"
    )
    parser.add_argument("--budget", type=int, default=8)
    parser.add_argument(
        "--completed",
        type=Path,
        action="append",
        default=[],
        help="Do not schedule IDs in this earlier queue or review CSV",
    )
    parser.add_argument("--hull-meV", type=float, default=Policy.hull_meV)
    parser.add_argument("--gap-eV", type=float, default=Policy.gap_eV)
    parser.add_argument("--minimum-cm1", type=float, default=Policy.minimum_cm1)
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    policy = Policy(args.hull_meV, args.gap_eV, args.minimum_cm1)
    start = time.perf_counter()
    names = formulas()
    rows = json.loads((args.root / "index.json").read_text())
    load_ms = (time.perf_counter() - start) * 1000
    models = json.loads((args.root / "model.json").read_text())
    completed = set()
    for path in args.completed:
        with path.open() as f:
            completed.update(row["id"] for row in csv.DictReader(f))
    data = screen(names, rows, models, policy, args.budget, completed)
    print(json.dumps(data[0], indent=2))
    if args.out:
        write(args.out, *data)
    if args.benchmark:
        timing = {
            "read_proposals_and_index_ms": load_ms,
            **benchmark(names, rows, policy),
        }
        print(json.dumps(timing, indent=2))
        if args.out:
            (args.out / "benchmark.json").write_text(
                json.dumps(timing, indent=2) + "\n"
            )


if __name__ == "__main__":
    main()
