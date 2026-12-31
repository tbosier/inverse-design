"""Simulate quantum threshold search over tabulated and generated hydrides."""

import argparse
import csv
import gzip
import io
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .materials import STUDY, batch, literature
from .optimizer import audit, optimize
from .report import render_search

CAPS = (0.0001, 1.0, 10.0, 50.0, 100.0, 300.0)


def save_table(path, rows, *, template=None):
    stream = io.StringIO()
    writer = csv.DictWriter(
        stream, fieldnames=list(template or rows[0]), lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(rows)
    if path.suffix == ".gz":
        path.write_bytes(gzip.compress(stream.getvalue().encode(), mtime=0))
    else:
        path.write_text(stream.getvalue())


def evidence(known):
    """Treat absent or incomplete physical evidence as ineligible."""
    with (STUDY / "results" / "evidence_audit.csv").open() as stream:
        reviewed = {
            (r["formula"], float(r["GPa"])): r
            for r in csv.DictReader(stream)
            if r["physics_filters_met"] == "True" and r["sensitivity_low_K"]
        }
    return [
        {
            **r,
            "supported": bool(entry),
            "low_K": float(entry["sensitivity_low_K"]) if entry else 0.0,
        }
        for r in known
        for entry in [reviewed.get((r["formula"], r["GPa"]))]
    ]


def run(out, device, *, target=300.0, trials=32):
    if not np.isfinite(target) or target < 0:
        raise ValueError("Temperature must be a finite nonnegative number")
    out.mkdir(parents=True, exist_ok=True)
    known = literature()
    generated, stress, validation = batch(known, device)
    print("Batched", len(generated), "proposals.", stress, flush=True)
    save_table(out / "generated.csv.gz", generated)
    save_table(out / "heldout.csv", validation)
    save_table(out / "tabulated.csv", known)
    strongest = sorted(
        (r for r in generated if r["supported"] and r["predicted_K"] >= target),
        key=lambda r: (r["GPa"], -r["predicted_K"], r["formula"]),
    )
    save_table(out / "raw_hits.csv", strongest, template=generated[0])
    summary = {
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "CPU",
        "threshold_K": target,
        "tabulated_pairs": len(known),
        "tabulated_formulas": len({r["formula"] for r in known}),
        "generated_pairs": len(generated),
        "generated_formulas": len({r["formula"] for r in generated}),
        "in_support": sum(r["supported"] for r in generated),
        "raw_hits_remaining_without_nearest_family": sum(
            r["without_nearest_family_K"] >= target for r in strongest
        ),
        "validation": stress,
        "searches": [],
    }
    frontier = []
    pools = [
        ("literature", known, "K"),
        ("evidence", evidence(known), "low_K"),
        ("hypotheses", generated, "predicted_K"),
        ("stress", generated, "score_K"),
    ]
    for name, items, key in pools:
        p = np.array([r["GPa"] for r in items])
        tc = np.array([r[key] for r in items])
        ok = np.array([r.get("supported", True) for r in items])
        for cap in [None, *CAPS] if name in ("literature", "hypotheses") else [None]:
            seed = 1701 + len(summary["searches"])
            start = perf_counter()
            simulation = optimize(
                p,
                tc,
                ok,
                target=target,
                cap=cap,
                device=device,
                trials=trials,
                seed=seed,
            )
            simulation["simulation_seconds"] = perf_counter() - start
            check = audit(simulation, p, tc, ok, target=target, cap=cap)
            # Check a vectorized exhaustive lookup, including both tie-break keys.
            start = perf_counter()
            eligible = ok & (tc >= target if cap is None else p <= cap)
            if eligible.any():
                if cap is None:
                    exhaustive = np.argmax(
                        np.where(eligible & (p == p[eligible].min()), tc, -np.inf)
                    )
                else:
                    exhaustive = np.argmin(
                        np.where(eligible & (tc == tc[eligible].max()), p, np.inf)
                    )
            else:
                exhaustive = None
            elapsed = perf_counter() - start
            if (exhaustive is None) != (not check["optimal_indices"]) or (
                exhaustive is not None and exhaustive not in check["optimal_indices"]
            ):
                raise ArithmeticError("Exact searches disagree")
            optima = [items[i] for i in check["optimal_indices"]]
            summary["searches"].append(
                {
                    "pool": name,
                    "temperature_column": key,
                    "cap_GPa": cap,
                    "exact_optima": optima,
                    "numpy_seconds": elapsed,
                    **simulation,
                    **check,
                }
            )
            print(
                name,
                cap,
                [(r["formula"], r["GPa"], round(r[key], 2)) for r in optima[:3]],
                check["optimum_hits"],
                flush=True,
            )
            for r in optima:
                frontier.append(
                    {
                        "pool": name,
                        "cap_GPa": cap,
                        "minimum_K": target if cap is None else None,
                        "formula": r["formula"],
                        "GPa": r["GPa"],
                        "temperature_column": key,
                        "value_K": r[key],
                        "stress_score_K": r.get("score_K"),
                        "without_nearest_family_K": r.get("without_nearest_family_K"),
                        "trials": trials,
                        "quantum_optimum_hits": check["optimum_hits"],
                    }
                )
    save_table(out / "winners.csv", frontier)
    (out / "search.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    render_search(out)
    return summary


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    cli.add_argument("--target", type=float, default=300.0)
    cli.add_argument("--trials", type=int, default=32)
    cli.add_argument("--out", type=Path, default=Path("runs/materials"))
    args = cli.parse_args()
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        cli.error("CUDA is unavailable")
    torch.set_num_threads(1)
    run(args.out, device, target=args.target, trials=args.trials)


if __name__ == "__main__":
    main()
