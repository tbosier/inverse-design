"""Combine electronic, stability and pairing evidence for each budgeted phase."""

import argparse
import json
import math
from pathlib import Path

from .frontier import Evidence
from .gate_dft import selected
from .gates import OUT, Policy, write_csv

DEFAULT_POLICY = Policy()


def review(
    record,
    fixed=None,
    followup=None,
    evidence: Evidence | None = None,
    policy=DEFAULT_POLICY,
):
    """Never fill missing stability or pairing results from a formula or proxy."""
    tag = record["id"]
    name = record["formula"]
    if float(record["target_GPa"]) != 0:
        raise ValueError("Only zero-pressure targets can enter this review")
    if fixed and fixed["formula"] != name:
        raise ValueError("Wrong fixed-cell formula")
    if followup and (
        followup["material_id"],
        followup["formula"],
        followup["target_GPa"],
    ) != (tag, name, 0):
        raise ValueError("Mismatched follow-up")
    if evidence and (evidence.phase, evidence.formula, evidence.GPa) != (tag, name, 0):
        raise ValueError("Evidence must match phase ID, composition and pressure")
    initial = (fixed or {}).get("stress_pressure_GPa")
    predicted = record.get("pressure_GPa")
    error = (
        abs(float(predicted) - initial)
        if initial is not None and predicted not in ("", None)
        else None
    )
    cells = (followup or {}).get("cells", {})
    dense = cells.get("dense", cells.get(name))
    sample = dense or fixed or {}
    gap = sample.get("bands", {}).get("sampled_gap_eV")
    pressure = sample.get("stress_pressure_GPa")
    force = sample.get("max_atomic_force_eV_A")
    spin = cells.get("spin", {})
    excess = (followup or {}).get("comparison", {}).get("restricted_hull_gap_meV_atom")
    modes = [
        r["minimum_nontranslation_cm1"]
        for r in (followup or {}).get("probes", {}).values()
    ]
    moment = spin.get("absolute_magnetization_muB")
    delta = spin.get("spin_minus_dense_meV_atom")
    for value in (gap, pressure, force, moment, delta, excess, error, *modes):
        if value is not None and not math.isfinite(value):
            raise ValueError("Expected finite measurements")
    if any(v is not None and v < 0 for v in (gap, force, moment, excess)):
        raise ValueError("Unexpected negative magnitude")
    step = "check_spin"
    if gap is None:
        step = "need_bands"
    elif gap > 0:
        step = "recheck_gap"
    elif (
        not dense
        or "relax" not in cells
        or pressure is None
        or force is None
        or abs(pressure) > 0.5
        or force > 0.05
    ):
        step = "relax_or_refine"
    elif moment is not None and delta is not None:
        step = "check_magnetism" if moment > 0.05 or abs(delta) > 0.5 else "pass"
    stability = "pending"
    pairing = "blocked"
    if excess is not None and excess > policy.hull_meV:
        stability = "lower_energy_mixture"
    elif modes and min(modes) < 0:
        stability = "recheck_imaginary_modes"
    elif step == "pass":
        stability = "need_complete_stability"
        if (
            evidence
            and followup.get("full_dispersion") is True
            and all(
                x is True
                for x in (
                    evidence.metal,
                    evidence.hull_consistent,
                    evidence.phonons_clear,
                    evidence.nuclear_effects_checked,
                )
            )
        ):
            stability = "pass"
            if not math.isfinite(evidence.screen_K):
                raise ValueError("Invalid temperature")
            pairing = (
                "qualifies"
                if evidence.assess()["qualifies"]
                else "incomplete_or_below_target"
            )
    return {
        "id": tag,
        "formula": name,
        "source": record.get("source"),
        "target_GPa": 0,
        "initial_model_GPa": predicted,
        "initial_fixed_DFT_GPa": initial,
        "initial_pressure_error_abs_GPa": error,
        "geometry": "refined" if dense else ("fixed" if fixed else "missing"),
        "sampled_gap_eV": gap,
        "pressure_GPa": pressure,
        "force_eV_A": force,
        "absolute_magnetization_muB": moment,
        "spin_minus_dense_meV_atom": delta,
        "restricted_excess_meV_atom": excess,
        "min_probed_cm1": min(modes, default=None),
        "level3": step,
        "level4": stability,
        "level5": pairing,
        "screen_K": evidence.screen_K if evidence and stability == "pass" else None,
    }


def audit(path):
    records = selected(path)
    limits = Policy(**json.loads((path / "summary.json").read_text())["policy"])
    fixed_file = path / "fixed.json"
    fixed = json.loads(fixed_file.read_text()) if fixed_file.exists() else {}
    evidence_file = path / "pairing.json"
    pairing = json.loads(evidence_file.read_text()) if evidence_file.exists() else {}
    if (fixed.keys() | pairing.keys()) - records.keys():
        raise ValueError("Unexpected phase outside this queue")
    results = []
    for tag, r in records.items():
        folder = path / tag / "results.json"
        follow = json.loads(folder.read_text()) if folder.exists() else None
        pair = Evidence(**pairing[tag]) if tag in pairing else None
        results.append(review(r, fixed.get(tag), follow, pair, limits))
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--path", type=Path, default=OUT)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    rows = audit(args.path)
    if args.out:
        write_csv(args.out, rows, list(rows[0]) if rows else ["id"])
    for row in rows:
        print(row["formula"], row["level3"], row["level4"], row["level5"])
