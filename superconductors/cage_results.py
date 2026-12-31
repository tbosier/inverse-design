"""Archive zone-centre harmonic frequencies with translation sum rule enforced."""

import argparse
import json
import re
import shutil
import time
from pathlib import Path

import numpy as np
import spglib
from ase.io import write

from .cells import distances
from .collect import EV_A3_IN_GPA, RESULTS, snapshot
from .electronic import relaxed
from .measure import run_program
from .zero_results import gap


def frequencies(text):
    matches = re.findall(
        r"freq\s*\(\s*(\d+)\)\s*=\s*([-+.\dEe]+)\s*\[THz\]\s*=\s*([-+.\dEe]+)", text
    )
    if not matches:
        matches = re.findall(
            r"^\s*(\d+)\s+([-+.\dEe]+)\s+([-+.\dEe]+)\s+", text, re.MULTILINE
        )
        if [int(r[0]) for r in matches[-30:]] == list(range(1, 31)):
            return [float(y) for _, y, _ in matches[-30:]]
    if [int(r[0]) for r in matches[-30:]] != list(range(1, 31)):
        raise ValueError("Missing modes")
    return [float(z) for _, _, z in matches[-30:]]


def analyze(folder, pressure):
    a = relaxed(folder / "pw.out")
    log = (folder / "ph.out").read_text()
    if (
        "JOB DONE." not in log
        or "convergence not achieved" in log.lower()
        or "convergence has not been achieved" in log.lower()
    ):
        raise ValueError("Failed DFPT")
    if a.symbols.formula.count() != {"Lu": 1, "Be": 1, "H": 8}:
        raise ValueError("Wrong atoms")
    raw = frequencies(log)
    freq = frequencies((folder / "modes").read_text())
    order = np.argsort(np.abs(freq))
    if np.max(np.abs(np.array(freq)[order[:3]])) > 1.0:
        raise ValueError("Acoustic sum rule")
    opt = sorted(float(freq[i]) for i in order[3:])
    h = a.get_scaled_positions()[2, 0]
    p = -np.mean(a.get_stress()[:3]) * EV_A3_IN_GPA
    return {
        "target_GPa": pressure,
        "calculated_GPa": p,
        "cell_A3": a.get_volume(),
        "min_HH_A": distances(a)[1],
        "max_abs_force_component_eV_A": float(np.abs(a.get_forces()).max()),
        "spacegroup": spglib.get_spacegroup(
            (a.cell, a.get_scaled_positions(), a.numbers), symprec=0.001
        ),
        "H_coordinate": float(h),
        "sampled_gap_eV": gap(folder / "pw.out")["sampled_gap_eV"],
        "gamma_raw_cm1": raw,
        "gamma_corrected_cm1": freq,
        "softest_optical_cm1": opt[0],
        "negative_optical": sum(v < 0 for v in opt),
        "irreps_converged": log.count("Convergence has been achieved"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--wait", type=int, default=0)
    args = parser.parse_args()
    deadline = time.monotonic() + args.wait
    rows = []
    for pressure in (100, 50):
        folder = args.root / f"cage-Lu{pressure}-k4"
        log = folder / "ph.out"
        while not log.exists() or "JOB DONE." not in log.read_text():
            if time.monotonic() > deadline:
                raise TimeoutError(folder)
            time.sleep(3)
        (folder / "dynmat.in").write_text("""&input
     fildyn='gamma.dyn', asr='crystal', filout='modes'
/
""")
        run_program(folder, 1, "dynmat.x", "dynmat")
        row = analyze(folder, pressure)
        out = RESULTS / f"LuBeH8-{pressure}"
        snapshot(folder, out, ["pw", "ph", "dynmat"])
        for name in ("modes", "gamma.dyn"):
            shutil.copyfile(folder / name, out / name)
        write(out / "relaxed.cif", relaxed(folder / "pw.out"))
        print(pressure, row["calculated_GPa"], row["softest_optical_cm1"], flush=True)
        rows.append(row)
        (RESULTS / "cage.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
