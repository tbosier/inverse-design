"""Test the first exploration slot against one balanced decomposition at zero load."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ase.build import bulk
from ase.io import read

from .ambient import reference
from .collect import snapshot
from .electronic import relaxed
from .gate_dft import build, selected
from .gates import OUT
from .hull import phase_lp
from .measure import run_program
from .metal_pilot import make, pseudos
from .metal_results import check_cell, spin_details, verify_pw, wall
from .scandium_results import check_report, details
from .zero_results import gap

TRIAL = "trial-LiTiH3"
CASES = ["relax", "LiH", "TiH2", "LiTiH3", "spin"]


def starting(case):
    if case == "relax":
        row = selected(OUT)[TRIAL]
        if row["route"] != "explore":
            raise ValueError(TRIAL)
        return build(row, {})
    if case == "LiH":
        return reference("LiH")
    if case == "TiH2":
        return bulk(case, "fluorite", a=4.45)
    raise ValueError(case)


def launch(root, ranks, cases=CASES):
    for case in cases:
        folder = root / ("compare-" + case)
        if (folder / "pw.out").exists():
            raise FileExistsError(folder)
        a = (
            relaxed(root / "compare-relax/pw.out")
            if case in ("LiTiH3", "spin")
            else starting(case)
        )
        pseudos(root, a)
        opt = case == "relax"
        make(folder, a, 6 if opt else 8, optimize=opt, bands=None, spin=case == "spin")
        run_program(folder, ranks, "pw.x", "pw", min(ranks, 2))
        if opt:
            relaxed(folder / "pw.out")
        print(case, "finished", flush=True)


def analyze(root=None):
    values = {}
    refs = {}
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "pw.out"
        for case in CASES:
            folder = OUT / TRIAL / case
            if root:
                snapshot(root / ("compare-" + case), folder, ["pw"])
            log = verify_pw(
                folder,
                6 if case == "relax" else 8,
                optimize=case == "relax",
                spin=case == "spin",
            )
            path.write_text(log)
            if case == "relax":
                check_cell(read(path, format="espresso-out", index=0), starting(case))
                a = ref = relaxed(path)
            else:
                a = read(path, format="espresso-out")
                check_cell(a, ref if case in ("LiTiH3", "spin") else starting(case))
                if case in ("LiH", "TiH2"):
                    refs[case] = (a.symbols.formula.count(), a.get_potential_energy())
            values[case] = dict(**details(a), pw_wall_s=wall(log, "PWSCF"))
            if case == "spin":
                values[case].update(spin_details(log, a, values["LiTiH3"]))
            else:
                values[case]["bands"] = gap(path)
    lower = min(values[k]["energy_eV_cell"] for k in ("LiTiH3", "spin"))
    test = phase_lp(a.symbols.formula.count(), lower, refs)
    if test["weights"] != {"LiH": 1, "TiH2": 1}:
        raise ValueError("Unbalanced LiTiH3 comparison")
    return {
        "material_id": TRIAL,
        "formula": "LiTiH3",
        "target_GPa": 0,
        "cells": values,
        "comparison": test,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    actions = cli.add_mutually_exclusive_group()
    actions.add_argument("--run", type=Path)
    actions.add_argument("--archive", type=Path)
    cli.add_argument("--ranks", type=int, default=4)
    args = cli.parse_args()
    if args.run:
        launch(args.run, args.ranks)
    else:
        data = analyze(args.archive)
        path = OUT / TRIAL / "results.json"
        if args.archive:
            path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        else:
            check_report(data, json.loads(path.read_text()))
        print(data["comparison"])
