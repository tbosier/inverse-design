"""Test the low-pressure Pareto lead at the zone centre via DFPT."""

import argparse
from pathlib import Path

from ase.io import write
from ase.spacegroup import crystal

from .electronic import relaxed
from .measure import run_program


def build(metal, pressure):
    # Independent initial coordinates for an Fm-3m XBeH8 cage, Wyckoff 4a,
    # 4b and 32f. Initial lattice sizes are guesses and get relaxed.
    side = (5.0 if metal == "Lu" else 5.16) * (1 + 0.0014 * (100 - pressure))
    return crystal(
        [metal, "Be", "H"],
        [(0.0,) * 3, (0.5,) * 3, (0.35,) * 3],
        spacegroup=225,
        cellpar=[side] * 3 + [90] * 3,
        primitive_cell=True,
    )


def prepare(root, metal, pressure, grid, relax):
    folder = root / f"cage-{metal}{pressure}-k{grid}"
    folder.mkdir(parents=True, exist_ok=True)
    settings = {
        "control": {
            "calculation": "vc-relax" if relax else "scf",
            "outdir": "./scratch",
            "prefix": "cage",
            "pseudo_dir": "../nc",
            "tstress": True,
            "tprnfor": True,
            "verbosity": "high",
            "disk_io": "low",
        },
        "system": {
            "ecutwfc": 90,
            "ecutrho": 360,
            "occupations": "smearing",
            "smearing": "mv",
            "degauss": 0.02,
            "nbnd": 27 if metal == "Lu" else 21,
        },
        "electrons": {
            "conv_thr": 1.0e-8,
            "mixing_beta": 0.38,
            "electron_maxstep": 120,
            "diago_david_ndim": 4,
        },
    }
    if relax:
        a = build(metal, pressure)
        settings["control"].update(forc_conv_thr=0.0005, etot_conv_thr=1e-5, nstep=30)
        settings["ions"] = {"ion_dynamics": "bfgs"}
        settings["cell"] = {
            "cell_dynamics": "bfgs",
            "press": 10.0 * pressure,
            "press_conv_thr": 5.0,
        }
    else:
        a = relaxed(root / f"cage-{metal}{pressure}-k4" / "pw.out")
    write(
        folder / "pw.in",
        a,
        format="espresso-in",
        pseudopotentials={s: s + ".upf" for s in a.symbols},
        input_data=settings,
        kpts=(grid,) * 3,
    )
    (folder / "ph.in").write_text("""Zone centre harmonic lattice response
&INPUTPH
  tr2_ph = 1.0d-12, prefix = 'cage', outdir = './scratch',
  fildyn = 'gamma.dyn', ldisp = .false., epsil = .false.,
/
0.0 0.0 0.0
""")
    return folder


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("pressures", nargs="+", type=int)
    p.add_argument("--metal", choices=["Lu", "La"], default="Lu")
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--ranks", type=int, default=4)
    p.add_argument("--only", choices=["pw", "ph", "both"], default="both")
    args = p.parse_args()
    for pressure in args.pressures:
        folder = prepare(args.root, args.metal, pressure, args.k, args.k == 4)
        print(folder, flush=True)
        if args.only != "ph":
            run_program(folder, args.ranks, "pw.x", "pw")
            if args.k == 4:
                relaxed(folder / "pw.out")
        if args.only != "pw":
            run_program(folder, args.ranks, "ph.x", "ph")


if __name__ == "__main__":
    main()
