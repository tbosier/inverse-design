"""Build ordered primitive cells from published lithium-calcium hydride sites."""

from pathlib import Path

import numpy as np
from ase.io import write
from ase.spacegroup import crystal


# Redington & Zurek, https://doi.org/10.1021/acs.chemmater.4c01472.s001
# Pages S55 and S57. The cubic parent is at 350 GPa, the trigonal at 300 GPa.
def parent(h):
    if h == 17:
        atoms = crystal(
            ["Ca", "H", "H", "H", "H", "H", "H", "Li", "Li"],
            basis=[
                (0, 0, 0.87815),
                (0, 0, 0.62356),
                (0.45720, 0.54280, 0.26063),
                (0, 0, 0.71842),
                (0.37600, 0.38370, 0.12616),
                (0.87490, 0.12510, 0.26085),
                (0.80285, 0.19715, 0.32805),
                (0.5, 0, 0),
                (0, 0, 0.5),
            ],
            spacegroup=166,
            cellpar=[4.756, 4.756, 11.934, 90, 90, 120],
            primitive_cell=True,
        )
    elif h == 16:
        atoms = crystal(
            ["Ca", "H", "H", "Li"],
            basis=[
                (0.375,) * 3,
                (0.79352,) * 3,
                (0.56487, 0.56487, 0.36396),
                (0, 0, 0),
            ],
            spacegroup=227,
            setting=2,
            cellpar=[6.575] * 3 + [90] * 3,
            primitive_cell=True,
        )
    else:
        raise ValueError(h)
    if atoms.symbols.formula.count() != {"Li": 4, "Ca": 2, "H": 2 * h}:
        raise ValueError(atoms.symbols)
    return atoms


def prototype(h, m1="Ca", m2="Ca"):
    a = parent(h)
    ix = [i for i, v in enumerate(a.symbols) if v == "Ca"]
    a.symbols[ix] = [m1, m2]
    a.wrap()
    a.info.clear()
    return a


def distances(a):
    x = a.positions
    d = a.get_all_distances(mic=True) + np.eye(len(x)) * 100
    hs = np.array(a.get_chemical_symbols()) == "H"
    return float(d.min()), float(d[hs][:, hs].min())


def write_input(a, folder, pp, grid=3, cutoff=108, pressure=None):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    pseudo = {
        s: next(Path(pp).glob(s + ".*.UPF")).name for s in set(a.get_chemical_symbols())
    }
    settings = {
        "control": {
            "calculation": "vc-relax" if pressure else "scf",
            "prefix": "hydride",
            "outdir": "./scratch",
            "pseudo_dir": "../pp",
            "tstress": True,
            "tprnfor": True,
            "disk_io": "low",
            "verbosity": "high",
        },
        "system": {
            "ecutwfc": cutoff,
            "ecutrho": max(cutoff * 5, 440),
            "occupations": "smearing",
            "smearing": "mv",
            "degauss": 0.02,
            "nbnd": 48,
        },
        "electrons": {"conv_thr": 1e-7, "mixing_beta": 0.42, "electron_maxstep": 100},
    }
    if pressure:
        settings["ions"] = {"ion_dynamics": "bfgs"}
        settings["cell"] = {
            "cell_dynamics": "bfgs",
            "press": 10 * pressure,
            "press_conv_thr": 10.0,
        }
        settings["control"].update(forc_conv_thr=0.001, etot_conv_thr=1e-4, nstep=25)
    write(folder / "start.cif", a)
    write(
        folder / "pw.in",
        a,
        format="espresso-in",
        input_data=settings,
        pseudopotentials=pseudo,
        kpts=(grid,) * 3,
    )


def generate(base, pp):
    import csv

    with Path(__file__).with_name("pair_search.csv").open() as f:
        for r in csv.DictReader(f):
            if r["engine_pick"] != "True":
                continue
            h = int(r["H"]) // 2
            a, b = r["A"], r["B"]
            for i, j in [(a, b), (a, a), (b, b)]:
                s = prototype(h, i, j)
                tag = f"{i}{j}{2 * h}"
                write_input(s, Path(base) / tag, pp, pressure=float(r["GPa"]))
                print(tag, distances(s))


if __name__ == "__main__":
    import sys

    root = Path(sys.argv[1])
    generate(root, root / "pp")
