"""Run a bounded zero-load PBE cross-check for the MgNiH3 queue entry."""

import argparse
import tarfile
from pathlib import Path

from ase import Atoms
from ase.io import write

from .electronic import relaxed
from .fetch import ARCHIVE, DOJO, fetch, install
from .measure import run_program

BOUNDARY = {"X": (0.5, 0, 0), "M": (0.5, 0.5, 0), "R": (0.5, 0.5, 0.5)}
TARGETED = {"M8": 3, "R8": 6}
BOUNDARY.update({k: BOUNDARY[k[0]] for k in TARGETED})


def boundary_input(case):
    q = " ".join(str(x) for x in BOUNDARY[case])
    limit = ""
    if case in TARGETED:
        i = TARGETED[case]
        limit = f"  start_irr = {i}, last_irr = {i}, ldiag = .true.,\n"
    return f"""Zone boundary response
&INPUTPH
  tr2_ph = 1.0d-12, prefix = 'pilot', outdir = './scratch',
  fildyn = 'boundary.dyn', ldisp = .false., epsil = .false.,
{limit}/
{q}
"""


def seed():
    # Conventional Pm-3m cell of mp-1017629 in the pinned MP export.
    return Atoms(
        "MgNiH3",
        scaled_positions=[
            (0, 0, 0),
            (0.5, 0.5, 0.5),
            (0.5, 0.5, 0),
            (0.5, 0, 0.5),
            (0, 0.5, 0.5),
        ],
        cell=[3.328564] * 3,
        pbc=True,
    )


def make(folder, cell, grid, *, optimize=False, spin=False, bands=22):
    folder.mkdir(exist_ok=True, parents=True)
    control = {
        "calculation": "vc-relax" if optimize else "scf",
        "outdir": "./scratch",
        "prefix": "pilot",
        "pseudo_dir": "../nc",
        "tstress": True,
        "tprnfor": True,
        "verbosity": "high",
        "disk_io": "low",
    }
    system = {
        "ecutwfc": 90,
        "ecutrho": 360,
        "occupations": "smearing",
        "smearing": "mv",
        "degauss": 0.015,
    }
    if bands is not None:
        system["nbnd"] = bands
    if spin:
        system["nspin"] = 2
        cell.set_initial_magnetic_moments([0.0, 0.3, 0.0, 0.0, 0.0])
    settings = {
        "control": control,
        "system": system,
        "electrons": {"conv_thr": 1e-9, "mixing_beta": 0.35, "electron_maxstep": 160},
    }
    if optimize:
        control.update(forc_conv_thr=0.0005, etot_conv_thr=1e-5, nstep=30)
        settings["ions"] = {"ion_dynamics": "bfgs"}
        settings["cell"] = {
            "cell_dynamics": "bfgs",
            "press": 0.0,
            "press_conv_thr": 1.0,
        }
    write(
        folder / "pw.in",
        cell,
        format="espresso-in",
        pseudopotentials={s: s + ".upf" for s in cell.symbols},
        input_data=settings,
        kpts=(grid,) * 3,
    )


def pseudos(root, cell):
    archive = root / "nc-pbe.tgz"
    install(archive, ARCHIVE, lambda: fetch(DOJO))
    (root / "nc").mkdir(exist_ok=True)
    with tarfile.open(archive, "r:gz") as tar:
        for s in set(cell.symbols):
            name = s + ".upf"
            data = tar.extractfile(name).read()
            dest = root / "nc" / name
            if dest.exists() and dest.read_bytes() != data:
                raise ValueError(f"Conflicting pseudopotential {dest}")
            if not dest.exists():
                dest.write_bytes(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--ranks", type=int, default=6)
    parser.add_argument("--pools", type=int, default=2)
    parser.add_argument(
        "--step", choices=["relax", "dense", "spin", "gamma", *BOUNDARY], required=True
    )
    args = parser.parse_args()
    args.pools = min(args.pools, args.ranks)
    root = args.root
    pseudos(root, seed())
    folder = root / ("pilot-" + args.step)
    if args.step in BOUNDARY:
        a = relaxed(root / "pilot-relax" / "pw.out")
        make(folder, a, 8 if args.step.endswith("8") else 6)
        run_program(folder, args.ranks, "pw.x", "pw", args.pools)
        (folder / "ph.in").write_text(boundary_input(args.step))
        run_program(folder, args.ranks, "ph.x", "ph", args.pools)
        return
    if args.step == "gamma":
        folder = root / "pilot-dense"
        (folder / "ph.in").write_text("""Zone centre response
&INPUTPH
  tr2_ph = 1.0d-12, prefix = 'pilot', outdir = './scratch',
  fildyn = 'gamma.dyn', ldisp = .false., epsil = .false.,
/
0.0 0.0 0.0
""")
        run_program(folder, args.ranks, "ph.x", "ph", args.pools)
        (folder / "dynmat.in").write_text(
            "&input\n fildyn='gamma.dyn', asr='crystal', filout='modes'\n/\n"
        )
        run_program(folder, 1, "dynmat.x", "dynmat")
        return
    optimize = args.step == "relax"
    a = seed() if optimize else relaxed(root / "pilot-relax" / "pw.out")
    make(folder, a, 6 if optimize else 10, optimize=optimize, spin=args.step == "spin")
    run_program(folder, args.ranks, "pw.x", "pw", args.pools)
    if optimize:
        relaxed(folder / "pw.out")


if __name__ == "__main__":
    main()
