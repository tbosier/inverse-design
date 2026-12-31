"""Screen ordered ScYbH18 and SrAuH3 crystals and their competitors at 0 GPa."""

import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ase import Atoms
from ase.build import bulk
from ase.io import write
from ase.spacegroup import crystal

from .ambient import reference
from .electronic import relaxed
from .measure import run_program

PP = {
    "Au": (
        "Au.pbe-n-rrkjus_psl.1.0.0.UPF",
        "5c3328067d73e0429a82cbd3080c8922393cd023380930a368751f604b9ca060",
    ),
    "Sr": (
        "Sr.pbe-spn-rrkjus_psl.1.0.0.UPF",
        "ca4166cc397760afba07fb2748015ec48dfa14be0b742b8f7a988d3d670ab99d",
    ),
    "Sc": (
        "Sc.pbe-spn-rrkjus_psl.1.0.0.UPF",
        "9f8e86a31773ccad64c3594113493c50f9181635ae21c99c44f07b3a9333d0e3",
    ),
    "Yb": (
        "Yb.pbe-spn-rrkjus_psl.1.0.0.UPF",
        "4c8204f506c57e7c1dd2aedbbbc6c93b87483dceae016d4f2e713727c23ee47a",
    ),
    "H": (
        "H.pbe-rrkjus_psl.1.0.0.UPF",
        "e03cd098d78e3eeb37cc9f790690f5827234cbc019fb621913391689a9ddacf7",
    ),
}
TARGETS = ("hex", "cubic")
PRODUCTS = ("ScH2", "YbH2", "YbH2-Pnma", "H2", "ScH3", "Sc", "Yb")
SECONDARY = ("SrAuH3", "SrH2", "SrH2-Pnma", "Au", "SrAu", "SrAu2")
FIXED = ("H2", "SrAuH3-input")
CASES = TARGETS + PRODUCTS + SECONDARY + ("SrAuH3-input",)
CUTOFF = (54, 64, 76)


def trial(name):
    if name in ("SrH2-Pnma", "YbH2-Pnma"):
        # Cotunnite cells contain four formula units. See the follow-up notes
        # for the SrD2 and YbD2 starting sites, here occupied by H.
        if name == "SrH2-Pnma":
            metal, lengths = "Sr", [6.371, 3.872, 7.302]
            sites = [(0.2438, 0.1108), (0.3570, 0.4281), (0.9693, 0.6825)]
        else:
            metal, lengths = "Yb", [5.844, 3.546, 6.707]
            sites = [(0.243, 0.111), (0.358, 0.433), (-0.021, 0.675)]
        return crystal(
            [metal, "H", "H"],
            [(x, 0.25, z) for x, z in sites],
            spacegroup=62,
            cellpar=lengths + [90] * 3,
        )
    if name in ("SrAuH3", "SrAuH3-input"):
        # Cubic perovskite in the setting of HTSC-2025 entry MXH3-SrH3Au.
        return Atoms(
            "SrH3Au",
            scaled_positions=[
                (0.5, 0.5, 0.5),
                (0, 0, 0.5),
                (0.5, 0, 0),
                (0, 0.5, 0),
                (0, 0, 0),
            ],
            cell=[3.713] * 3,
            pbc=True,
        )
    if name == "SrH2":
        return bulk("SrH2", "fluorite", a=5.84)
    if name == "Au":
        return bulk("Au", "fcc", a=4.08)
    if name == "SrAu2":
        # KHg2-type starting sites in a SrAu2-sized orthorhombic cell.
        return crystal(
            ["Sr", "Au"],
            [(0, 0.25, 0.953), (0, 0.56, 0.663)],
            spacegroup=74,
            cellpar=[4.732, 7.484, 8.165, 90, 90, 90],
            primitive_cell=True,
        )
    if name == "SrAu":
        return Atoms(
            "SrAu",
            scaled_positions=[(0.5, 0.5, 0.5), (0, 0, 0)],
            cell=[3.75] * 3,
            pbc=True,
        )
    if name == "hex":
        # Atomic sites after Salke et al., arXiv 1805.02060, p. 7.
        # Expand the trial cell and order Sc and Yb onto distinct layers.
        a = crystal(
            ["Sc", "H", "H", "H"],
            [
                (2 / 3, 1 / 3, 0.25),
                (0, 0, 0.25),
                (1 / 3, 2 / 3, 0.1499),
                (0.1565, 0.8435, 0.4404),
            ],
            spacegroup=194,
            cellpar=[4.16, 4.16, 6.26, 90, 90, 120],
        )
        a[1].symbol = "Yb"
        return a
    if name == "cubic":
        return crystal(
            ["Sc", "Yb", "H", "H", "H"],
            [(0, 0, 0), (0.5, 0.5, 0.5), (0.5, 0, 0), (0.5, 0.5, 0), (0.27, 0.27, 0)],
            spacegroup=221,
            cellpar=[4.6] * 3 + [90] * 3,
        )
    if name == "H2":
        return reference("H2")
    if name == "Sc":
        return bulk(name, "hcp", a=3.31, c=5.27)
    if name == "Yb":
        return bulk(name, "fcc", a=5.48)
    if name in ("YbH2", "ScH2"):
        return bulk(name, "fluorite", a=5.23 if name == "YbH2" else 4.78)
    if name == "ScH3":
        return crystal(
            ["Sc", "H", "H"],
            [(0, 0, 0), (0.25, 0.25, 0.25), (0.5, 0.5, 0.5)],
            spacegroup=225,
            cellpar=[4.9] * 3 + [90] * 3,
            primitive_cell=True,
        )
    raise ValueError(name)


def label(name, stage):
    return f"sy-{name}-{stage}"


def setup(root, name, stage):
    folder = root / label(name, stage)
    folder.mkdir(exist_ok=True)
    a = (
        trial(name)
        if stage == 0 or name in FIXED
        else relaxed(root / label(name, 0) / "pw.out")
    )
    cutoff = CUTOFF[stage]
    if name.endswith("-Pnma"):
        mesh = ((3, 5, 3), (4, 7, 4), (6, 10, 6))[stage]
    elif name == "hex":
        mesh = ((3, 3, 2), (4, 4, 3), (6, 6, 4))[stage]
    else:
        n = ((3, 4, 6) if name in TARGETS + ("SrAu2",) else (6, 8, 12))[stage]
        mesh = (n,) * 3
    control = {
        "calculation": "scf",
        "prefix": "sy",
        "pseudo_dir": "../pp",
        "outdir": "./scratch",
        "disk_io": "low",
        "tprnfor": True,
        "tstress": True,
        "verbosity": "high" if stage else "low",
    }
    system = {
        "ecutwfc": cutoff,
        "ecutrho": cutoff * 8,
        "occupations": "smearing",
        "smearing": "mv",
        "degauss": 0.012,
    }
    if name in TARGETS:
        system["nbnd"] = 27
    if name == "H2":
        mesh = None
        system = {
            "ecutwfc": cutoff,
            "ecutrho": cutoff * 8,
            "occupations": "fixed",
            "nbnd": 3,
        }
    settings = {
        "control": control,
        "system": system,
        "electrons": {
            "conv_thr": 1e-7 if stage else 6e-7,
            "mixing_beta": 0.35,
            "electron_maxstep": 140,
        },
    }
    if stage == 0 and name not in FIXED:
        control.update(
            calculation="vc-relax", forc_conv_thr=0.001, etot_conv_thr=1e-4, nstep=45
        )
        settings["ions"] = {"ion_dynamics": "bfgs"}
        settings["cell"] = {
            "cell_dynamics": "bfgs",
            "press": 0.0,
            "press_conv_thr": 2.0,
            "cell_factor": 1.6,
        }
    write(
        folder / "pw.in",
        a,
        format="espresso-in",
        pseudopotentials={e: PP[e][0] for e in set(a.symbols)},
        input_data=settings,
        kpts=mesh,
    )
    return folder


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument(
        "--fetch",
        action="store_true",
        help="Download and verify the PBE pseudopotentials before running",
    )
    cli.add_argument(
        "--cases",
        nargs="+",
        choices=CASES,
        default=CASES,
    )
    cli.add_argument("--ranks", type=int, default=4)
    cli.add_argument("--workers", type=int, default=3)
    cli.add_argument(
        "--stages", type=int, nargs="+", choices=(0, 1, 2), default=(0, 1, 2)
    )
    args = cli.parse_args()
    for fname, digest in PP.values():
        if args.fetch:
            from .fetch import PSL, fetch, install

            install(args.root / "pp" / fname, digest, lambda f=fname: fetch(PSL + f))
        if (
            hashlib.sha256((args.root / "pp" / fname).read_bytes()).hexdigest()
            != digest
        ):
            raise ValueError(fname)

    def solve(name):
        for stage in args.stages:
            if name in FIXED and not stage:
                continue
            folder = args.root / label(name, stage)
            out = folder / "pw.out"
            if not out.exists() or "JOB DONE." not in out.read_text():
                setup(args.root, name, stage)
                print("starting", folder.name, flush=True)
                pools = 2 if args.ranks % 2 == 0 and name != "H2" else 1
                if name.endswith("-Pnma") and stage and args.ranks in (6, 12):
                    pools = args.ranks
                run_program(folder, args.ranks, "pw.x", "pw", pools)
            print("done", folder.name, flush=True)

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(solve, args.cases))


if __name__ == "__main__":
    main()
