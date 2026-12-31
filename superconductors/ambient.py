"""Release the two hydride models to zero applied pressure and test decomposition."""

import argparse
from pathlib import Path

from ase import Atoms
from ase.build import bulk
from ase.io import read, write

from .electronic import relaxed
from .measure import run_program

# Per primitive model cell. All trial reference configurations have nonnegative
# coefficients. Keeping a reference unoptimized can only raise its trial energy.
PRODUCTS = {
    "CaNa34": {"LiH": 4, "CaH2": 1, "NaH": 1, "H2": 13.5},
    "CaMg32": {"LiH": 4, "CaH2": 1, "MgH2": 1, "H2": 12},
}
EXTRA = ("Li", "Ca", "Na", "Mg", "NaCaH3", "LiCaH3", "LiMgH3", "MgH2_rutile")
REFERENCES = ("LiH", "NaH", "CaH2", "MgH2", "H2", *EXTRA)


def reference(tag):
    # Starting dimensions below are choices for trial cells. No claim of a
    # stable phase or equilibrium lattice constant is needed for a competitor.
    if tag in ("Li", "Na"):
        return bulk(tag, "bcc", a={"Li": 3.50, "Na": 4.28}[tag])
    if tag == "Ca":
        return bulk("Ca", "fcc", a=5.58)
    if tag == "Mg":
        return bulk("Mg", "hcp", a=3.21, c=5.21)
    if tag == "MgH2_rutile":
        u = 0.305
        return Atoms(
            "Mg2H4",
            scaled_positions=[
                (0, 0, 0),
                (0.5, 0.5, 0.5),
                (u, u, 0),
                (-u, -u, 0),
                (0.5 + u, 0.5 - u, 0.5),
                (0.5 - u, 0.5 + u, 0.5),
            ],
            cell=[4.50, 4.50, 3.01],
            pbc=True,
        )
    if tag in ("NaCaH3", "LiCaH3", "LiMgH3"):
        side = {"NaCaH3": 4.34, "LiCaH3": 4.18, "LiMgH3": 3.85}[tag]
        return Atoms(
            tag,
            scaled_positions=[
                (0, 0, 0),
                (0.5, 0.5, 0.5),
                (0.5, 0.5, 0),
                (0.5, 0, 0.5),
                (0, 0.5, 0.5),
            ],
            cell=[side] * 3,
            pbc=True,
        )

    if tag == "H2":
        return Atoms(
            "H2",
            positions=[(3.5, 3.5, 3.128), (3.5, 3.5, 3.872)],
            cell=(7, 7, 7),
            pbc=True,
        )
    if tag in ("LiH", "NaH"):
        return bulk(tag, "rocksalt", a={"LiH": 4.05, "NaH": 4.9}[tag])
    if tag in ("CaH2", "MgH2"):
        return bulk(tag, "fluorite", a={"CaH2": 5.5, "MgH2": 4.8}[tag])
    raise ValueError(tag)


def prepare(root, tag, refine=False, stage=1):
    suffix = str(stage) if stage > 1 else ""
    mixed = tag in PRODUCTS
    folder = root / (("check" if refine else "zero") + suffix + "-" + tag)
    folder.mkdir(exist_ok=True, parents=True)
    trial = tag == "CaNa34" and stage == 3
    if mixed:
        if trial:
            # At this point the original cell has reorganized and hydrogen
            # pairs have formed. Freeze the 19th completed second-stage step
            # and evaluate both numerical settings on identical coordinates.
            frames = read(
                root / "zero2-CaNa34" / "pw.out", index=":", format="espresso-out"
            )
            a = frames[min(18, len(frames) - 1)]
        elif refine:
            a = relaxed(root / ("zero" + suffix + "-" + tag) / "pw.out")
        elif stage > 1:
            prev = str(stage - 1) if stage > 2 else ""
            path = root / ("zero" + prev + "-" + tag) / "pw.out"
            if tag == "CaNa34" and stage == 2:
                # Use a fixed completed snapshot once short H--H pairs have
                # formed to start a new basis at the expanded volume.
                frames = read(path, index=":", format="espresso-out")
                a = frames[min(44, len(frames) - 1)]
            else:
                if "JOB DONE." not in path.read_text():
                    raise ValueError("Wait for previous stage")
                a = read(path, format="espresso-out")
        else:
            a = relaxed(root / tag / "pw.out")
            # Start closer to a decompressed volume. This is a structural trial,
            # not a simulation of any experimental decompression path.
            a.set_cell(a.cell * 1.35, scale_atoms=True)
    else:
        a = reference(tag)
    pseudo = {x: x + ".upf" for x in set(a.get_chemical_symbols())}
    cutoff = 96 if refine else 72
    k = (4 if refine else 2) if mixed else (10 if refine else 8)
    if tag == "MgH2_rutile":
        k = 6 if refine else 4
    if tag == "H2":
        k = None
    settings = {
        "control": {
            "calculation": "scf",
            "prefix": "ambient",
            "outdir": "./scratch",
            "pseudo_dir": "../nc",
            "tstress": True,
            "tprnfor": True,
            "disk_io": "low",
            "verbosity": "high",
        },
        "system": {
            "ecutwfc": cutoff,
            "ecutrho": 4 * cutoff,
            "occupations": "smearing",
            "smearing": "mv",
            "degauss": 0.012,
        },
        "electrons": {
            "conv_thr": 1e-7 if refine else 5e-7,
            "mixing_beta": 0.35,
            "electron_maxstep": 120,
        },
    }
    if mixed:
        settings["system"]["nbnd"] = 42
        if not refine and not trial:
            settings["control"].update(
                calculation="vc-relax",
                forc_conv_thr=0.001,
                etot_conv_thr=1e-4,
                nstep=(45 if stage == 1 else 19) if tag == "CaNa34" else 60,
            )
            settings["ions"] = {"ion_dynamics": "bfgs"}
            settings["cell"] = {
                "cell_dynamics": "bfgs",
                "press": 0.0,
                "press_conv_thr": 2.0,
                "cell_factor": 2.2,
            }
    if tag == "H2":
        settings["system"].update(occupations="fixed", nbnd=3)
        for key in ("smearing", "degauss"):
            del settings["system"][key]
    write(folder / "start.cif", a)
    write(
        folder / "pw.in",
        a,
        format="espresso-in",
        input_data=settings,
        pseudopotentials=pseudo,
        kpts=(k,) * 3 if k else None,
    )
    return folder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("cases", nargs="+", choices=(*PRODUCTS, *REFERENCES))
    parser.add_argument("--ranks", type=int, default=4)
    parser.add_argument("--pools", type=int, default=1)
    parser.add_argument("--refine", action="store_true")
    parser.add_argument("--stage", type=int, default=1)
    args = parser.parse_args()
    for case in args.cases:
        folder = prepare(args.root, case, refine=args.refine, stage=args.stage)
        print(folder, flush=True)
        run_program(folder, args.ranks, "pw.x", "pw", args.pools if case != "H2" else 1)
        if case in PRODUCTS and not args.refine and case != "CaNa34":
            relaxed(folder / "pw.out")


if __name__ == "__main__":
    main()
