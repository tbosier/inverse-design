"""Re-evaluate the Fermi surface on shifted grids, keeping the SCF density."""

import argparse
import shutil
import time
from pathlib import Path

from ase.io import write

from .electronic import BINARY, relaxed
from .measure import process


def prepare(root, tag, k):
    source = root / ("electronic-" + tag)
    target = root / (f"dense{k}-" + tag)
    saved = Path("scratch/metal.save")
    (target / saved).mkdir(parents=True, exist_ok=True)
    for f in (source / saved).iterdir():
        if (
            f.name
            in ("charge-density.hdf5", "charge-density.dat", "data-file-schema.xml")
            or f.suffix.lower() == ".upf"
        ):
            shutil.copy2(f, target / saved / f.name)
    for name in ["elf.cube", "pdos.in"]:
        shutil.copy2(source / name, target / name)
    if tag in BINARY:
        atoms = relaxed(source / "pw.out")
        bands = BINARY[tag][2]
    else:
        atoms = relaxed(root / tag / "pw.out")
        bands = 48
    pp = {s: s + ".upf" for s in set(atoms.get_chemical_symbols())}
    settings = {
        "control": {
            "calculation": "nscf",
            "prefix": "metal",
            "outdir": "./scratch",
            "pseudo_dir": "../nc",
            "disk_io": "low",
            "verbosity": "high",
        },
        "system": {
            "ecutwfc": 108,
            "ecutrho": 432,
            "occupations": "smearing",
            "smearing": "mv",
            "degauss": 0.02,
            "nbnd": bands,
        },
        "electrons": {"conv_thr": 1e-7, "diago_full_acc": True},
    }
    # Give the binary controls a larger Davidson workspace to converge empty states.
    if tag in BINARY:
        settings["electrons"].update(diago_david_ndim=8, diago_thr_init=1e-8)
    write(
        target / "pw.in",
        atoms,
        format="espresso-in",
        input_data=settings,
        pseudopotentials=pp,
        kpts=(k,) * 3,
        koffset=(1,) * 3,
    )
    return target


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("cases", nargs="+")
    parser.add_argument("--ranks", type=int, default=4)
    parser.add_argument("--pools", type=int, default=1)
    parser.add_argument("--wait", type=int, default=0)
    parser.add_argument("--k", type=int)
    args = parser.parse_args()
    deadline = time.monotonic() + args.wait
    todo = list(args.cases)
    while todo:
        for tag in todo.copy():
            f = args.root / ("electronic-" + tag) / "pdos.out"
            if not f.exists() or "JOB DONE." not in f.read_text():
                continue
            k = args.k or (16 if tag in BINARY else 10)
            target = prepare(args.root, tag, k)
            print("starting", target, flush=True)
            process(target, args.ranks, with_elf=False, pools=args.pools)
            todo.remove(tag)
            print(tag, "done", flush=True)
        if todo:
            if time.monotonic() > deadline:
                raise TimeoutError(f"Waiting on {todo}")
            time.sleep(5)


if __name__ == "__main__":
    main()
