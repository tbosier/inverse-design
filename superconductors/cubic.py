"""Check symmetry-constrained cubic alternatives for the H34 models."""

import argparse
from pathlib import Path

import spglib
from ase import Atoms

from .cells import write_input
from .electronic import relaxed
from .measure import run_program

CUBIC = {"NaNa34": 227, "CaNa34": 216}


def idealize(a, number):
    lattice, positions, numbers = spglib.standardize_cell(
        (a.cell, a.get_scaled_positions(), a.numbers), to_primitive=True, symprec=0.13
    )
    out = Atoms(numbers=numbers, scaled_positions=positions, cell=lattice, pbc=True)
    sg = spglib.get_symmetry_dataset(
        (out.cell, out.get_scaled_positions(), out.numbers), symprec=0.001
    )
    if sg.number != number or out.get_chemical_formula() != a.get_chemical_formula():
        raise ValueError("Unexpected cubic projection")
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--ranks", type=int, default=4)
    args = parser.parse_args()
    for case, number in CUBIC.items():
        a = idealize(relaxed(args.root / case / "pw.out"), number)
        folder = args.root / ("cubic-" + case)
        write_input(a, folder, args.root / "pp", pressure=300)
        print(folder, flush=True)
        run_program(folder, args.ranks, "pw.x", "pw")
        atoms = relaxed(folder / "pw.out")
        folder = args.root / ("cubic6-" + case)
        write_input(atoms, folder, args.root / "pp", grid=6)
        print(folder, flush=True)
        run_program(folder, args.ranks, "pw.x", "pw")


if __name__ == "__main__":
    main()
