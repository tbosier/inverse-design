"""Run and replay an initial fixed-cell DFT check on selected queue entries."""

import argparse
import csv
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from ase import Atoms
from ase.io import read

from .collect import snapshot
from .gates import OUT
from .measure import run_program
from .metal_pilot import make, pseudos, seed
from .metal_results import check_cell, verify_pw, wall
from .scandium_results import check_report, details
from .zero_results import gap


def build(record, cells):
    if record["source"] == "prototype":
        return Atoms(
            record["formula"],
            scaled_positions=seed().get_scaled_positions(),
            cell=[float(record["a_A"])] * 3,
            pbc=True,
        )
    return Atoms(**cells[record["id"]])


def mesh(record):
    return 6 if int(record["atoms"]) <= 5 else 4


def launch(root, records, cells, ranks):
    for tag, r in records.items():
        cell = build(r, cells)
        folder = root / ("check-gate-" + tag)
        if (folder / "pw.out").exists():
            raise FileExistsError(folder)
        pseudos(root, cell)
        make(folder, cell, mesh(r), bands=None)
        run_program(folder, ranks, "pw.x", "pw", min(ranks, 2))
        print(tag, gap(folder / "pw.out")["sampled_gap_eV"], "eV", flush=True)


def read_result(folder, r):
    log = verify_pw(folder, mesh(r))
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "pw.out"
        path.write_text(log)
        cell = read(path, format="espresso-out")
        check_cell(cell, read(folder / "pw.in", format="espresso-in"))
        if r["source"] == "prototype":
            check_cell(cell, build(r, {}))
        if (
            cell.symbols.formula.reduce()[0].count()
            != Atoms(r["formula"]).symbols.formula.reduce()[0].count()
        ):
            raise ValueError("Wrong stoichiometry")
        return dict(
            formula=r["formula"],
            grid=mesh(r),
            fixed_cell=True,
            bands=gap(path),
            pw_wall_s=wall(log, "PWSCF"),
            **details(cell),
        )


def collect(path, records, root=None):
    report = {}
    for tag, r in records.items():
        folder = path / "fixed" / tag
        if root:
            snapshot(root / ("check-gate-" + tag), folder, ["pw"])
        report[tag] = read_result(folder, r)
    return report


def selected(path, slots=None):
    with (path / "queue.csv").open() as f:
        rows = list(csv.DictReader(f))
    records = {}
    for r in rows:
        if slots is None or int(r["slot"]) in slots:
            tag = r["id"]
            if not re.fullmatch(r"[A-Za-z0-9_-]+", tag) or float(r["target_GPa"]) != 0:
                raise ValueError(tag)
            records[tag] = r
    if slots is not None and len(slots) != len(records):
        raise ValueError("Expected distinct slots from the queue")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--path", type=Path, default=OUT, help="Directory with queue.csv"
    )
    parser.add_argument("--slots", nargs="+", type=int)
    parser.add_argument("--cells", type=Path, help="Prepared cells.json for new runs")
    parser.add_argument("--ranks", type=int, default=6)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--run", type=Path, help="QE scratch root")
    actions.add_argument(
        "--archive", type=Path, help="Import successful calculations from this root"
    )
    args = parser.parse_args()
    result = args.path / "fixed.json"
    records = selected(args.path, args.slots)
    if args.run:
        if not args.slots or not args.cells:
            parser.error("Select --slots and provide --cells to run DFT")
        launch(args.run, records, json.loads(args.cells.read_text()), args.ranks)
    elif args.archive:
        data = collect(args.path, records, args.archive)
        result.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    else:
        expected = json.loads(result.read_text())
        data = collect(args.path, {k: records[k] for k in expected})
        check_report(data, expected)
        for tag, m in data.items():
            print(tag, m["bands"]["sampled_gap_eV"], "eV")


if __name__ == "__main__":
    main()
