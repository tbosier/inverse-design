"""Build the ambient phase index and a local cache of structures for screening."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.formula import Formula
from ase.io import read

from .ambient_audit import DIGEST, HTSC, key
from .fetch import fetch, install
from .gates import formulas
from .metal_pilot import seed
from .scandium_results import OUT as FOLLOWUP

FIGSHARE = "https://ndownloader.figshare.com/files/"
FILES = {
    "mp.csv.gz": (
        FIGSHARE + "52080797",
        "f1d083a56cacb02cdcb556830f58216890f84503c6a19e1c53bf92939aaedb8e",
    ),
    "mp-structures.gz": (
        FIGSHARE + "40344436",
        "553d6272f049a8f4ec26e503b89751e2616dd3af53d086545f6ea00f317a361f",
    ),
    "gaps.gz": (
        FIGSHARE + "13309253",
        "48481abc390e0772defbbfa68d7db3b9bdef2519d407b82a581f2298f7df080f",
    ),
    "HTSC-2025.json": (HTSC, DIGEST),
}


def canonical(formula):
    return key(Formula(formula).count())


def matched(root, names):
    """Retain every matching structure ID. Never merge polymorphs by formula."""
    index = {canonical(f): f for f in names}
    if len(index) != len(names):
        raise ValueError("Duplicate reduced composition in proposals")
    old = json.loads(gzip.decompress((root / "gaps.gz").read_bytes()))
    gaps = {
        r["mpid"]: r
        for r in (dict(zip(old["columns"], line, strict=True)) for line in old["data"])
    }
    rows = {}
    with gzip.open(root / "mp.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            if not re.search("H(?![a-z])", r["formula"]):
                continue
            c = canonical(r["formula"])
            if c not in index:
                continue
            tag = r["material_id"]
            prior = gaps.get(tag)
            # A legacy id match is a tentative hint only. No structural identity
            # across database releases is assumed even if compositions agree.
            gap = None
            if prior and canonical(prior["formula"]) == c:
                gap = prior["gap pbe"]
            if tag in rows:
                raise ValueError(f"Duplicate MP id {tag}")
            rows[tag] = {
                "formula": index[c],
                "source": "MP",
                "phase": r["spacegroup_symbol"],
                "hull_meV": round(1000 * float(r["energy_above_hull"]), 6),
                "gap_hint_eV": gap,
                "atoms": int(float(r["n_sites"])),
            }
    return rows


def mp_cells(file, rows):
    """Extract selected entries from a pinned column-oriented export.

    Use the id column to skip decoding most of the 1 GB of structure JSON.
    Verify every selected entry's ID, occupancy, composition and site count.
    """
    data = gzip.decompress(file.read_bytes())
    cursor = data.index(b',"entry":')
    ids = json.loads(data[:cursor] + b"}")["material_id"]
    for i, tag in ids.items():
        if tag not in rows:
            continue
        marker = b'"' + i.encode() + b'":{"@module":"pymatgen.entries.computed_entries"'
        cursor = data.index(marker, cursor)
        start = cursor + len(i) + 3
        obj, _ = json.JSONDecoder().raw_decode(
            data[start : start + 1_000_000].decode("ascii")
        )
        if obj["data"]["material_id"] != tag:
            raise ValueError(tag)
        c = obj["structure"]
        symbols = []
        for site in c["sites"]:
            (sp,) = site["species"]
            if sp["occu"] != 1:
                raise ValueError(f"Partial occupancy in {tag}")
            symbols.append(sp["element"])
        if (
            key(Counter(symbols)) != canonical(rows[tag]["formula"])
            or len(symbols) != rows[tag]["atoms"]
        ):
            raise ValueError(f"Structure mismatch for {tag}")
        yield (
            tag,
            Atoms(
                symbols,
                scaled_positions=[s["abc"] for s in c["sites"]],
                cell=c["lattice"]["matrix"],
                pbc=True,
            ),
        )


def compact(a):
    return {
        "symbols": list(a.symbols),
        "cell": a.cell.tolist(),
        "scaled_positions": a.get_scaled_positions().tolist(),
        "pbc": True,
    }


def prepare(root, download=False):
    for name, (url, digest) in FILES.items():
        path = root / name
        if download:
            install(path, digest, lambda u=url: fetch(u))
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected input {name}")
    names = formulas()
    rows = matched(root, names)
    cells = dict(mp_cells(root / "mp-structures.gz", rows))
    if rows.keys() != cells.keys():
        raise ValueError("Incomplete structure export")
    pilot = cells["mp-1017629"]
    np.testing.assert_allclose(pilot.cell, seed().cell, atol=1e-6)
    np.testing.assert_array_equal(pilot.numbers, seed().numbers)
    np.testing.assert_allclose(pilot.positions, seed().positions, atol=1e-6)
    htsc = json.loads((root / "HTSC-2025.json").read_text())
    for name, ident in names.items():
        if not ident:
            continue
        cell = read(io.StringIO(htsc[ident]["cif"]), format="cif")
        if key(cell.symbols.formula.count()) != canonical(name):
            raise ValueError(ident)
        rows[ident] = dict(
            formula=name,
            source="HTSC",
            atoms=len(cell),
            **({"previously_checked": True} if name == "SrAuH3" else {}),
        )
        cells[ident] = cell

    # These cells were already assessed. Use them as controls, never as new proposals.
    prior = json.loads((FOLLOWUP / "analysis.json").read_text())
    for case, name in prior["formulas"].items():
        tag = "local-" + case
        cells[tag] = read(FOLLOWUP / (case + ".cif"))
        comparison = prior["stages"]["2"]["comparison"][case]
        rows[tag] = {
            "formula": name,
            "source": "QE",
            "atoms": len(cells[tag]),
            "previously_checked": True,
            "restricted_gap_meV": comparison["restricted_hull_gap_meV_atom"],
        }
    table = json.loads((FOLLOWUP / "published_frontier.json").read_text())
    for record in table["additional_rows"]:
        rows["Pires-" + str(record["SI_id"])] = {
            "formula": record["formula"],
            "source": "Pires",
            "hull_meV": record["hull_meV_atom"],
            "phase": str(record["space_group"]),
        }
    # Sample genuinely unlisted compositions as well. ABH3 is compatible with a
    # five-site cubic perovskite seed. Keep the metals in generator order.
    listed = {r["formula"] for r in rows.values()}
    for name in sorted(names.keys() - listed):
        if re.fullmatch(r"(?:[A-Z][a-z]?){2}H3", name):
            rows["trial-" + name] = {
                "formula": name,
                "source": "prototype",
                "phase": "Pm-3m",
                "atoms": 5,
            }
    (root / "cells.json").write_text(
        json.dumps({k: compact(v) for k, v in cells.items()})
    )
    (root / "index.json").write_text(
        json.dumps(rows, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )
    print(len(names), "formulas", Counter(r["source"] for r in rows.values()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--fetch", action="store_true")
    args = cli.parse_args()
    prepare(args.root, args.fetch)
