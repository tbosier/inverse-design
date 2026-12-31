"""Track pressure extrapolation in the archived predictions and check an external set."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
from itertools import product
from pathlib import Path

import numpy as np
from ase.formula import Formula
from ase.io import read

from .scandium import trial
from .scandium_results import FORMULA, OUT, ROOT, check_report, model_estimate

SEARCH = ROOT / "quantum" / "search_results"
HTSC = "https://raw.githubusercontent.com/xqh19970407/HTSC-2025/main/HTSC-2025.json"
DIGEST = "fba2681d115fcd131e0e09086bf0a271d6ecb5ef9e46f238be98d3faac0f92a3"


def key(counts):
    factor = math.gcd(*counts.values())
    return tuple(sorted((s, n // factor) for s, n in counts.items()))


def counts(r):
    return Formula(r["formula"]).count()


def additional_formulas():
    """Try ambient stoichiometries absent from much of the pressure-led search."""
    donors = ["Li", "Na", "K", "Rb", "Cs", "Be", "Mg", "Ca", "Sr", "Ba"]
    partners = [
        "Sc",
        "Ti",
        "V",
        "Cr",
        "Mn",
        "Fe",
        "Co",
        "Ni",
        "Cu",
        "Zn",
        "Y",
        "Zr",
        "Nb",
        "Mo",
        "Tc",
        "Ru",
        "Rh",
        "Pd",
        "Ag",
        "Cd",
        "Hf",
        "Ta",
        "W",
        "Re",
        "Os",
        "Ir",
        "Pt",
        "Au",
        "Hg",
        "Al",
        "Ga",
        "In",
        "Tl",
        "Si",
        "Ge",
        "Sn",
        "Pb",
    ]
    ratios = ((1, 3), (1, 6), (2, 6), (3, 8))
    with (SEARCH / "heldout.csv").open() as file:
        known = {key(counts(row)) for row in csv.DictReader(file)}
    _, generated = at_pressure(0)
    known.update(key(counts(row)) for row in generated)
    candidates = {}
    for a, b, (n, h) in product(donors, partners, ratios):
        composition = key({a: n, b: 1, "H": h})
        if composition not in known:
            candidates[composition] = f"{a}{n if n > 1 else ''}{b}H{h}"
    return candidates


def explain_sc_yb():
    """Independently reconstruct the 0 GPa formula score from the training labels."""
    with (SEARCH / "heldout.csv").open() as file:
        rows = list(csv.DictReader(file))

    def features(atoms):
        metals = sum(atoms.values()) - atoms["H"]
        x = {e: n / metals for e, n in atoms.items() if e != "H"}
        x["H"] = 4 * atoms["H"] / sum(atoms.values())
        return x

    target = features(FORMULA)
    chemical = []
    for row in rows:
        x = features(counts(row))
        chemical.append(
            sum(
                (x.get(e, 0) - target.get(e, 0)) ** 2
                for e in sorted(x.keys() | target.keys())
            )
        )
    p = np.array([float(r["GPa"]) for r in rows])
    y = np.array([float(r["K"]) for r in rows])
    same = np.array([counts(r).keys() == FORMULA.keys() for r in rows])
    w = np.exp(-8 * (np.asarray(chemical) + (p / 125) ** 2))
    w /= w.sum()
    i = w.argmax()
    estimate = model_estimate()
    masked = np.average(y[~same], weights=w[~same])
    np.testing.assert_allclose(
        [w @ y, masked],
        [estimate["predicted_K"], estimate["without_nearest_family_K"]],
        rtol=0,
        atol=1e-8,
    )
    return {
        "training_rows": len(rows),
        "largest_weight_formula": rows[i]["formula"],
        "largest_weight_GPa": float(p[i]),
        "largest_weight": float(w[i]),
        "Sc_Yb_H_weight": float(w[same].sum()),
        "at_least_50_GPa_weight": float(w[p >= 50].sum()),
        "zero_GPa_weight": float(w[p == 0].sum()),
        "predicted_K": estimate["predicted_K"],
        "without_Sc_Yb_H_K": estimate["without_nearest_family_K"],
    }


def at_pressure(p):
    with (SEARCH / "tabulated.csv").open() as file:
        tabulated = [
            r
            for r in csv.DictReader(file)
            if float(r["GPa"]) == p and "," not in r["formula"]
        ]
    with gzip.open(SEARCH / "generated.csv.gz", "rt") as file:
        generated = [r for r in csv.DictReader(file) if float(r["GPa"]) == p]
    return tabulated, generated


def audit(p):
    original, proposals = at_pressure(p)
    families = {frozenset(counts(r)) for r in original}
    overlap = [r for r in proposals if frozenset(counts(r)) in families]
    supported = [r for r in overlap if r["supported"] == "True"]

    def leader(rows):
        if not rows:
            return None
        r = max(rows, key=lambda r: float(r["predicted_K"]))
        return {
            "formula": r["formula"],
            "raw_K": float(r["predicted_K"]),
            "nearest": r["nearest_formula"],
            "nearest_GPa": float(r["nearest_GPa"]),
        }

    return {
        "GPa": p,
        "generated": len(proposals),
        "matching_elements_and_pressure": len(overlap),
        "also_pass_distance": len(supported),
        "best_after_both_filters": leader(supported),
        "supported_at_least_300K": sum(
            float(r["predicted_K"]) >= 300 for r in supported
        ),
        "ScYbH18_has_family_at_pressure": frozenset(("Sc", "Yb", "H")) in families,
    }


def crosscheck(file, export=None):
    raw = file.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("HTSC-2025 data differ from the reference version")
    doc = json.loads(raw)
    compositions = {}
    additional = additional_formulas()
    for name, row in doc.items():
        a = read(io.StringIO(row["cif"]), format="cif")
        composition = key(a.symbols.formula.count())
        if composition in compositions:
            raise ValueError("Ambiguous composition in HTSC-2025")
        compositions[composition] = name
        if name == "MXH3-SrH3Au":
            expected = trial("SrAuH3")
            np.testing.assert_array_equal(a.numbers, expected.numbers)
            np.testing.assert_allclose(a.positions, expected.positions, atol=1e-7)
            np.testing.assert_allclose(a.cell, expected.cell, atol=1e-7)
    old, generated = at_pressure(0)
    known = {key(counts(r)) for r in old}
    candidates = {key(counts(r)) for r in generated}
    matches = sorted(
        (
            {
                "formula": additional[c],
                "source_id": name,
                "tabulated_K": doc[name]["tc"],
            }
            for c, name in compositions.items()
            if c in additional
        ),
        key=lambda row: (-row["tabulated_K"], row["formula"]),
    )
    if export:
        with export.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["formula", "HTSC_2025_entry"])
            for c, formula in sorted(additional.items(), key=lambda p: p[1]):
                writer.writerow([formula, compositions.get(c)])
    return {
        "source": HTSC,
        "sha256": DIGEST,
        "rows": len(doc),
        "distinct_reduced_formulas": len(compositions),
        "original_ambient_overlap": len(compositions.keys() & known),
        "generated_ambient_overlap": len(compositions.keys() & candidates),
        "additional_formulas": len(additional),
        "additional_overlap": len(matches),
        "top_five_additional_matches": matches[:5],
        "contains_ScYbH18": key(Formula("ScYbH18").count()) in compositions,
        "highest_tabulated_K": max(r["tc"] for r in doc.values()),
        "SrAuH3_K": doc["MXH3-SrH3Au"]["tc"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--save", action="store_true")
    parser.add_argument(
        "--export", type=Path, help="Write all additional formulas as CSV"
    )
    args = parser.parse_args()
    if args.fetch:
        from .fetch import fetch, install

        install(args.source, DIGEST, lambda: fetch(HTSC))
    report = {
        "HTSC_2025": crosscheck(args.source, args.export),
        "ScYbH18_at_0_GPa": explain_sc_yb(),
        "slices": [audit(p) for p in (0, 1, 10, 25, 50, 75, 100)],
    }
    file = OUT / "pressure_audit.json"
    if args.save:
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps(report, indent=2) + "\n")
    else:
        check_report(report, json.loads(file.read_text()))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
