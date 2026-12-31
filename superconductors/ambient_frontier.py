"""Compare published Tc and hull energies from one ambient-pressure study."""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

from ase.formula import Formula

from .ambient_audit import additional_formulas, at_pressure, counts, key
from .frontier import pareto
from .scandium_results import OUT

SOURCE = "https://pure.mpg.de/rest/items/item_3699443_1/component/file_3699444/content"
DIGEST = "85c721cc575f6c827044d53f34776077d7ace0801881c0c4cdfa60abb204d163"


def published_rows(file):
    """Read Table 1 in Pires et al., Computational Materials Today 10, 100052."""
    if hashlib.sha256(file.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected edition of the article")
    page = subprocess.check_output(
        ["pdftotext", "-layout", "-f", "5", "-l", "5", file.resolve(), "-"],
        text=True,
    )
    pattern = re.compile(
        r"^\s*([A-Za-z0-9]+)\s+(\d+)\s+(\d+)\s+(\d+)\s+([0-9.]+)"
        r"\s+([0-9.]+)\s+(?:\[\d+\]\s+)?SI #(\d+)",
        re.MULTILINE,
    )
    rows = [
        {
            "formula": f,
            "space_group": int(sg),
            "hull_meV_atom": int(hull),
            "omega_log_K": int(omega),
            "lambda": float(epc),
            "K": float(tc),
            "SI_id": int(idx),
        }
        for f, sg, hull, omega, epc, tc, idx in pattern.findall(page)
    ]
    if len(rows) != 64 or len({r["SI_id"] for r in rows}) != 64:
        raise ValueError("Incomplete or duplicated rows in Table 1")
    return rows


def compare(file):
    rows = published_rows(file)
    pool = {key(Formula(r["formula"]).count()) for r in rows}
    original, generated = at_pressure(0)
    extra = additional_formulas()
    return {
        "source": SOURCE + "#page=5",
        "sha256": DIGEST,
        "doi": "10.1016/j.commt.2026.100052",
        "table": 1,
        "pressure": "ambient",
        "rows": len(rows),
        "original_ambient_matches": len(pool & {key(counts(r)) for r in original}),
        "generated_matches": len(pool & {key(counts(r)) for r in generated}),
        "additional_matches": len(pool & extra.keys()),
        "additional_rows": [r for r in rows if key(counts(r)) in extra],
        "frontier": pareto(rows, cost="hull_meV_atom"),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paper", type=Path)
    cli.add_argument("--fetch", action="store_true")
    cli.add_argument("--save", action="store_true")
    args = cli.parse_args()
    if args.fetch:
        from .fetch import fetch, install

        install(args.paper, DIGEST, lambda: fetch(SOURCE))
    report = compare(args.paper)
    file = OUT / "published_frontier.json"
    if args.save:
        file.parent.mkdir(exist_ok=True, parents=True)
        file.write_text(json.dumps(report, indent=2) + "\n")
    elif report != json.loads(file.read_text()):
        raise ValueError("Published frontier differs from the archive")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
