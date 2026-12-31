"""Read tabulated literature values without loading any workbook macros."""

import csv
import json
import re
import sys
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

SOURCE = "https://zenodo.org/records/14800413"
DIGEST = "25890c981bf8b1b242702f0df0a22e44bf7464541e1ce22688b15fb292f18658"
ROOT = Path(__file__).resolve().parent


def import_table(path):
    if sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Use Database-ternary.xlsm from Zenodo record 14800413")
    with ZipFile(path) as z:

        def xml(name):
            return ElementTree.fromstring(z.read(f"xl/{name}.xml"))

        strings = [
            "".join(a.text or "" for a in si.findall(".//{*}t"))
            for si in xml("sharedStrings")
        ]
        sheet = xml("worksheets/sheet1")
    rows = []
    for row in sheet.findall(".//{*}row"):
        if int(row.get("r")) < 8:
            continue
        cells = {}
        for cell in row.findall("{*}c"):
            value = cell.findtext("{*}v")
            if value is None:
                continue
            col = cell.get("r").rstrip("0123456789")
            cells[col] = strings[int(value)] if cell.get("t") == "s" else value
        if not cells:
            continue
        if int(cells["A"]) != len(rows) + 1:
            raise ValueError("Non-sequential entry")
        rows.append(
            {
                "row": row.get("r"),
                "formula": cells["B"],
                "GPa": cells["F"],
                "K": cells["G"],
                "source": cells["I"],
                "hydrogen_fraction": cells["C"],
                "mass_ratio": cells["D"],
                "electronegativity": cells["E"],
            }
        )
    return rows


def summarize(rows):
    ambient = [r for r in rows if float(r["GPa"]) == 0]
    hot = [r for r in rows if float(r["K"]) >= 300]
    return {
        "source": SOURCE,
        "workbook_sha256": DIGEST,
        "rows": len(rows),
        "formulas": len({r["formula"] for r in rows}),
        "zero_GPa_rows": len(ambient),
        "zero_GPa_max": max(ambient, key=lambda r: float(r["K"])),
        "zero_GPa_at_least_300_K": sum(float(r["K"]) >= 300 for r in ambient),
        "rows_at_least_300_K": len(hot),
        "hot_formulas": sorted({r["formula"] for r in hot}),
        "hot_formula_pressure_pairs": len(
            {(r["formula"], float(r["GPa"])) for r in hot}
        ),
        "minimum_GPa_at_least_300_K": min(float(r["GPa"]) for r in hot),
    }


def save_csv(name, rows):
    with (ROOT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def export(rows):
    save_csv("literature.csv", rows)
    save_csv(
        "parents.csv",
        [
            {k: r[k] for k in ("row", "formula", "GPa", "K", "source")}
            for r in rows
            if re.fullmatch(r"Li2[A-Z][a-z]?H1[67]", r["formula"])
        ],
    )
    summary = summarize(rows)
    (ROOT / "survey.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    export(import_table(Path(sys.argv[1])))
