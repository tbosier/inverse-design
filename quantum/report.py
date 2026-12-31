"""Create a self-contained, offline report from a completed simulation."""

import argparse
import base64
import json
from pathlib import Path

import numpy as np

from .potential import Surface, load


def render(folder):
    payload = json.loads((folder / "summary.json").read_text())
    rows = load()
    x = np.linspace(0, 0.6, 301)
    for case in payload["cases"]:
        p, k = case["target_GPa"], case["k"]
        surface = Surface(rows, p, k)
        case["curve"] = np.round(surface.cuts["x"](x) * 1000, 6).tolist()
        case["samples"] = [
            [q, round(e * 1000, 6)]
            for q, e in zip(surface.cuts["x"].q, surface.cuts["x"].energy, strict=True)
            if q <= 0.6
        ]
        for row in case.get("two_dimensions", {}).values():
            with np.load(folder / row["density"], allow_pickle=False) as f:
                # Encode only for display. The saved densities keep float64 precision.
                for name in ["ground", "thermal"]:
                    z = f[name]
                    pixels = (255 * z.T[::-1] / z.max()).round().astype(np.uint8)
                    row[name + "_map"] = base64.b64encode(pixels.tobytes()).decode(
                        "ascii"
                    )
                row["step"] = float(f["x"][1] - f["x"][0])
    template = Path(__file__).with_name("report.html").read_text()
    data = json.dumps(payload, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    (folder / "report.html").write_text(template.replace("__EXPERIMENT__", data))


def render_search(folder):
    import csv
    import gzip

    root = Path(__file__).parent
    template = (root / "search.html").read_text()
    css = (root / "report.html").read_text().split("<style>")[1].split("</style>")[0]
    doc = json.loads((folder / "search.json").read_text())
    with gzip.open(folder / "generated.csv.gz", "rt") as f:
        doc["proposals"] = [
            [
                r["formula"],
                float(r["GPa"]),
                float(r["predicted_K"]),
                float(r["score_K"]),
                float(r["without_nearest_family_K"]),
                r["nearest_formula"],
                float(r["nearest_GPa"]),
            ]
            for r in csv.DictReader(f)
            if r["supported"] == "True"
        ]
    with (folder / "tabulated.csv").open() as f:
        doc["known"] = [
            [r["formula"], float(r["GPa"]), float(r["K"])] for r in csv.DictReader(f)
        ]
    data = json.dumps(doc, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    (folder / "report.html").write_text(
        template.replace("__STYLE__", css).replace("__EXPERIMENT__", data)
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    folder = cli.parse_args().folder
    if (folder / "search.json").exists():
        render_search(folder)
    else:
        render(folder)
