"""Package physical results and CIFs in a self-contained offline report."""

import csv
import json
from pathlib import Path

import numpy as np
from ase.io import read

from .collect import RESULTS, TRIPLES
from .verify import read_state

ROOT = Path(__file__).resolve().parent


def structure(folder, filename="relaxed.cif"):
    path = folder / filename
    a = read(path)
    return {
        "symbols": a.get_chemical_symbols(),
        "cartesian": a.positions.round(7).tolist(),
        "cell": np.asarray(a.cell).round(7).tolist(),
        "cif": path.read_text(),
    }


def spectrum(path):
    data = read_state(path)
    ev = data["energies"] - data["ef"]
    window = np.flatnonzero(np.abs(ev) <= 1.5)[::2]
    return (
        np.column_stack([ev[window], data["dos"][window], data["h"][window]])
        .round(6)
        .tolist()
    )


def render(dest=RESULTS):
    metrics = json.loads((dest / "metrics.json").read_text())
    designs = [t[0] for t in TRIPLES]
    metrics["designs"] = {
        tag: {
            **structure(dest / tag),
            "spectra": [spectrum(dest / tag / f"{k}.npz") for k in ("coarse", "dense")],
        }
        for tag in designs
    }
    for stem in ["frontier", "cage", "distortions"]:
        if (dest / f"{stem}.json").exists():
            metrics[stem] = json.loads((dest / f"{stem}.json").read_text())
    if (dest / "ambient.json").exists():
        metrics["zero"] = json.loads((dest / "ambient.json").read_text())
        for tag in designs:
            metrics["designs"][tag]["ambient"] = structure(dest / tag, "ambient.cif")
    metrics["validation"] = json.loads((ROOT / "validation.json").read_text())
    with (ROOT / "literature.csv").open() as f:
        data = list(csv.DictReader(f))
    metrics["references"] = [
        [r["formula"], float(r["GPa"]), float(r["K"]), int(r["row"])] for r in data
    ]
    payload = json.dumps(metrics, separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c"
    )
    text = (ROOT / "report_template.html").read_text()
    (dest / "report.html").write_text(text.replace("__DATA__", payload))


if __name__ == "__main__":
    render()
