"""Build a self-contained report from a scored run. No external assets or server."""

import json
from pathlib import Path

import numpy as np

from .data import load_json
from .networks import trees
from .tracks import initial


def render(root):
    cfg = load_json(root / "protocol.json")
    summary = load_json(root / "summary.json")
    with np.load(root / "data" / "unseen.npz") as raw:
        parents, masks = trees(3)
        layouts = raw["topology"]
        coords = np.concatenate((raw["sites"], raw["positions"]), axis=1)
        radii = np.take_along_axis(raw["radii"], masks[layouts] - 1, axis=1)
        cases = [
            {
                "xy": xy.round(6).tolist(),
                "parent": parent.tolist(),
                "r": (1000 * r).round(5).tolist(),
                "q": (1e6 * q).round(4).tolist(),
                "cost": float(cost),
                "direct": float(direct),
            }
            for xy, parent, r, q, cost, direct in zip(
                coords,
                parents[layouts],
                radii,
                raw["demand"],
                raw["cost"],
                raw["direct"],
                strict=True,
            )
        ]
    records = load_json(root / "data" / "tracks.json")
    for trace, score in zip(records, summary["tracks"], strict=True):
        x = np.asarray(trace["x"])
        z0 = np.r_[0, initial(x, trace["drop"], trace["kind"]) ** 2, trace["drop"]]
        score.update(
            x=x.tolist(), z=trace["z"], initial_z=z0.tolist(), t=trace["elapsed"]
        )
    data = {
        "cfg": cfg,
        "score": summary,
        "cases": cases,
        "duration": load_json(root / "runtime.json")["seconds"],
        "fit": load_json(root / "frozen" / "junction.json"),
        "negative": load_json(root / "data" / "shuffled.json"),
    }
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    template = Path(__file__).with_name("report.html").read_text()
    (root / "report.html").write_text(template.replace("__EXPERIMENT__", payload))
