"""Recheck archived wavefunctions, rankings and input identities without a GPU."""

import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from . import neural
from .materials import batch, literature
from .optimizer import audit
from .potential import INTERNAL, SCANS, Surface, load
from .search import evidence
from .solver import Box

ROOT = Path(__file__).resolve().parent


def check_simulation(folder):
    doc = json.loads((folder / "summary.json").read_text())
    for file, key in [(SCANS, "scan_sha256"), (INTERNAL, "internal_sha256")]:
        if doc[key] != hashlib.sha256(file.read_bytes()).hexdigest():
            raise ValueError(f"Changed input {file}")
    rows = load()
    if {(r["target_GPa"], r["k"]) for r in doc["cases"]} != {
        (p, k) for p in (50, 100) for k in (4, 8, 12)
    }:
        raise ValueError("Missing pressure or mesh")
    for case in doc["cases"]:
        surface = Surface(rows, case["target_GPa"], case["k"])
        line = case["one_dimension"]
        cut = surface.cuts["x"]
        np.testing.assert_allclose(
            cut.minimum(), [line["minimum_q_A"], line["minimum_meV"] / 1000], atol=1e-10
        )
        if line["max_FD_difference_meV"] > 0.002:
            raise ArithmeticError("1D solver mismatch")
        if case["k"] == 12:
            continue
        for isotope in ("H", "D"):
            r = case["two_dimensions"][isotope]
            with np.load(folder / r["density"], allow_pickle=False) as f:
                for key, metric in [("ground", "ground"), ("thermal", "thermal_300K")]:
                    prob = f[key]
                    if prob.min() < 0:
                        raise ValueError("Negative probability")
                    np.testing.assert_allclose(prob.sum(), 1, atol=1e-10)
                    radius2 = f["x"][:, None] ** 2 + f["x"][None, :] ** 2
                    np.testing.assert_allclose(
                        (prob * radius2).sum(), r[metric]["rms_q_A"] ** 2
                    )
                h = Box(95, surface.limit, 2).hamiltonian(surface, r["mass_u"])
                spec = h.solve(26, 3)
                np.testing.assert_allclose(
                    spec.energies.numpy() * 1000,
                    r["first_eight_levels_meV"][:3],
                    atol=0.0005,
                )
                if case["k"] == 8:
                    model = neural.restore(folder / r["checkpoint"])
                    final = Box(len(f["x"]), surface.limit, 2).hamiltonian(
                        surface, r["mass_u"]
                    )
                    with torch.no_grad():
                        psi = model(model.features(final.box))
                        energy = final.rayleigh(psi).item() * 1000
                    np.testing.assert_allclose(
                        energy, r["neural"]["energy_meV"], atol=1e-7
                    )
                    fidelity = (psi.numpy() * np.sqrt(f["ground"])).sum() ** 2
                    np.testing.assert_allclose(
                        fidelity, r["neural"]["fidelity"], atol=1e-8
                    )
    print("Verified energy levels, saved densities and neural states.")


def check_search(folder):
    doc = json.loads((folder / "search.json").read_text())
    known = literature()
    proposals, stress, _ = batch(known, "cpu")
    with gzip.open(folder / "generated.csv.gz", "rt") as stream:
        data = list(csv.DictReader(stream))
    for key in (
        "predicted_K",
        "score_K",
        "without_nearest_family_K",
        "distance",
        "GPa",
    ):
        np.testing.assert_allclose(
            [float(r[key]) for r in data], [r[key] for r in proposals], atol=1e-6
        )
    if any(
        r["formula"] != q["formula"] or r["supported"] != str(q["supported"])
        for r, q in zip(data, proposals, strict=True)
    ):
        raise ValueError("Changed screening pool")
    for key in ("MAE_K", "high_tail_MAE_K", "detected", "penalty_K"):
        np.testing.assert_allclose(stress[key], doc["validation"][key])
    pools = {
        "literature": known,
        "evidence": evidence(known),
        "hypotheses": proposals,
        "stress": proposals,
    }
    for r in doc["searches"]:
        rows = pools[r["pool"]]
        verification = audit(
            r,
            [x["GPa"] for x in rows],
            [x[r["temperature_column"]] for x in rows],
            [x.get("supported", True) for x in rows],
            cap=r["cap_GPa"],
            target=doc["threshold_K"],
        )
        if (
            any(r[k] != v for k, v in verification.items())
            or len(r["winners"]) != r["trials"]
        ):
            raise ValueError("Search audit failed")
    print(
        "Recomputed",
        len(proposals),
        "scores on CPU and verified",
        len(doc["searches"]),
        "simulated optimization experiments.",
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    check_search(ROOT / "search_results")
    check_simulation(ROOT / "results")
