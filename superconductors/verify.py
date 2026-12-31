"""Replay all derived metrics from the archived QE logs and compact spectra."""

import gzip
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .bonding import descriptor
from .collect import BINARY, CASES, RESULTS, TRIPLES, geometry, mixing


def check(row, values):
    for key, value in values.items():
        if isinstance(value, str):
            if value != row[key]:
                raise ValueError(f"Mismatch in {key}")
        else:
            np.testing.assert_allclose(
                value, row[key], atol=1e-8, rtol=1e-9, err_msg=key
            )


def get_log(folder, name="pw"):
    text = gzip.decompress((folder / (name + ".out.gz")).read_bytes()).decode()
    if "JOB DONE." not in text or "convergence NOT achieved" in text:
        raise ValueError(f"Incomplete log {folder}/{name}")
    return text


def read_state(file):
    with np.load(file, allow_pickle=False) as data:
        return {k: a.item() if a.ndim == 0 else a for k, a in data.items()}


def verify(folder=RESULTS):
    metrics = json.loads((folder / "metrics.json").read_text())
    if (
        len(metrics["geometry"]) != 20
        or len(metrics["electronic"]) != 12
        or len(metrics["cubic"]) != 4
        or len(metrics["mixing"]) != 6
    ):
        raise ValueError("Missing calculations")
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "pw.out"
        rows = {}
        for original in metrics["geometry"] + metrics["cubic"]:
            tag, m = original["case"], original["method"]
            alternate = "cubic_minus_trigonal_meV_atom" in original
            dirname = (
                "cubic_" + m if alternate else "electronic" if m.startswith("NC") else m
            )
            path.write_text(get_log(folder / tag / dirname))
            a, calculated = geometry(path, tag, m, m == "USPP3" or tag in BINARY)
            check(original, calculated)
            if alternate:
                diff = calculated["enthalpy_eV"] - rows[tag, m]["enthalpy_eV"]
                check(original, {"cubic_minus_trigonal_meV_atom": 1000 * diff / len(a)})
            else:
                rows[tag, m] = calculated
    for triple in TRIPLES:
        for m in ("USPP3", "USPP6", "NC5"):
            c = next(
                r
                for r in metrics["mixing"]
                if r["method"] == m and r["mixed"] == triple[0]
            )
            check(c, {"delta_H_meV_atom": mixing([rows[tag, m] for tag in triple])})
    for tag in CASES:
        case = folder / tag
        get_log(case / "electronic", "pp")
        coarse = read_state(case / "coarse.npz")
        calculated = descriptor(**coarse)
        spectra = [(False, calculated)]
        if tag in BINARY or tag in [t[0] for t in TRIPLES]:
            dense = read_state(case / "dense.npz")
            if dense["n"] != coarse["n"] or dense["nh"] != coarse["nh"]:
                raise ValueError(tag)
            spectra.append(
                (
                    True,
                    descriptor(
                        **dense,
                        elf=coarse["elf"],
                        thresholds=(calculated["phi"], calculated["phi_diagonal"]),
                    ),
                )
            )
        for shifted, values in spectra:
            original = next(
                r
                for r in metrics["electronic"]
                if r["case"] == tag and r["shifted"] == shifted
            )
            check(original, values)
            path = case / ("dense" if shifted else "electronic")
            pw = get_log(path)
            ef = float(re.findall(r"the Fermi energy is\s+([-0-9.]+)", pw)[-1])
            check(original, {"fermi_eV": ef})
            get_log(path, "pdos")
    print(
        "Verified all 24 energy calculations, 6 mixing comparisons and 12 spectral summaries."
    )


if __name__ == "__main__":
    verify()
