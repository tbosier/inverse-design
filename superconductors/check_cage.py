"""Replay DFPT, acoustic sum rule and displacement results from the bundle."""

import gzip
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from ase.io import read

from .cage_results import analyze
from .collect import RESULTS
from .distort import analyze as slope
from .distort import mode
from .electronic import relaxed
from .verify import check


def verify(results=RESULTS):
    modes = json.loads((results / "cage.json").read_text())
    if len(modes) != 2:
        raise ValueError("Missing pressure")
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for row in modes:
            pressure = row["target_GPa"]
            src = results / f"LuBeH8-{pressure}"
            for name in ["pw", "ph"]:
                (folder / (name + ".out")).write_bytes(
                    gzip.decompress((src / (name + ".out.gz")).read_bytes())
                )
            shutil.copyfile(src / "modes", folder / "modes")
            actual = analyze(folder, pressure)
            check(row, actual)
            if actual["irreps_converged"] != 12:
                raise ValueError("Incomplete phonon response")
            a = relaxed(folder / "pw.out")
            eig = (src / "modes").read_text().splitlines()
            vectors = []
            for i, line in enumerate(eig):
                if "freq (" in line:
                    vectors.append(
                        np.array(
                            [
                                [float(v) for v in z.strip(" ()").split()]
                                for z in eig[i + 1 : i + 11]
                            ]
                        )[:, ::2]
                    )
            if len(vectors) != 30:
                raise ValueError("Missing eigenvectors")
            if pressure == 100 and not np.isclose(
                abs((vectors[0] * mode(a, True)).sum()), 1.0, atol=0.0001
            ):
                raise ValueError("Unexpected distortion direction")
            for odd in (False, True):
                prefix = "odd-" if odd else ""
                checks = json.loads(
                    (results / (prefix + "distortions.json")).read_text()
                )
                for grid in [4, 8]:
                    ref = next(
                        r
                        for r in checks
                        if r["target_GPa"] == pressure and r["k"] == grid
                    )
                    p = src / (prefix + f"displace-k{grid}") / "pw.out.gz"
                    file = folder / "distortion.out"
                    file.write_bytes(gzip.decompress(p.read_bytes()))
                    b = read(file, format="espresso-out")
                    check(ref, slope(a, b, pressure, grid, odd))
    print("Verified two zone-centre calculations and eight force projections.")


if __name__ == "__main__":
    verify()
