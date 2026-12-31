"""Calculate and validate the quantum motion of the LuBeH8 hydrogen cage."""

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import scipy
import torch

from .experiment import harmonic_check, one_dimension, two_dimensions
from .potential import INTERNAL, SCANS, Surface, load
from .solver import DEUTERIUM, HYDROGEN


def simulate(device, out, meshes, train):
    out.mkdir(parents=True, exist_ok=True)
    rows = load()
    controls = load(INTERNAL)
    results = {
        "material": "LuBeH8",
        "model": "Frozen Gamma doublet in a fixed cubic cell",
        "scan_sha256": hashlib.sha256(SCANS.read_bytes()).hexdigest(),
        "internal_sha256": hashlib.sha256(INTERNAL.read_bytes()).hexdigest(),
        "electronic_calculations": len(rows)
        + len(controls)
        + int(sum(r["steps"] - 1 for r in controls if r["q_A"] == 0)),
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "CPU",
        "precision": "float64",
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "scipy": scipy.__version__,
            "numpy": np.__version__,
        },
        "oscillator_checks": harmonic_check(device),
        "cases": [],
    }
    print(results["device"], "oscillator checks passed", flush=True)
    for p in (50, 100):
        for k in meshes:
            surface = Surface(rows, p, k)
            alt = Surface(rows, p, k, forces=False)
            line = one_dimension(surface, device)
            case = {
                "target_GPa": p,
                "k": k,
                "one_dimension": line,
                "angle_checks": surface.test_angles(),
            }
            check = [r for r in controls if r["target_GPa"] == p and r["k"] == k]
            if check:
                base, displaced = check[:2]
                if base["q_A"] != 0 or displaced["q_A"] != 0.02:
                    raise ValueError("Missing internal-coordinate reference")
                case["internal_check"] = {
                    "origin_GPa": base["pressure_GPa"],
                    "max_atomic_force_eV_A": base["max_force_eV_A"],
                    "shift_per_H_A": base["shift_per_H_A"],
                    "stiffness_at_002_eV_A2": displaced["gradient_eV_A"] / 0.02,
                    "delta_at_002_meV": 1000 * displaced["delta_eV"],
                }
            print(
                f"{p} GPa grid {k}³  1D minimum {line['minimum_meV']:.4f} meV  gap {line['gap_meV']:.3f} meV",
                flush=True,
            )
            if "y" in surface.cuts:
                case["two_dimensions"] = {}
                case["static_minimum_meV"] = (
                    min(c.minimum()[1] for c in surface.cuts.values()) * 1000
                )
                for isotope, mass in [("H", HYDROGEN), ("D", DEUTERIUM)]:
                    name = f"{p}-k{k}-{isotope}"
                    checkpoint = out / f"state-{name}.npz" if train and k == 8 else None
                    row, data = two_dimensions(surface, alt, mass, device, checkpoint)
                    row["density"] = f"density-{name}.npz"
                    np.savez_compressed(out / row["density"], **data)
                    case["two_dimensions"][isotope] = row
                    text = f"  {isotope} 2D  E0 {row['E0_meV']:.4f} meV  gap {row['gap_meV']:.4f} meV"
                    if checkpoint:
                        text += f"  fidelity {row['neural']['fidelity']:.8f}"
                    print(text, flush=True)
            results["cases"].append(case)
    (out / "summary.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
    if set(meshes) == {4, 8, 12}:
        from .report import render

        render(out)
    return results


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    cli.add_argument("--out", type=Path, default=Path("runs/quantum"))
    cli.add_argument(
        "--meshes", nargs="+", type=int, choices=(4, 8, 12), default=[4, 8, 12]
    )
    cli.add_argument("--skip-training", action="store_true")
    args = cli.parse_args()
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        cli.error("No CUDA device is visible. Run with --device cpu or enable CUDA.")
    torch.set_num_threads(1)
    simulate(device, args.out, args.meshes, not args.skip_training)


if __name__ == "__main__":
    main()
