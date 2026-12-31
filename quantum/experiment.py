"""Matched comparisons for one LuBeH8 hydrogen doublet."""

import numpy as np
import torch
from scipy.optimize import minimize_scalar

from . import neural
from .solver import HYDROGEN, KINETIC, Box, finite_difference, sparse_levels


def harmonic_check(device):
    exact = (2 * KINETIC / HYDROGEN) ** 0.5
    checks = []
    for dim in (1, 2):
        box = Box(95, 1.4, dim, device)
        calc = box.hamiltonian(box.r2 / 2).solve(24, 4)
        energies = calc.energies.cpu().numpy()
        errors = 1000 * np.abs(
            energies[: 1 + dim]
            - np.r_[exact * dim / 2, np.full(dim, exact * (1 + dim / 2))]
        )
        checks.append({"dimensions": dim, "max_energy_error_meV": float(errors.max())})
        if errors.max() > 1e-6:
            raise ArithmeticError("Failed oscillator check")
    return checks


def coherent(cut, cells):
    """Restrict N cells to exactly the same motion. This is a sensitivity test."""
    q, e, w = finite_difference(cut, cut.limit, cells=cells)
    # LAPACK can return arbitrary mixtures of a near-degenerate parity pair.
    # Report their mean density if the tunnelling splitting is unresolved.
    gap = float(1000 * (e[1] - e[0]))
    prob = np.mean(w[:, :2] ** 2, axis=1) if gap < 1e-7 else w[:, 0] ** 2
    return {
        "cells": cells,
        "E0_meV_per_cell": float(1000 * e[0] / cells),
        "gap_meV": gap if gap >= 1e-7 else None,
        "rms_q_A": float(np.sqrt(prob @ q**2)),
        "center_over_peak": float(prob[len(q) // 2] / prob.max()),
        "peak_abs_q_A": float(abs(q[prob.argmax()])),
    }


def one_dimension(surface, device):
    cut = surface.cuts["x"]
    box = Box(511, cut.limit, 1, device)
    calc = box.hamiltonian(cut).solve(72, 4)
    _, fd, _ = finite_difference(cut, cut.limit)
    e = calc.energies.cpu().numpy()
    qmin, emin = cut.minimum()
    return {
        "origin_GPa": surface.origin["pressure_GPa"],
        "max_atomic_force_eV_A": surface.origin["max_force_eV_A"],
        "stiffness_at_002_eV_A2": float(cut.curve(0.02, 1) / 0.02),
        "minimum_q_A": qmin,
        "minimum_meV": 1000 * emin,
        "E0_meV": float(1000 * e[0]),
        "gap_meV": float(1000 * (e[1] - e[0])),
        "max_FD_difference_meV": float(1000 * np.abs(fd - e).max()),
        "coherent": [coherent(cut, cells) for cells in (1, 8, 64, 512)],
    }


def distribution(box, p, limit):
    n = box.n // 2
    return {
        "rms_q_A": float((p * box.r2).sum().sqrt().item()),
        "rms_per_H_A": float((p * box.r2).sum().sqrt().item() / np.sqrt(8)),
        "center_over_peak": (p[n, n] / p.max()).item(),
        "outside_scanned_radius": p[box.r2 > limit**2].sum().item(),
    }


def gaussian_energy(h):
    """A simple variational control with one optimized width."""
    _, s, wall = neural.Wavefunction.features(h.box)

    def energy(width):
        return h.rayleigh(wall * torch.exp(-s * width)).item()

    return minimize_scalar(energy, method="bounded", bounds=(0.001, 10.0)).fun


def even_controls(h, ref):
    """Optimize a small parity-adapted basis without fitting the reference state."""
    comparisons = []
    for count in (4, 6, 8, 10, 12):
        result = h.solve(count, 1, even=True)
        overlap = (result.states[..., 0] * ref.states[..., 0]).sum()
        comparisons.append(
            {
                "coefficients": count**2,
                "fidelity": overlap.square().item(),
                "energy_difference_meV": 1000
                * (result.energies[0] - ref.energies[0]).item(),
            }
        )
    return comparisons


def two_dimensions(surface, alt, mass, device, checkpoint=None):
    limit = surface.limit
    if checkpoint:
        small = Box(47, limit, 2, device).hamiltonian(surface, mass)
        model, calls = neural.fit(small)
        neural.save(model, checkpoint)
    box = Box(127, limit, 2, device)
    h = box.hamiltonian(surface, mass)
    ref = h.solve(34, 96)
    e = ref.energies.cpu().numpy()
    p0 = ref.probability()
    p300 = ref.probability(300)
    result = {
        "mass_u": mass,
        "E0_meV": float(1000 * e[0]),
        "gap_meV": float(1000 * (e[1] - e[0])),
        "first_eight_levels_meV": (1000 * e[:8]).tolist(),
        "ground": distribution(box, p0, limit),
        "thermal_300K": distribution(box, p300, limit),
        "thermal_TV_48_vs_96": 0.5
        * (ref.probability(300, 48) - p300).abs().sum().item(),
    }
    coarse = Box(95, limit, 2, device).hamiltonian(surface, mass).solve(26, 3)
    result["grid_difference_meV"] = (
        1000 * (coarse.energies[:3] - ref.energies[:3]).abs().max().item()
    )
    expanded = Box(127, 1.15 * limit, 2, device).hamiltonian(surface, mass).solve(34, 3)
    result["box_difference_meV"] = (
        1000 * (expanded.energies[:3] - ref.energies[:3]).abs().max().item()
    )
    comparison = box.hamiltonian(alt, mass).solve(34, 3)
    result["energy_only_spline_delta_E0_meV"] = (
        1000 * (comparison.energies[0] - ref.energies[0]).item()
    )
    if checkpoint:
        model = neural.restore(checkpoint, device)
        result["neural"] = dict(
            **neural.evaluate(model, h, ref),
            training_grid=47,
            seed=137,
            loss_evaluations=calls,
        )
        result["gaussian_error_meV"] = 1000 * (gaussian_energy(h) - float(e[0]))
        result["even_sine_controls"] = even_controls(h, ref)
        result["checkpoint"] = checkpoint.name
    if mass == HYDROGEN:
        # Leading three-point error scales as grid spacing squared. Halve it.
        low = sparse_levels(surface, limit, mass, 63)
        high = sparse_levels(surface, limit, mass, 127)
        result["FD_127_difference_meV"] = (1000 * (high - e[:2])).tolist()
        result["FD_extrapolated_difference_meV"] = (
            1000 * ((4 * high - low) / 3 - e[:2])
        ).tolist()
    # Probability at each grid point for plotting. No radial Jacobian.
    data = {
        "x": box.x,
        "ground": p0.cpu().numpy(),
        "thermal": p300.cpu().numpy(),
    }
    return result, data
