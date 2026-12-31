"""Batched, ideal state-vector simulation of threshold-based quantum optimization."""

from math import ceil, sqrt

import numpy as np
import torch


def grover_step(amplitudes, signs):
    """Real phase oracle followed by reflection around the uniform state."""
    flipped = amplitudes * signs
    return 2 * flipped.mean(dim=-1, keepdim=True) - flipped


def schedule(size, trials, rng):
    """Randomized Grover depths without knowledge of how many entries improve."""
    m = 1.0
    cap = ceil(sqrt(size))
    windows = []
    while m < cap:
        windows.append(ceil(m))
        m *= 1.32
    windows.extend([cap] * 12)
    return np.stack([rng.integers(window, size=trials) for window in windows])


@torch.no_grad()
def optimize(
    pressure,
    temperature,
    allowed,
    *,
    target=300.0,
    cap=None,
    trials=32,
    seed=137,
    device="cpu",
):
    """Minimize pressure above a temperature floor or maximize Tc below a pressure cap.

    Use strict improvement for each independent trajectory. The phase oracle
    reads a precomputed table. No exact minimum or count of matches is provided.
    """
    p, t, ok = (
        np.asarray(pressure, float),
        np.asarray(temperature, float),
        np.asarray(allowed, bool),
    )
    if (
        p.ndim != 1
        or p.size == 0
        or p.shape != t.shape
        or p.shape != ok.shape
        or not np.all(np.isfinite(p))
        or not np.all(np.isfinite(t))
        or trials < 1
    ):
        raise ValueError(
            "Expected equal nonempty finite columns and positive trial count"
        )
    if cap is not None:
        feasible = ok & (p <= cap)
        primary, secondary = -t, p
    else:
        feasible = ok & (t >= target)
        primary, secondary = p, -t
    size = 1 << (len(p) - 1).bit_length()

    def pack(a, fill):
        return torch.as_tensor(
            np.pad(a, (0, size - len(a)), constant_values=fill), device=device
        )

    valid = pack(feasible, False)
    a, b = pack(primary, np.inf), pack(secondary, np.inf)
    best_a = torch.full((trials, 1), torch.inf, dtype=torch.float64, device=device)
    best_b = best_a.clone()
    winner = torch.full((trials, 1), -1, dtype=torch.int64, device=device)
    rng = np.random.default_rng(seed)
    depths = schedule(size, trials, rng)
    coins = torch.as_tensor(rng.random(depths.shape + (1,)), device=device)
    initial = torch.full(
        (trials, size), 1 / sqrt(size), dtype=torch.float64, device=device
    )
    error = torch.zeros((), dtype=initial.dtype, device=device)
    for i, rounds in enumerate(depths):
        # Strict lexicographic improvement also handles objective ties.
        marked = valid & ((a < best_a) | ((a == best_a) & (b < best_b)))
        signs = torch.where(marked, -1.0, 1.0).to(initial.dtype)
        psi = initial
        active = torch.as_tensor(rounds[:, None], device=device)
        for j in range(int(rounds.max())):
            psi = torch.where(active > j, grover_step(psi, signs), psi)
        cdf = psi.square().cumsum(dim=1)
        norms = cdf[:, -1:]
        error = torch.maximum(error, (norms - 1.0).abs().amax())
        idx = torch.searchsorted(cdf, coins[i] * norms, right=True).clamp_max(size - 1)
        accept = marked.gather(1, idx)
        winner = torch.where(accept, idx, winner)
        best_a = torch.where(accept, a[idx], best_a)
        best_b = torch.where(accept, b[idx], best_b)
    return {
        "index_qubits": size.bit_length() - 1,
        "amplitudes": size,
        "trials": trials,
        "seed": seed,
        "rounds": len(depths),
        "median_phase_calls": float(np.median(depths.sum(0))),
        "max_norm_error": error.item(),
        "winners": winner.flatten().cpu().tolist(),
    }


def audit(result, pressure, temperature, allowed, *, target=300.0, cap=None):
    """Classical reference evaluated only after the simulation. Accept all ties."""
    eligible = [
        i
        for i, (p, t, ok) in enumerate(zip(pressure, temperature, allowed, strict=True))
        if ok and (p <= cap if cap is not None else t >= target)
    ]

    def key(i):
        return (
            (-temperature[i], pressure[i])
            if cap is not None
            else (pressure[i], -temperature[i])
        )

    if eligible:
        optimum = min(map(key, eligible))
        tied = [i for i in eligible if key(i) == optimum]
    else:
        tied = []
    eligible_set = set(eligible)
    if any(i != -1 and i not in eligible_set for i in result["winners"]):
        raise ArithmeticError("Accepted an infeasible or padded entry")
    success = sum(i in tied for i in result["winners"])
    if result["max_norm_error"] > 1e-8:
        raise ArithmeticError("State norm drift")
    return {
        "eligible": len(eligible),
        "optimal_indices": tied,
        "optimum_hits": success if tied else None,
        "without_candidate": result["winners"].count(-1),
    }
