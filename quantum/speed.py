"""Time exact filtering and simulated optimization on the saved 300 K search."""

import argparse
import csv
import gzip
import json
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .materials import PRESSURES, reduced
from .optimizer import optimize

DATA = Path(__file__).resolve().parent / "search_results"


def ising(gain, cost, k, penalty=2.0):
    """Maximize gain @ b - b @ cost @ b / 2 - penalty * (sum(b)-k)**2."""
    n = len(gain)
    if not 1 <= k <= n or not np.allclose(cost, cost.T) or np.any(np.diag(cost)):
        raise ValueError("Bad cardinality or coupling matrix")
    coupling = -0.25 * cost - penalty / 2
    np.fill_diagonal(coupling, 0.0)
    field = gain / 2 - cost.sum(axis=1) / 4 - penalty * (n - 2 * k) / 2
    return coupling, field


@torch.no_grad()
def ballistic(j, h, seed, *, trials=256, steps=200, dt=0.5):
    """Batched ballistic simulated bifurcation with inelastic walls and a linear ramp."""
    generator = torch.Generator(device=j.device).manual_seed(seed)

    def initial():
        return torch.empty((trials, len(h)), device=j.device, dtype=j.dtype).uniform_(
            -0.1, 0.1, generator=generator
        )

    x, y = initial(), initial()
    coupling = 0.5 / torch.linalg.vector_norm(j, dim=1).mean().clamp_min(1e-8)
    dj = j * (coupling * dt)
    dh = h * (coupling * dt)
    for step in range(steps):
        y.add_(x, alpha=dt * ((step + 1) / steps - 1))
        y.addmm_(x, dj).add_(dh)
        x.add_(y, alpha=dt)
        y.masked_fill_(x.abs() > 1, 0.0)
        x.clamp_(-1, 1)
    return x


def objective(bits, gain, cost):
    return bits @ gain - 0.5 * ((bits @ cost) * bits).sum(axis=1)


def timed(fn, repeats):
    """Warm once. Each GPU callable returns a host result, synchronizing its work."""
    fn(0)
    times = []
    rows = []
    for i in range(repeats):
        start = perf_counter()
        result = fn(2027 + i)
        times.append(1000 * (perf_counter() - start))
        rows.append(result)
    return {
        "repeats": repeats,
        "median_ms": float(np.median(times)),
        "minimum_ms": float(min(times)),
        "maximum_ms": float(max(times)),
    }, rows


def coupled(gain, cost, k, device, repeats):
    n = len(gain)
    # The tiny exact problem can reuse the same feasible subsets across repeats.
    combos = list(combinations(range(n), k))
    bits = np.zeros((len(combos), n))
    bits[np.arange(len(combos))[:, None], np.array(combos)] = 1

    def exhaustive(_):
        return float(objective(bits, gain, cost).max())

    exact, results = timed(exhaustive, repeats)
    best = results[0]
    j, h = ising(gain, cost, k)

    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float64, device=device)

    j, h, g, c = map(tensor, (j, h, gain, cost))

    def attempt(seed):
        positions = ballistic(j, h, seed)
        valid = (positions > 0).sum(dim=1) == k
        # Enforce exactly k choices using only oscillator positions. This
        # projection is identical to sign decoding for already valid samples.
        idx = positions.topk(k, dim=1).indices
        samples = torch.zeros_like(positions).scatter_(1, idx, 1.0)
        values = objective(samples, g, c)
        return torch.stack([valid.double().mean(), values.max()]).cpu().tolist()

    sb, runs = timed(attempt, repeats)
    good = [x for _, x in runs if np.isfinite(x)]
    if good and max(good) > best + 1e-10:
        raise ArithmeticError("Exceeded the exhaustive optimum")
    return {
        "select": k,
        "feasible_subsets": len(combos),
        "exact_cpu": exact,
        "exact_value": best,
        "ballistic_gpu": sb,
        "trials_per_batch": 256,
        "steps": 200,
        "raw_sign_feasible_fraction": float(np.mean([f for f, _ in runs])),
        "batches_after_projection": len(good),
        "median_objective_after_projection": float(np.median(good)),
        "batches_matching_exact": sum(abs(v - best) < 1e-10 for v in good),
    }


def run(repeats):
    if not torch.cuda.is_available():
        raise RuntimeError("This comparison requires CUDA")
    torch.set_num_threads(1)
    with gzip.open(DATA / "generated.csv.gz", "rt") as stream:
        rows = list(csv.DictReader(stream))
    t = np.array([float(r["predicted_K"]) for r in rows])
    p = np.array([float(r["GPa"]) for r in rows])
    ok = np.array([r["supported"] == "True" for r in rows])
    if t.min() < 0 or t.max() >= 500 or not np.isin(p, PRESSURES).all():
        raise ValueError(
            "The ranking key is for the archived pressure and temperature range only"
        )
    # A difference of one pressure-grid index always beats any temperature tie-break.
    gain = (len(PRESSURES) - np.searchsorted(PRESSURES, p) + t / 500) / (
        len(PRESSURES) + 1
    )
    accepted = np.flatnonzero(ok & (t >= 300))
    if len(accepted) != 20:
        raise ValueError("Expected the archived 20 qualifying pairs")

    def cpu(_):
        return int(np.argmax(np.where(ok & (t >= 300), gain, -np.inf)))

    mask, tc, values = (torch.as_tensor(z, device="cuda") for z in (ok, t, gain))

    def gpu(_):
        return torch.where(mask & (tc >= 300), values, -torch.inf).argmax().item()

    def simulation(seed):
        return optimize(p, t, ok, device="cuda", seed=seed, trials=32)["winners"]

    cpu_time, answers = timed(cpu, repeats)
    gpu_time, indices = timed(gpu, repeats)
    sim, samples = timed(simulation, repeats)
    best = answers[0]
    if any(x != best for x in indices) or best != min(
        accepted, key=lambda i: (p[i], -t[i])
    ):
        raise ArithmeticError("Ranking disagreement")
    report = {
        "device": torch.cuda.get_device_name(0),
        "precomputed_pairs": len(rows),
        "raw_matches": len(accepted),
        "winner": rows[best]["formula"],
        "cpu_lookup": cpu_time,
        "cuda_lookup": gpu_time,
        "quantum_simulation_32_trials": sim,
        "quantum_exact_fraction": float(np.mean(np.array(samples) == best)),
        "quantum_batches_matching_exact": sum(best in row for row in samples),
    }
    sub = gain[accepted]
    report["one_choice"] = coupled(
        sub, np.zeros((len(sub), len(sub))), 1, "cuda", repeats
    )
    # Diagnostic only. Diversify the shortlist by penalizing pairs from the same family.
    labels = [
        tuple(e for e, _ in reduced(rows[i]["formula"]) if e != "H") for i in accepted
    ]
    cost = np.array([[0.25 * float(a == b) for a in labels] for b in labels])
    np.fill_diagonal(cost, 0.0)
    report["shortlist"] = coupled(t[accepted] / 500, cost, 5, "cuda", repeats)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--repeats", type=int, default=15)
    cli.add_argument("--out", type=Path, default=Path("runs/speed.json"))
    args = cli.parse_args()
    doc = json.dumps(run(args.repeats), indent=2, allow_nan=False)
    print(doc)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(doc + "\n")
