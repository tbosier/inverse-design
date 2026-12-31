"""Post-run scoring. Reference solutions live here, outside the staged workers."""

from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from .data import junctions, load_json
from .networks import MIN_LENGTH, trees
from .regression import predict, series


def reference(width, drop, gravity):
    angle = brentq(
        lambda u: drop * (u - np.sin(u)) - width * (1 - np.cos(u)), 1e-5, 2 * np.pi
    )
    scale = drop / (1 - np.cos(angle))
    return angle * np.sqrt(scale / gravity)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def score_track(record, terms):
    width, drop, gravity = (record[k] for k in ("width", "drop", "gravity"))
    x, z, elapsed = (np.asarray(record[k]) for k in ("x", "z", "elapsed"))
    check(x.shape == z.shape == elapsed.shape == (102,), "Expected 100 interior nodes")
    check((x[0], x[-1], z[0], z[-1]) == (0, width, 0, drop), "Wrong endpoints")
    check(
        np.all(np.diff(x) > 0) and np.all(z[1:] > 0) and gravity == 9.81,
        "Invalid track",
    )
    speed = np.sqrt(2 * gravity * z)
    lengths = np.hypot(np.diff(x), np.diff(z))
    dt = lengths / ((speed[1:] + speed[:-1]) / 2)
    actual = float(np.sum(dt))
    check(
        np.allclose(elapsed, np.r_[0, np.cumsum(dt)], atol=1e-11, rtol=1e-11)
        and abs(actual - record["seconds"]) < 1e-10,
        "Transit time mismatch",
    )
    optimum = reference(width, drop, gravity)

    # Fit only phase extent and scale to a new endpoint. Use no interior nodes here.
    def mismatch(u):
        return series(terms[0], u) * drop - series(terms[1], u) * width

    grid = np.linspace(0.01, 12, 600)
    m = mismatch(grid)
    roots = np.flatnonzero(m[1:] * m[:-1] <= 0)
    shape_error = None
    if len(roots):
        i = roots[0]
        phase = brentq(lambda u: mismatch(np.array([u]))[0], grid[i], grid[i + 1])
        u = phase * elapsed / actual
        fitted = np.column_stack([series(eq, u) for eq in terms])
        if fitted[-1, 0] > 0:
            fitted *= width / fitted[-1, 0]
            shape_error = float(
                np.max(np.linalg.norm(fitted - np.c_[x, z], axis=1))
                / np.hypot(width, drop)
            )
    fraction = actual / optimum - 1
    return {
        "width": width,
        "drop": drop,
        "kind": record["kind"],
        "seconds": actual,
        "optimum": optimum,
        "initial": record["initial"],
        "relative_gap": fraction,
        "shape_error": shape_error,
        "evaluations": record["evaluations"],
        "converged": record["converged"],
        "passed": bool(
            record["converged"]
            and -1e-10 <= fraction <= 0.001
            and shape_error is not None
            and shape_error < 0.001
        ),
    }


def balance_exponent(triples):
    """Independent estimate from the zero of the mean conservation residual."""
    if not len(triples):
        return None
    ratios = triples[:, 1:] / triples[:, :1]
    check(np.all(ratios < 1), "A child is at least as wide as its parent")
    return brentq(lambda k: (ratios**k).sum(axis=1).mean() - 1, 0, 100)


def geometry_bound(sites, unit, relaxed):
    """Bound the cost from below over every tree and all junction positions.

    For an edge vector v and unit price w, f·v <= w|v| whenever |f| <= w.
    Summing those linear forms and minimizing over the junction box gives a
    lower bound even if the chosen forces do not balance perfectly.
    """
    parents, masks = trees(3)
    active = masks > 0
    prices = unit[:, masks - 1] * active
    eye = np.eye(6)
    incidence = (eye[1:] - eye[parents]) * active[..., None]
    fixed = incidence[..., :4] @ sites[:, None]
    free = incidence[..., 4:]

    def bound(force):
        ratios = np.linalg.norm(force, axis=-1) / np.where(active, prices, 1)
        scale = np.maximum(1, ratios.max(axis=-1))
        force = force * active[..., None] / scale[..., None, None]
        residual = free.swapaxes(1, 2) @ force
        return np.sum(fixed * force, axis=(-2, -1)) + np.minimum(residual, 0).sum(
            axis=(-2, -1)
        )

    # Project length gradients onto forces that balance at free junctions.
    vectors = fixed + free @ relaxed
    lengths = np.sqrt((vectors**2).sum(axis=-1) + 1e-8)
    gradient = (prices / lengths)[..., None] * vectors
    balanced = (np.eye(5) - free @ np.linalg.pinv(free)) @ gradient
    # A second feasible choice routes the direct-pipe forces up each tree.
    rays = sites[:, 1:] - sites[:, :1]
    direct = rays * (unit[:, [0, 1, 3]] / np.linalg.norm(rays, axis=-1))[..., None]
    routes = (masks[..., None] >> np.arange(3)) & 1
    routed = routes @ direct[:, None]
    return np.maximum(bound(balanced), bound(routed)).min(axis=1)


def network_score(data, n, p, sample_count):
    """Rebuild edge flows from the leaves and recompute costs via pressure drops."""
    demand, radii = data["demand"], data["radii"]
    sites, coords = data["sites"], data["positions"]
    mu, price = data["viscosity"], data["price"]
    topology = data["topology"]
    parents, masks = trees(3)
    check(
        demand.shape == (sample_count, 3)
        and radii.shape == (sample_count, 7)
        and sites.shape == (sample_count, 4, 2)
        and coords.shape == (sample_count, 2, 2)
        and topology.shape == (sample_count,),
        "Unexpected network data shape",
    )
    check(
        np.all((topology >= 0) & (topology < len(parents)))
        and np.all((sites >= 0) & (sites <= 1))
        and np.all((coords >= 0) & (coords <= 1)),
        "Invalid topology or coordinates",
    )
    check(
        np.all((radii > 1e-7) & (radii < 0.3))
        and np.all(demand > 0)
        and np.all(mu > 0)
        and np.all(price > 0),
        "Invalid pipe input",
    )
    # Derive the seven subset flows independently of the optimizer's incidence matrix.
    a, b, c = demand.T
    flows = np.column_stack([a, b, a + b, c, a + c, b + c, a + b + c])
    optimum = (4 * n * mu * flows**2 / (price * np.pi**2)) ** (1 / (n + 2))
    sizing_error = float(np.max(np.abs(radii / optimum - 1)))

    def cost(q, r, lengths):
        pressure = (8 * mu * lengths * q) / (np.pi * r**n)
        return np.sum(pressure * q + price * (np.pi * r**2 * lengths), axis=1)

    direct = cost(
        demand, radii[:, [0, 1, 3]], np.linalg.norm(sites[:, 1:] - sites[:, :1], axis=2)
    )
    nodes = np.concatenate([sites, coords], axis=1)
    src = parents[topology]
    active = src >= 0
    indices = np.maximum(0, masks[topology] - 1)
    q = np.take_along_axis(flows, indices, axis=1) * active
    r = np.take_along_axis(radii, indices, axis=1)
    parent_xy = nodes[np.arange(sample_count)[:, None], src]
    length = np.linalg.norm(nodes[:, 1:] - parent_xy, axis=2) * active
    check(np.all(length[active] >= MIN_LENGTH), "Pipe below the length limit")
    actual = cost(q, r, length)
    unit = 8 * mu * flows**2 / (np.pi * optimum**n) + price * np.pi * optimum**2
    lower = geometry_bound(sites, unit, data["relaxed"])
    check(np.all((lower > 0) & (actual >= lower * (1 - 1e-10))), "Invalid cost bound")
    gap_bound = np.maximum(0, actual / lower - 1)
    for key, expected in [("direct", direct), ("cost", actual)]:
        check(
            np.allclose(expected, data[key], rtol=1e-10, atol=1e-15),
            f"Incorrect {key} costs",
        )
    delta = 1 - actual / direct
    residual = np.max(np.abs(q[:, :3] - demand))
    max_law = 0.0
    count = 0
    for j in (0, 4, 5):
        rows = np.ones(sample_count, dtype=bool) if j == 0 else active[:, j - 1]
        children = src[rows] == j
        incoming = demand[rows].sum(axis=1) if j == 0 else q[rows, j - 1]
        outgoing = np.sum(q[rows] * children, axis=1)
        residual = max(residual, np.max(np.abs(incoming - outgoing), initial=0))
        if j and rows.any():
            check(np.all(children.sum(axis=1) >= 2), "Unbranched internal node")
            count += int(rows.sum())
            if p is not None:
                ratios = r[rows] / r[rows, j - 1 : j]
                max_law = max(
                    max_law, np.max(abs(np.sum(ratios**p * children, axis=1) - 1))
                )
    free = junctions(data)[1]
    fixture = junctions(data, fixture=True)[1]
    fixture_power = balance_exponent(fixture)
    free_power = balance_exponent(free)
    fixture_error = None
    if p is not None:
        fixture_error = float(
            np.max(abs(np.sum((fixture[:, 1:] / fixture[:, :1]) ** p, axis=1) - 1))
        )
    counts = np.bincount(topology, minlength=len(parents))
    valid = bool(residual < 1e-14 and sizing_error < 1e-5 and delta.min() >= -1e-10)
    return {
        "networks": sample_count,
        "branched": sample_count - int(counts[0]),
        "junctions": count,
        "bifurcations": len(free),
        "free_power": free_power,
        "fixture_power": fixture_power,
        "counts": counts.tolist(),
        "median_saving": float(np.median(delta)),
        "median_gap_bound": float(np.median(gap_bound)),
        "p95_gap_bound": float(np.quantile(gap_bound, 0.95)),
        "max_gap_bound": float(gap_bound.max()),
        "mean_saving": float(np.mean(delta)),
        "worst_saving": float(delta.min()),
        "flow_error": float(residual),
        "radius_error": sizing_error,
        "law_error": float(max_law) if count and p is not None else None,
        "fixture_error": fixture_error,
        "valid_designs": valid,
        "passed": bool(
            valid
            and p is not None
            and abs(fixture_power - p) < 1e-4
            and (free_power is None or abs(free_power - p) < 1e-4)
            and max_law < 1e-4
            and fixture_error < 1e-4
        ),
    }


def is_sum_power(fit):
    model = fit["model"]
    return (
        model["x"] == model["y"] == "power"
        and model["a"] == 1
        and model["b"] == -1
        and model["kx"] == model["ky"] == fit["exponent"]
        and fit["exponent"] is not None
    )


def verify(root):
    root = Path(root)
    files, frozen = root / "data", root / "frozen"
    cfg = load_json(root / "protocol.json")
    baseline = load_json(frozen / "junction.json")
    negative = load_json(files / "shuffled.json")
    p = baseline["exponent"]
    with np.load(files / "training.npz") as raw:
        training = network_score(raw, 4, p, cfg["train_size"])
        lo, hi = raw["demand"].min(), raw["demand"].max()
    with np.load(files / "unseen.npz") as raw:
        check(
            np.all((raw["demand"] < lo) | (raw["demand"] > hi)),
            "Overlapping demand ranges",
        )
        unseen = network_score(raw, 4, p, cfg["test_size"])
    geometry = (
        training["median_saving"] > 0
        and unseen["median_saving"] > 0
        and training["valid_designs"]
        and unseen["valid_designs"]
    )
    radius = (
        is_sum_power(baseline)
        and 2.99 <= p <= 3.01
        and negative["exponent"] is None
        and unseen["bifurcations"] > 0
        and training["passed"]
        and unseen["passed"]
    )

    relation = load_json(frozen / "change.json")
    check(
        np.allclose(
            predict(relation["model"], cfg["challenges"]),
            relation["forecasts"],
            rtol=1e-12,
            atol=1e-12,
        ),
        "Forecasts disagree with frozen model",
    )
    panels = {}
    for stage, key, name in [
        ("fit", "calibration", "calibration"),
        ("test", "challenges", "challenge"),
    ]:
        results = load_json(files / f"{name}.json")
        panel = []
        for i, (n, fit) in enumerate(zip(cfg[key], results, strict=True)):
            observed = fit["exponent"]
            forecast = relation["forecasts"][i] if stage == "test" else observed
            with np.load(files / f"{stage}-{i}.npz") as raw:
                stats = network_score(raw, n, forecast, cfg["per_setting"])
            expected = (n + 2) / 2
            ok = (
                is_sum_power(fit)
                and stats["passed"]
                and abs(observed - stats["fixture_power"]) < 1e-4
                and abs(observed - expected) <= 0.01
                and abs(forecast - expected) <= 0.01
                and abs(forecast - observed) <= 0.01
            )
            panel.append(
                {
                    "n": n,
                    "observed": observed,
                    "forecast": forecast,
                    "expected": expected,
                    "stats": stats,
                    "passed": bool(ok),
                }
            )
        panels[key] = panel

    path = load_json(frozen / "path.json")
    cases = load_json(files / "tracks.json")
    check(
        len(cases) == cfg["endpoints"] + 3
        and [t["kind"] for t in cases[:3]] == ["line", "sag", "ripple"]
        and all(t["width"] == t["drop"] == 10 for t in cases[:3]),
        "Missing reference runs",
    )
    tracks = [score_track(t, path["terms"]) for t in cases]
    recovered = path["terms"] == [{"u": 1, "sin": -1}, {"1": 1, "cos": -1}]
    tests = {
        "geometry": geometry,
        "junction_law": radius,
        "transfer": all(row["passed"] for panel in panels.values() for row in panel),
        "travel_time": all(
            -1e-10 <= t["relative_gap"] <= 0.001 and t["converged"] for t in tracks
        ),
        "parametrization": recovered and all(t["passed"] for t in tracks),
    }
    total = (
        training["networks"]
        + unseen["networks"]
        + sum(row["stats"]["networks"] for rows in panels.values() for row in rows)
    )
    return dict(
        passed=all(tests.values()),
        tests=tests,
        networks=total,
        training=training,
        unseen=unseen,
        exponent=p,
        shuffled_exponent=negative["exponent"],
        change=relation["model"],
        path=path,
        tracks=tracks,
        **panels,
    )
