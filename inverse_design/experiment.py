"""Run a pre-split experiment, saving predictions before generating test observations."""

import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import scipy

from .data import junctions, sample, save_json
from .isolation import worker
from .networks import loads
from .physics import make_pipe_oracle, transit
from .regression import predict
from .tracks import mesh


def pipe_case(search, cost, rng, size, setting, path, *, extrapolate=False):
    inputs = sample(rng, size, extrapolate)
    flows = loads(inputs["demand"])

    def oracle(radii):
        return cost(radii, flows, inputs["viscosity"], inputs["price"], float(setting))

    outputs = search(
        "pipes",
        oracle,
        demand=inputs["demand"],
        sites=inputs["sites"],
        seed=int(rng.integers(2**32)),
    )
    data = dict(**inputs, **outputs)
    np.savez_compressed(path, **data)
    return data


def fit_case(fit, data, *, fixture=False, shuffle=None):
    ids, triples = junctions(data, fixture)
    training = ids < int(len(data["radii"]) * 0.8)
    parts = [triples[training], triples[~training]]
    if shuffle is not None:
        for part in parts:
            shuffle.shuffle(part[:, 0])
    return fit("junction", training=parts[0], validation=parts[1])


def track_case(search, width, drop, kind):
    gravity = 9.81
    x = mesh(width)

    def evaluate(q):
        return transit(x, np.r_[0, q, np.sqrt(drop)], gravity)

    record = search("track", lambda q: evaluate(q)[:2], x=x, drop=drop, kind=kind)
    q = record.pop("roots")
    elapsed = evaluate(q)[2]
    return dict(
        width=width,
        drop=drop,
        kind=kind,
        gravity=gravity,
        x=x,
        z=np.r_[0, q * q, drop],
        elapsed=elapsed,
        **record,
    )


def execute(out, *, seed=1696, quick=False, backend="numpy", portable=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(
            f"Choose an empty output directory. {out} already contains files."
        )
    files = out / "data"
    frozen = out / "frozen"
    files.mkdir()
    frozen.mkdir()
    started = time.perf_counter()
    sizes = (96, 48, 40, 3) if quick else (2048, 512, 256, 12)
    train_size, test_size, per_setting, endpoint_count = sizes
    seeds = np.random.SeedSequence(seed).spawn(7)
    control, train, test, labels, calibration, holdout, tracks = map(
        np.random.default_rng, seeds
    )
    cost, device = make_pipe_oracle(backend)
    environments = np.arange(2.0, 8.0) + labels.random(6)
    challenges = np.r_[
        np.arange(2.0, 9.0), np.arange(2.0, 8.0, 2.0) + 2 * labels.random(3)
    ]
    config = {
        "seed": seed,
        "quick": quick,
        "backend": device,
        "python": sys.version.split()[0],
        "platform": platform.system(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "jax": version("jax") if backend != "numpy" else None,
        "train_size": train_size,
        "test_size": test_size,
        "per_setting": per_setting,
        "endpoints": endpoint_count,
        "calibration": environments,
        "challenges": challenges,
    }
    print(f"Pipe oracle on {device}", flush=True)
    with (
        worker("search", portable) as (search, boundary),
        worker("regression", portable) as (fit, other),
    ):
        config["isolation"] = [boundary, other]
        save_json(out / "protocol.json", config)
        print(f"Optimizing {train_size:,} free networks", flush=True)
        main = pipe_case(search, cost, train, train_size, 4, files / "training.npz")
        baseline = fit_case(fit, main)
        save_json(frozen / "junction.json", baseline)
        negative = fit_case(fit, main, shuffle=control)
        save_json(files / "shuffled.json", negative)
        pipe_case(
            search, cost, test, test_size, 4, files / "unseen.npz", extrapolate=True
        )
        print(
            f"Fitted exponent {baseline['exponent']} · measuring six undisclosed environments",
            flush=True,
        )

        measurements = []
        for i, setting in enumerate(environments):
            data = pipe_case(
                search, cost, calibration, per_setting, setting, files / f"fit-{i}.npz"
            )
            measurements.append(fit_case(fit, data, fixture=True))
        save_json(files / "calibration.json", measurements)
        if any(m["exponent"] is None for m in measurements):
            raise ValueError(
                "No common power fit in calibration. Inspect data/calibration.json."
            )
        # Only this step is given the calibration settings, paired with empirical fits.
        relation = fit(
            "change",
            settings=environments,
            responses=np.array([m["exponent"] for m in measurements]),
        )
        forecasts = predict(relation["model"], challenges)
        save_json(frozen / "change.json", dict(**relation, forecasts=forecasts))
        print(
            "Forecasts saved. Running seven integer and three random challenges",
            flush=True,
        )
        observed = []
        for i, setting in enumerate(challenges):
            data = pipe_case(
                search,
                cost,
                holdout,
                per_setting,
                setting,
                files / f"test-{i}.npz",
                extrapolate=True,
            )
            observed.append(fit_case(fit, data, fixture=True))
        save_json(files / "challenge.json", observed)

        print("Optimizing 100 control points and fitting a trajectory", flush=True)
        primary = track_case(search, 10.0, 10.0, "line")
        path = fit(
            "path", elapsed=primary["elapsed"], xy=np.c_[primary["x"], primary["z"]]
        )
        save_json(frozen / "path.json", path)
        cases = [primary]
        cases.extend(track_case(search, 10.0, 10.0, kind) for kind in ("sag", "ripple"))
        for i in range(endpoint_count):
            width = float(tracks.uniform(3, 20))
            drop = float(width * tracks.uniform(0.18, 2.2))
            cases.append(
                track_case(search, width, drop, ("line", "sag", "ripple")[i % 3])
            )
        save_json(files / "tracks.json", cases)
    duration = time.perf_counter() - started
    save_json(out / "runtime.json", {"seconds": duration})
    print(f"Search and regression finished in {duration:.1f} s", flush=True)
