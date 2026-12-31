"""Experiment data formats, tree observations and train/test sampling."""

import json
from pathlib import Path

import numpy as np

from .networks import trees


def save_json(path, obj):
    def encode(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(type(value))

    Path(path).write_text(
        json.dumps(obj, indent=2, allow_nan=False, default=encode) + "\n"
    )


def load_json(path):
    return json.loads(Path(path).read_text())


def sample(rng, size, extrapolate):
    sites = rng.random((size, 4, 2))
    sites[:, 0] = [0, 0.5]
    sites[:, 1:, 0] = 0.45 + 0.55 * sites[:, 1:, 0]
    # Test networks draw all three demands outside the training interval.
    demand = np.exp(rng.uniform(np.log(2e-6), np.log(30e-6), (size, 3)))
    if extrapolate:
        demand *= rng.choice([1 / 20, 20], size=(size, 1))
    viscosity = rng.uniform(0.02, 0.08, (size, 1))
    price = rng.uniform(1000, 4000, (size, 1))
    return {"sites": sites, "demand": demand, "viscosity": viscosity, "price": price}


def junctions(data, fixture=False):
    """Return network indices and parent/child radius triples, excluding source splits."""
    if fixture:
        # The separate fixed-inlet Y uses the first two loads of each environment.
        return np.arange(len(data["radii"])), data["radii"][:, [2, 0, 1]]
    parents, masks = trees(data["demand"].shape[1])
    indices, values = [], []
    for t, parent in enumerate(parents):
        rows = np.flatnonzero(data["topology"] == t)
        for j in range(data["demand"].shape[1] + 1, len(parent) + 1):
            children = np.flatnonzero(parent == j)
            if len(children) == 2:
                cols = masks[t, [j - 1, *children]] - 1
                indices.append(rows)
                values.append(data["radii"][rows][:, cols])
    return np.concatenate(indices), np.concatenate(values)
