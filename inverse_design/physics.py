"""Simulator side. This file stays in the host process."""

import numpy as np


def unit_cost(radius, flow, viscosity, price, power, xp=np):
    pump = (8 / np.pi) * viscosity * flow**2 / radius**power
    material = price * np.pi * radius**2
    return pump + material


def make_pipe_oracle(backend):
    if backend == "numpy":
        return unit_cost, "NumPy CPU"
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    device = jax.devices("gpu" if backend == "gpu" else None)[0]
    compiled = jax.jit(lambda *args: unit_cost(*args, xp=jnp))

    def cost(*args):
        with jax.default_device(device):
            return np.asarray(compiled(*args))

    return cost, f"JAX {device.device_kind}"


def transit(x, root_drop, gravity):
    """Integrate each straight segment exactly using the two endpoint speeds.

    root_drop is sqrt(vertical drop from rest). Return the time, derivatives
    with respect to free coordinates, and the elapsed time at every node.
    """
    dz = np.diff(root_drop**2)
    length = np.hypot(np.diff(x), dz)
    sums = root_drop[1:] + root_drop[:-1]
    dt = np.sqrt(2 / gravity) * length / sums
    slope = dt * dz / length**2
    slowdown = dt / sums
    grad = 2 * root_drop[1:-1] * (slope[:-1] - slope[1:]) - slowdown[:-1] - slowdown[1:]
    return dt.sum(), grad, np.r_[0, np.cumsum(dt)]
