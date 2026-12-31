"""A rough bonding descriptor, not an electron–phonon calculation."""

import re
from collections import defaultdict
from itertools import product

import numpy as np
from scipy.ndimage import generate_binary_structure, label


def spans_all(mask, connectivity=1):
    """Is one connected component periodic in three independent directions?

    Duplicate the three leading faces at the opposite boundaries. Label local
    components with open boundaries, then join equivalent points. A nonzero
    loop displacement in that graph is a winding through the crystal.
    """
    padded = np.pad(mask, [(0, 1)] * 3, mode="wrap")
    labels, _ = label(padded, structure=generate_binary_structure(3, connectivity))
    graph = defaultdict(list)
    for axis, e in enumerate(np.eye(3, dtype=int)):
        side = np.moveaxis(labels, axis, 0)
        ids = side[0] != 0
        for a, b in np.unique(np.stack([side[0][ids], side[-1][ids]], axis=1), axis=0):
            graph[a].append((b, e))
            graph[b].append((a, -e))
    visited = {}
    for start in graph:
        if start in visited:
            continue
        stack = [start]
        visited[start] = np.zeros(3, dtype=int)
        cycles = []
        while stack:
            a = stack.pop()
            for b, e in graph[a]:
                pos = visited[a] + e
                if b not in visited:
                    visited[b] = pos
                    stack.append(b)
                elif np.any(pos != visited[b]):
                    cycles.append(pos - visited[b])
        if len(cycles) >= 3 and np.linalg.matrix_rank(cycles) == 3:
            return True
    return False


def networking(elf, connectivity=1):
    low, high = 0.0, 1.0
    for _ in range(13):
        t = (low + high) / 2
        if spans_all(elf >= t, connectivity):
            low = t
        else:
            high = t
    return low


def load_cube(path):
    with path.open() as f:
        next(f)
        next(f)
        n = int(next(f).split()[0])
        shape = [int(next(f).split()[0]) for _ in range(3)]
        for _ in range(n):
            next(f)
        elf = np.fromstring(f.read(), sep=" ").reshape(shape)
    if not (np.isfinite(elf).all() and elf.min() >= -1e-5 and elf.max() <= 1.0001):
        raise ValueError("ELF not in [0,1]")
    return n, elf


def estimate(phi, hf, hdos):
    """Published binary hydride regression applied as an exploratory index."""
    return 750 * phi * hf * np.cbrt(hdos) - 85


def raw_state(folder, read_elf=True):
    log = (folder / "pw.out").read_text()
    if "JOB DONE." not in log or "convergence NOT achieved" in log:
        raise ValueError("Incomplete SCF calculation")
    ef = float(re.findall(r"the Fermi energy is\s+([-0-9.]+)", log)[-1])
    energies, dos, proj = np.loadtxt(folder / "proj.pdos_tot").T[:3]
    hydrogen = sorted(folder.glob("proj.pdos_atm#*(H)_wfc#1(s)"))
    if not hydrogen:
        raise ValueError("No H 1s projections")
    h = np.zeros_like(dos)
    for file in hydrogen:
        e, v = np.loadtxt(file).T[:2]
        np.testing.assert_allclose(e, energies, atol=1e-6)
        h += v
    n = int(re.findall(r"number of atoms/cell\s*=\s*(\d+)", log)[-1])
    if not (energies[0] < ef - 0.2 < ef + 0.2 < energies[-1]):
        raise ValueError("Fermi window outside projection range")
    if len(hydrogen) >= n or not np.all(np.diff(energies) > 0):
        raise ValueError("Invalid projections")
    state = {
        "ef": ef,
        "energies": energies,
        "dos": dos,
        "proj": proj,
        "h": h,
        "n": n,
        "nh": len(hydrogen),
    }
    if read_elf:
        nat, elf = load_cube(folder / "elf.cube")
        if n != nat:
            raise ValueError("Inconsistent cell size")
        state["elf"] = elf
    return state


def descriptor(elf, ef, energies, dos, proj, h, n, nh, thresholds=None):
    hf = nh / n
    phi, diagonal = thresholds or (networking(elf), networking(elf, 3))

    def sample(delta):
        d, p, hval = [np.interp(ef + delta, energies, v) for v in (dos, proj, h)]
        if min(d, p, hval) <= 0:
            raise ValueError("Insufficient states near Fermi energy")
        return d, hval / d, hval / p

    density, frac, normalized = sample(0.0)
    sensitivity = [
        estimate(v, hf, sample(e)[j])
        for v, e, j in product((phi, diagonal), (-0.2, 0.0, 0.2), (1, 2))
    ]
    return {
        "atoms": n,
        "hydrogens": nh,
        "fermi_eV": ef,
        "DOS_cell_per_eV": density,
        "H_DOS_fraction": frac,
        "H_projected_fraction": normalized,
        "phi": phi,
        "phi_diagonal": diagonal,
        "index_K": estimate(phi, hf, frac),
        "sensitivity_min_K": min(sensitivity),
        "sensitivity_max_K": max(sensitivity),
    }


def electronic_state(folder):
    return descriptor(**raw_state(folder))
