"""Small directed trees. Subsets are integer bit masks of downstream loads."""

from functools import cache
from itertools import combinations

import numpy as np

from .engine import bracket_batch, evolve, refine

MIN_LENGTH = 5e-4


def loads(demand):
    """Each possible pipe serves a nonempty subset of terminals."""
    masks = np.arange(1, 2 ** demand.shape[1])[:, None]
    return demand @ ((masks >> np.arange(demand.shape[1])) & 1).T


@cache
def trees(terminals):
    """Enumerate rooted trees, allowing any arity >=2 and multiple source outlets.

    Node 0 is the source. Leaves 1..terminals precede junctions. Each row
    stores the parent and downstream mask for nodes 1..2*terminals-1.
    Unused entries have parent -1 and mask 0.
    """
    if not 2 <= terminals <= 4:
        raise ValueError("Exact enumeration supports two to four terminals")
    leaves = tuple(1 << j for j in range(terminals))
    found = set()

    def merge(roots, links):
        tree = tuple(sorted(links + [(node, 0) for node in roots]))
        found.add(tree)
        for size in range(2, len(roots) + 1):
            for children in combinations(roots, size):
                parent = sum(children)
                rest = [r for r in roots if r not in children]
                merge(rest + [parent], links + [(r, parent) for r in children])

    merge(list(leaves), [])
    masks, parents = [], []
    for tree in sorted(found, key=lambda t: (len(t), t)):
        links = dict(tree)
        order = list(leaves) + sorted(set(links) - set(leaves))
        padding = 2 * terminals - 1 - len(tree)
        masks.append(order + [0] * padding)
        parents.append([[0, *order].index(links[m]) for m in order] + [-1] * padding)
    return np.array(parents), np.array(masks)


def separate(pos, fixed, free, active):
    """Repair short edges instead of dropping an otherwise good layout.

    Each incident junction can move. A fixed end transfers the full correction
    to its neighbor. A little slack prevents rounding across the cutoff.
    """
    mobile = np.maximum(1, np.abs(free).sum(axis=-1))
    for _ in range(16):
        vec = fixed + free @ pos
        lengths = np.linalg.norm(vec, axis=-1)
        short = (lengths < MIN_LENGTH) & active
        if not short.any():
            break
        direction = vec / np.maximum(lengths[..., None], 1e-15)
        direction[lengths == 0] = [1, 0]
        amount = np.where(short, (1.02 * MIN_LENGTH - lengths) / mobile, 0)
        correction = free.swapaxes(1, 2) @ (direction * amount[..., None])
        pos = np.clip(pos + correction, 0, 1)
    return pos


def polish_positions(pos, fixed, free, weights):
    """Sharpen independent layouts by iteratively reweighted least squares.

    A common line search over a batch can leave some layouts poorly resolved.
    Each iteration solves the local quadratic upper bound on weighted length
    with a separate tiny linear system for every layout.
    """
    active = weights > 0
    mobile = (active[..., None] & (free != 0)).any(axis=1)
    keep = (~mobile)[:, :, None] * np.eye(pos.shape[1])
    for _ in range(80):
        vec = fixed + free @ pos
        length = np.sqrt(np.sum(vec**2, axis=-1) + 1e-8)
        adjoint = (free * (weights / length)[..., None]).swapaxes(1, 2)
        pos = np.linalg.solve(adjoint @ free + keep, -(adjoint @ fixed))
    return np.clip(pos, 0, 1)


def geometry(sites, weights, parents, rng, generations):
    """Optimize all junction positions for a block of candidate trees.

    sites contains fixed source and terminal positions in the unit square.
    Geometry determines branch angles. The smoothed norm is used only for
    gradients. Candidate selection uses actual Euclidean lengths.
    """
    n, layouts, edges = weights.shape
    junctions = edges + 1 - sites.shape[1]
    shape = (n * layouts, junctions, 2)
    eye = np.eye(edges + 1)
    delta = eye[1:] - eye[np.maximum(parents, 0)]
    fixed = (delta[None, ..., : sites.shape[1]] @ sites[:, None]).reshape(
        n * layouts, edges, 2
    )
    free = np.tile(delta[..., sites.shape[1] :], (n, 1, 1))
    scaled = (weights / weights.max(axis=-1, keepdims=True)).reshape(n * layouts, edges)
    center = np.repeat(sites.mean(axis=1), layouts, axis=0)
    start = np.tile(center, (1, junctions))

    def population(points):
        pos = points.reshape(shape[0], -1, junctions, 2)
        vec = fixed[:, None] + free[:, None] @ pos
        lengths = np.sqrt(np.sum(vec**2, axis=-1))
        return np.sum(lengths * scaled[:, None], axis=-1)

    def loss(flat):
        vec = fixed + free @ flat.reshape(shape)
        length = np.sqrt(np.sum(vec**2, axis=-1) + 1e-8)
        grad = free.swapaxes(1, 2) @ (vec * (scaled / length)[..., None])
        return np.sum(length * scaled), grad.ravel()

    guess, scores = evolve(population, start, rng, generations)
    local = refine(loss, guess.ravel(), 0, 1, gradient=True, iterations=120)
    better = population(local.x.reshape(shape[0], 1, -1))[:, 0] <= scores
    pos = np.where(better[:, None, None], local.x.reshape(shape), guess.reshape(shape))
    relaxed = polish_positions(pos, fixed, free, scaled)
    pos = separate(relaxed, fixed, free, scaled > 0)
    vectors = fixed + free @ pos
    lengths = np.linalg.norm(vectors, axis=-1).reshape(weights.shape)
    exact = np.sum(lengths * weights, axis=-1)
    # Exclude near-zero branches so measurements describe distinct junctions.
    collapsed = np.any((lengths < MIN_LENGTH) & (parents >= 0), axis=-1)
    exact[:, 1:] = np.where(collapsed[:, 1:], np.inf, exact[:, 1:])
    winners = np.argmin(exact, axis=1)
    rows = np.arange(n)
    return {
        "relaxed": relaxed.reshape(n, layouts, junctions, 2),
        "topology": winners,
        "positions": pos.reshape(n, layouts, junctions, 2)[rows, winners],
        "cost": exact[rows, winners],
        "direct": exact[:, 0],
    }


def optimize_network(oracle, sites, demand, seed, generations=6):
    """Size the pipes by querying unit-length costs, then search over connectivity."""
    rng = np.random.default_rng(seed)
    parents, masks = trees(demand.shape[1])
    shape = loads(demand).shape
    log_r, cost = bracket_batch(
        lambda z: oracle(np.exp(z)),
        np.full(shape, np.log(1e-7)),
        np.full(shape, np.log(0.3)),
    )
    weights = np.where(masks > 0, cost[:, masks - 1], 0)
    blocks = [
        geometry(sites[i : i + 256], weights[i : i + 256], parents, rng, generations)
        for i in range(0, len(sites), 256)
    ]
    return dict(
        radii=np.exp(log_r),
        **{k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]},
    )
