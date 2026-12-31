"""Direct nuclear Schrödinger solver. Lengths in Å, masses in u, energies in eV."""

from dataclasses import dataclass
from math import pi

import numpy as np
import torch
from scipy.constants import Boltzmann, atomic_mass, electron_volt, hbar
from scipy.linalg import eigh_tridiagonal

KINETIC = hbar**2 * 1e20 / (2 * atomic_mass * electron_volt)
K_B = Boltzmann / electron_volt
HYDROGEN = 1.008
DEUTERIUM = 2.014
REAL = torch.float64


@dataclass
class Spectrum:
    energies: torch.Tensor
    states: torch.Tensor  # Last axis is the state index. Grid norm, not density.

    def probability(self, kelvin=0.0, levels=None):
        """Normalize over the retained states, using quadrature weights in states."""
        if kelvin < 0 or (
            levels is not None and not 1 <= levels <= self.energies.numel()
        ):
            raise ValueError("Invalid temperature or number of levels")
        if kelvin == 0:
            return self.states[..., 0].square()
        weights = torch.softmax(-self.energies[:levels] / (K_B * kelvin), dim=0)
        return self.states[..., :levels].square() @ weights


class Box:
    """Uniform interior grid and Dirichlet sine basis in one or two dimensions."""

    def __init__(self, n, half_width, dimensions, device="cpu"):
        if dimensions not in (1, 2) or n < 3 or n % 2 != 1 or half_width <= 0:
            raise ValueError(
                "Use 1 or 2 dimensions, an odd grid size >= 3 and a positive half-width"
            )
        self.n = n
        self.half_width = half_width
        self.dim = dimensions
        self.device = torch.device(device)
        self.x = np.linspace(-half_width, half_width, n + 2)[1:-1]
        self.coords = np.meshgrid(*([self.x] * dimensions), indexing="ij")
        self.r2 = self.tensor(sum(x**2 for x in self.coords))
        j = torch.arange(1, n + 1, dtype=REAL, device=self.device)
        self.sines = (2 / (n + 1)) ** 0.5 * torch.sin(pi / (n + 1) * torch.outer(j, j))
        self.eigenvalues = (pi * j / (2 * half_width)).square()
        self.kinetic = (self.sines * self.eigenvalues) @ self.sines.T

    def tensor(self, array):
        return torch.as_tensor(array, dtype=REAL, device=self.device)

    def hamiltonian(self, potential, mass=HYDROGEN, cells=1):
        """Supply a callable of Cartesian coordinates or a per-cell potential array."""
        if mass <= 0 or cells < 1 or int(cells) != cells:
            raise ValueError("Mass must be positive and cells a positive integer")
        if callable(potential):
            potential = potential(*self.coords)
        potential = self.tensor(potential)
        if potential.shape != self.r2.shape or not torch.isfinite(potential).all():
            raise ValueError("Need one finite potential value per grid point")
        return Hamiltonian(self, cells * potential, KINETIC / (cells * mass))


@dataclass
class Hamiltonian:
    box: Box
    potential: torch.Tensor
    coefficient: float

    def apply(self, psi):
        """Apply the full collocation Hamiltonian without building an n² by n² matrix."""
        t = self.box.kinetic @ psi
        if self.box.dim == 2:
            t = t + psi @ self.box.kinetic.T
        return self.coefficient * t + self.potential * psi

    def rayleigh(self, psi):
        return (psi * self.apply(psi)).sum() / psi.square().sum()

    @torch.no_grad()
    def solve(self, basis, levels, *, even=False):
        """Rayleigh–Ritz diagonalization in the lowest sine modes of each coordinate."""
        # Odd-indexed sine modes are even about the centre of the box.
        stride = 2 if even else 1
        if not (
            1 <= (basis - 1) * stride + 1 <= self.box.n
            and 1 <= levels <= basis**self.box.dim
        ):
            raise ValueError("Invalid basis size or number of eigenpairs")
        functions = self.box.sines[:, : basis * stride : stride].contiguous()
        kin = self.box.eigenvalues[: basis * stride : stride]
        if self.box.dim == 2:
            functions = torch.kron(functions, functions)
            kin = (kin[:, None] + kin[None, :]).flatten()
        h = functions.T @ (self.potential.reshape(-1, 1) * functions)
        h.diagonal().add_(kin * self.coefficient)
        energies, coefficients = torch.linalg.eigh(h)
        states = (functions @ coefficients[:, :levels]).reshape(
            *self.potential.shape, levels
        )
        return Spectrum(energies[:levels], states)


def finite_difference(cut, half_width, *, mass=HYDROGEN, cells=1, n=4095, levels=4):
    """Independent 1D reference using a three-point Laplacian and a tridiagonal solver."""
    x = np.linspace(-half_width, half_width, n + 2)[1:-1]
    hopping = KINETIC / (mass * cells * (2 * half_width / (n + 1)) ** 2)
    values, states = eigh_tridiagonal(
        cells * cut(x) + 2 * hopping,
        np.full(n - 1, -hopping),
        select="i",
        select_range=(0, levels - 1),
    )
    return x, values, states


def sparse_levels(potential, half_width, mass, n):
    """CPU check on a square grid with nearest-neighbour finite differences."""
    from scipy.sparse import diags, kronsum
    from scipy.sparse.linalg import eigsh

    x = np.linspace(-half_width, half_width, n + 2)[1:-1]
    values = potential(*np.meshgrid(x, x, indexing="ij"))
    hopping = KINETIC / (mass * (2 * half_width / (n + 1)) ** 2)
    t = hopping * diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(n, n))
    h = kronsum(t, t, format="csr") + diags(values.ravel())
    start = np.random.default_rng(412).normal(size=n * n)
    return np.sort(
        eigsh(h, k=2, which="SA", tol=1e-10, v0=start, return_eigenvectors=False)
    )
