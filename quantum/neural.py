"""Variational ground state trained solely by minimizing the Hamiltonian energy."""

import numpy as np
import torch
from torch import nn

from .solver import REAL


class Wavefunction(nn.Module):
    """Real, nodeless ground state for an even, sixfold-symmetric potential."""

    def __init__(self, width=10):
        super().__init__()
        self.decay = nn.Parameter(torch.tensor([0.12, -2.5], dtype=REAL))
        self.net = nn.Sequential(
            nn.Linear(2, width, dtype=REAL),
            nn.Tanh(),
            nn.Linear(width, width, dtype=REAL),
            nn.Tanh(),
            nn.Linear(width, 1, bias=False, dtype=REAL),
        )

    @staticmethod
    def features(box):
        x, y = box.coords
        z = (x + 1j * y) / 0.35
        s = np.abs(z) ** 2
        h = (z**6).real / (1 + s**3)
        u = np.stack([s / (1 + s), h], axis=-1)
        wall = np.cos(np.pi * x / (2 * box.half_width)) * np.cos(
            np.pi * y / (2 * box.half_width)
        )
        return box.tensor(u), box.tensor(s), box.tensor(wall)

    def forward(self, inputs):
        u, s, wall = inputs
        a, b = nn.functional.softplus(self.decay).unbind()
        log_amp = self.net(u).squeeze(-1) - s * (a + b * s)
        psi = wall * torch.exp(log_amp - log_amp.max().detach())
        return psi / torch.linalg.vector_norm(psi)


def fit(hamiltonian, seed=137, steps=200):
    """Full-grid quadrature. The trainer never sees reference energies or states."""
    torch.manual_seed(seed)
    model = Wavefunction().to(hamiltonian.box.device)
    inputs = model.features(hamiltonian.box)
    optimizer = torch.optim.LBFGS(
        model.parameters(),
        max_iter=steps,
        max_eval=2 * steps,
        tolerance_grad=1e-9,
        tolerance_change=1e-12,
        line_search_fn="strong_wolfe",
    )
    evaluations = 0

    def closure():
        nonlocal evaluations
        optimizer.zero_grad(set_to_none=True)
        loss = 1000 * hamiltonian.rayleigh(model(inputs))
        if not loss.isfinite():
            raise ArithmeticError("Non-finite variational energy")
        loss.backward()
        evaluations += 1
        return loss

    optimizer.step(closure)
    return model, evaluations


@torch.no_grad()
def evaluate(model, hamiltonian, reference):
    """Compare on a finer mesh than the one used in training."""
    psi = model(model.features(hamiltonian.box))
    e = hamiltonian.rayleigh(psi)
    ref = reference.states[..., 0]
    return {
        "parameters": sum(p.numel() for p in model.parameters()),
        "grid_amplitudes": psi.numel(),
        "energy_meV": 1000 * e.item(),
        "energy_difference_meV": 1000 * (e - reference.energies[0]).item(),
        "fidelity": (psi * ref).sum().square().item(),
        "rms_q_A": (psi.square() * hamiltonian.box.r2).sum().sqrt().item(),
        "residual_meV": 1000
        * torch.linalg.vector_norm(hamiltonian.apply(psi) - e * psi).item(),
    }


def save(model, path):
    np.savez(
        path, **{k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    )


def restore(path, device="cpu"):
    with np.load(path, allow_pickle=False) as data:
        model = Wavefunction(width=data["net.0.weight"].shape[0])
        model.load_state_dict({key: torch.from_numpy(data[key]) for key in data.files})
    return model.to(device)
