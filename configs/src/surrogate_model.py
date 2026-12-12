import time
import torch
import torch.nn as nn

from src.baseline_solver import isac_objective


class SurrogateMLP(nn.Module):
    """Predicts scalar ISAC score from antenna positions and sin/cos angle features."""

    def __init__(self, input_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self, pos_xy: torch.Tensor, comm_angle: torch.Tensor, sense_angle: torch.Tensor
    ) -> torch.Tensor:
        b = pos_xy.shape[0]
        feat = torch.cat(
            [
                pos_xy.reshape(b, -1),
                torch.sin(comm_angle).unsqueeze(-1),
                torch.cos(comm_angle).unsqueeze(-1),
                torch.sin(sense_angle).unsqueeze(-1),
                torch.cos(sense_angle).unsqueeze(-1),
            ],
            dim=-1,
        )
        return self.net(feat).squeeze(-1)


def train_surrogate(
    model: nn.Module,
    n_ant: int,
    aperture_m: float,
    wavelength: float,
    alpha: float,
    min_spacing: float,
    spacing_penalty: float,
    device: torch.device,
    train_samples: int = 8000,
    epochs: int = 40,
    batch_size: int = 128,
    lr: float = 1e-3,
) -> float:
    """Trains the surrogate model and returns training time in milliseconds."""
    half = aperture_m / 2.0
    pos = (torch.rand(train_samples, n_ant, 2, device=device) * 2.0 - 1.0) * half
    c_ang = torch.rand(train_samples, device=device) * 2.0 * torch.pi - torch.pi
    s_ang = torch.rand(train_samples, device=device) * 2.0 * torch.pi - torch.pi

    with torch.no_grad():
        targets = isac_objective(
            pos,
            c_ang,
            s_ang,
            wavelength=wavelength,
            alpha=alpha,
            min_spacing=min_spacing,
            spacing_penalty=spacing_penalty,
        )

    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(train_samples, device=device)
        for i in range(0, train_samples, batch_size):
            idx = perm[i : i + batch_size]
            pred = model(pos[idx], c_ang[idx], s_ang[idx])
            loss = loss_fn(pred, targets[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()

    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0


def surrogate_optimize(
    model: nn.Module,
    n_restarts: int,
    n_ant: int,
    aperture_m: float,
    comm_angle: torch.Tensor,
    sense_angle: torch.Tensor,
    wavelength: float,
    alpha: float,
    min_spacing: float,
    spacing_penalty: float,
    device: torch.device,
    steps: int = 40,
    step_size: float = 8e-4,
):
    """Optimizes antenna positions via surrogate gradients and evaluates true ISAC score."""
    model.eval()
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    half = aperture_m / 2.0
    pos = (
        ((torch.rand(n_restarts, n_ant, 2, device=device) * 2.0 - 1.0) * half)
        .detach()
        .requires_grad_(True)
    )
    c_ang = comm_angle.expand(n_restarts)
    s_ang = sense_angle.expand(n_restarts)

    for _ in range(steps):
        pred = model(pos, c_ang, s_ang).sum()
        grad = torch.autograd.grad(pred, pos)[0]
        with torch.no_grad():
            pos.add_(step_size * grad)
            pos.clamp_(-half, half)

    with torch.no_grad():
        true_scores = isac_objective(
            pos.detach(),
            c_ang,
            s_ang,
            wavelength=wavelength,
            alpha=alpha,
            min_spacing=min_spacing,
            spacing_penalty=spacing_penalty,
        )
        best_idx = torch.argmax(true_scores)
        best_pos = pos.detach()[best_idx]
        best_score = true_scores[best_idx].item()

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return best_pos, best_score, elapsed_ms
