"""
Neural surrogate model and gradient-based 2D Movable Antenna (MA) optimizer
for Integrated Sensing and Communications (ISAC) benchmarking.

Implements:
- SurrogateMLP: Coordinate-to-ISAC-score neural surrogate
- train_surrogate: Supervised MSE training loop on physics-evaluated layouts
- optimize_positions_with_surrogate: Multi-restart projected Adam optimization
  using the trained surrogate, followed by exact physics verification
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn

from src.baseline_solver import (
    evaluate_isac_objective,
    generate_candidate_layouts,
)


class SurrogateMLP(nn.Module):
    """Multi-Layer Perceptron mapping flattened 2D antenna coordinates (B, 2*N)
    to predicted scalar ISAC objective scores (B,).
    """

    def __init__(
        self,
        num_antennas: int,
        aperture_size: float,
        hidden_dim: int = 128,
        num_layers: int = 3,
    ) -> None:
        super().__init__()
        self.num_antennas = num_antennas
        self.aperture_size = float(aperture_size)
        in_dim = 2 * num_antennas

        layers: list[nn.Module] = []
        current_dim = in_dim
        for _ in range(max(1, num_layers)):
            layers.append(nn.Linear(current_dim, hidden_dim))
            layers.append(nn.SiLU())
            current_dim = hidden_dim
        layers.append(nn.Linear(current_dim, 1))

        self.net = nn.Sequential(*layers)

    def forward(self, positions_xy: torch.Tensor) -> torch.Tensor:
        """Predict ISAC objective score from antenna positions.

        Args:
            positions_xy: Tensor of shape (..., N, 2) with coordinates in [0, aperture_size].

        Returns:
            Predicted scores of shape (...).
        """
        batch_shape = positions_xy.shape[:-2]
        # Normalize coordinates to [0, 1] for stable MLP training and gradient flow
        norm_pos = positions_xy / max(self.aperture_size, 1e-8)
        flat = norm_pos.reshape(*batch_shape, 2 * self.num_antennas)
        return self.net(flat).squeeze(-1)


def train_surrogate(
    num_antennas: int,
    aperture_size: float,
    comm_angles: torch.Tensor,
    sense_angles: torch.Tensor,
    alpha: float = 0.5,
    wavelength: float = 1.0,
    min_spacing: float = 0.5,
    spacing_penalty_weight: float = 1.0,
    num_train_samples: int = 16_384,
    num_val_samples: int = 2_048,
    hidden_dim: int = 128,
    num_layers: int = 3,
    epochs: int = 40,
    batch_size: int = 512,
    lr: float = 2e-3,
    device: torch.device | str = "cpu",
    seed: int = 42,
) -> Tuple[SurrogateMLP, Dict[str, float]]:
    """Generate synthetic layout-score pairs and train SurrogateMLP via MSE loss.

    Args:
        num_antennas: Number of movable antenna elements (N).
        aperture_size: Side length of the square 2D movable region.
        comm_angles: Communication user angles in radians.
        sense_angles: Sensing target angles in radians.
        alpha: ISAC comm-vs-sensing trade-off weight.
        wavelength: Carrier wavelength lambda.
        min_spacing: Minimum allowed inter-antenna distance.
        spacing_penalty_weight: Weight on spacing violation penalty.
        num_train_samples: Number of random layouts in the training split.
        num_val_samples: Number of random layouts in the validation split.
        hidden_dim: Hidden width of SurrogateMLP.
        num_layers: Number of hidden layers in SurrogateMLP.
        epochs: Training epochs.
        batch_size: Mini-batch size.
        lr: AdamW learning rate.
        device: Target torch device ('cpu' or 'cuda').
        seed: Random seed for reproducible dataset generation and weight init.

    Returns:
        Tuple of (trained SurrogateMLP in eval mode, metrics dict with 'val_mse').
    """
    dev = torch.device(device)
    torch.manual_seed(seed)
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    comm_angles = comm_angles.to(dev)
    sense_angles = sense_angles.to(dev)

    with torch.no_grad():
        train_x = generate_candidate_layouts(
            num_candidates=num_train_samples,
            num_antennas=num_antennas,
            aperture_size=aperture_size,
            device=dev,
            generator=gen,
        )
        train_y = evaluate_isac_objective(
            positions_xy=train_x,
            comm_angles=comm_angles,
            sense_angles=sense_angles,
            alpha=alpha,
            wavelength=wavelength,
            min_spacing=min_spacing,
            spacing_penalty_weight=spacing_penalty_weight,
        )

        val_x = generate_candidate_layouts(
            num_candidates=num_val_samples,
            num_antennas=num_antennas,
            aperture_size=aperture_size,
            device=dev,
            generator=gen,
        )
        val_y = evaluate_isac_objective(
            positions_xy=val_x,
            comm_angles=comm_angles,
            sense_angles=sense_angles,
            alpha=alpha,
            wavelength=wavelength,
            min_spacing=min_spacing,
            spacing_penalty_weight=spacing_penalty_weight,
        )

    model = SurrogateMLP(
        num_antennas=num_antennas,
        aperture_size=aperture_size,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
    ).to(dev)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.MSELoss()

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(num_train_samples, device=dev, generator=gen)
        for start in range(0, num_train_samples, batch_size):
            idx = perm[start : start + batch_size]
            pred = model(train_x[idx])
            loss = loss_fn(pred, train_y[idx])

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        val_pred = model(val_x)
        val_mse = float(loss_fn(val_pred, val_y).item())

    return model, {"val_mse": val_mse}


def optimize_positions_with_surrogate(
    model: SurrogateMLP,
    comm_angles: torch.Tensor,
    sense_angles: torch.Tensor,
    alpha: float = 0.5,
    wavelength: float = 1.0,
    min_spacing: float = 0.5,
    spacing_penalty_weight: float = 1.0,
    num_restarts: int = 256,
    opt_steps: int = 40,
    step_lr: float = 0.05,
    device: torch.device | str = "cpu",
    seed: int = 42,
) -> Dict[str, torch.Tensor | float]:
    """Optimize 2D antenna positions via multi-restart projected gradient ascent
    on the trained neural surrogate, then score candidates with true physics.

    Args:
        model: Trained SurrogateMLP instance.
        comm_angles: Communication user angles in radians.
        sense_angles: Sensing target angles in radians.
        alpha: ISAC comm-vs-sensing trade-off weight.
        wavelength: Carrier wavelength lambda.
        min_spacing: Minimum allowed inter-antenna distance.
        spacing_penalty_weight: Weight on spacing violation penalty.
        num_restarts: Number of parallel random initializations (R).
        opt_steps: Number of gradient ascent iterations.
        step_lr: Adam learning rate for coordinate updates.
        device: Target torch device ('cpu' or 'cuda').
        seed: Random seed for restart initializations.

    Returns:
        Dictionary matching chunked_baseline_search output format:
            - best_positions: Tensor of shape (N, 2)
            - best_score: float (ground-truth physics score)
            - surrogate_score: float (surrogate predicted score)
            - comm_gain: float
            - sense_gain: float
            - spacing_penalty: float
    """
    dev = torch.device(device)
    model = model.to(dev).eval()
    comm_angles = comm_angles.to(dev)
    sense_angles = sense_angles.to(dev)

    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    # Initialize R candidate layouts inside [0, aperture_size]^2
    init_positions = generate_candidate_layouts(
        num_candidates=num_restarts,
        num_antennas=model.num_antennas,
        aperture_size=model.aperture_size,
        device=dev,
        generator=gen,
    )
    positions = nn.Parameter(init_positions.clone())
    opt = torch.optim.Adam([positions], lr=step_lr)

    # Freeze surrogate weights so autograd only computes gradients wrt positions
    for param in model.parameters():
        param.requires_grad_(False)

    for _ in range(opt_steps):
        opt.zero_grad(set_to_none=True)
        pred_scores = model(positions)
        # Maximize surrogate ISAC score -> minimize negative sum
        loss = -pred_scores.sum()
        loss.backward()
        opt.step()

        # Project coordinates back into valid [0, aperture_size]^2 aperture box
        with torch.no_grad():
            positions.clamp_(0.0, model.aperture_size)

    for param in model.parameters():
        param.requires_grad_(True)

    # Verify all optimized restarts using the exact ground-truth physics objective
    with torch.no_grad():
        final_positions = positions.detach()
        surrogate_preds = model(final_positions)
        true_scores, comps = evaluate_isac_objective(
            positions_xy=final_positions,
            comm_angles=comm_angles,
            sense_angles=sense_angles,
            alpha=alpha,
            wavelength=wavelength,
            min_spacing=min_spacing,
            spacing_penalty_weight=spacing_penalty_weight,
            return_components=True,
        )

        best_idx = int(torch.argmax(true_scores).item())
        best_pos = final_positions[best_idx].clone()

    return {
        "best_positions": best_pos,
        "best_score": float(true_scores[best_idx].item()),
        "surrogate_score": float(surrogate_preds[best_idx].item()),
        "comm_gain": float(comps["comm_gain"][best_idx].item()),
        "sense_gain": float(comps["sense_gain"][best_idx].item()),
        "spacing_penalty": float(comps["spacing_penalty"][best_idx].item()),
    }
