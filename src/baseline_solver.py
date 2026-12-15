"""
Physics-based baseline solver for 2D Movable Antenna (MA) Integrated Sensing
and Communications (ISAC) array optimization.

Implements:
- Far-field 2D planar array steering vectors
- Differentiable ISAC objective (weighted comm + sensing gain - spacing penalty)
- Chunked random/Sobol candidate search for memory-safe GPU/CPU execution
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch


def generate_candidate_layouts(
    num_candidates: int,
    num_antennas: int,
    aperture_size: float,
    device: torch.device | str = "cpu",
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample candidate 2D antenna coordinates uniformly in [0, aperture_size]^2.

    Args:
        num_candidates: Number of candidate layouts (B).
        num_antennas: Number of movable antenna elements (N).
        aperture_size: Side length of the square 2D movable region (in meters or wavelengths).
        device: Target torch device.
        generator: Optional seeded torch.Generator for reproducibility.

    Returns:
        Tensor of shape (B, N, 2) containing 2D coordinates (x, y).
    """
    return (
        torch.rand(
            (num_candidates, num_antennas, 2),
            device=device,
            generator=generator,
        )
        * aperture_size
    )


def compute_steering_vectors(
    positions_xy: torch.Tensor,
    angles_rad: torch.Tensor,
    wavelength: float = 1.0,
) -> torch.Tensor:
    """Compute far-field 2D steering vectors for given antenna positions and angles.

    Supports both 1D azimuth angles (shape: (K,)) and 2D (azimuth, elevation) pairs
    (shape: (K, 2)).

    Args:
        positions_xy: Antenna coordinates of shape (..., N, 2).
        angles_rad: Target/user angles in radians of shape (K,) or (K, 2).
        wavelength: Carrier wavelength lambda.

    Returns:
        Complex steering tensor of shape (..., K, N).
    """
    k_wave = 2.0 * math.pi / wavelength

    if angles_rad.ndim == 1:
        # Azimuth-only wavevector projections in the xy-plane: [cos(theta), sin(theta)]
        dir_vec = torch.stack(
            [torch.cos(angles_rad), torch.sin(angles_rad)], dim=-1
        )  # (K, 2)
    elif angles_rad.ndim == 2 and angles_rad.shape[-1] == 2:
        # (azimuth phi, elevation theta) -> [sin(theta)*cos(phi), sin(theta)*sin(phi)]
        az = angles_rad[:, 0]
        el = angles_rad[:, 1]
        dir_vec = torch.stack(
            [torch.sin(el) * torch.cos(az), torch.sin(el) * torch.sin(az)], dim=-1
        )  # (K, 2)
    else:
        raise ValueError(
            f"Expected angles_rad of shape (K,) or (K, 2), got {tuple(angles_rad.shape)}"
        )

    # Phase: k * (x * u_x + y * u_y) -> (..., K, N)
    phase = k_wave * torch.einsum("...nd,kd->...kn", positions_xy, dir_vec)
    return torch.exp(1j * phase) / math.sqrt(positions_xy.shape[-2])


def compute_spacing_penalty(
    positions_xy: torch.Tensor,
    min_spacing: float,
) -> torch.Tensor:
    """Compute smooth quadratic penalty when pairwise antenna distance < min_spacing.

    Args:
        positions_xy: Antenna coordinates of shape (..., N, 2).
        min_spacing: Minimum allowed inter-element distance (e.g., 0.5 * wavelength).

    Returns:
        Penalty tensor of shape (...) with values >= 0.
    """
    num_antennas = positions_xy.shape[-2]
    if num_antennas < 2 or min_spacing <= 0.0:
        return torch.zeros(
            positions_xy.shape[:-2], device=positions_xy.device, dtype=positions_xy.dtype
        )

    # Pairwise Euclidean distances: (..., N, N)
    diff = positions_xy.unsqueeze(-2) - positions_xy.unsqueeze(-3)
    dist = torch.sqrt((diff**2).sum(dim=-1) + 1e-12)

    # Extract upper-triangular pairs (i < j)
    triu_idx = torch.triu_indices(
        num_antennas, num_antennas, offset=1, device=positions_xy.device
    )
    pair_dists = dist[..., triu_idx[0], triu_idx[1]]

    violations = torch.relu(min_spacing - pair_dists) / max(min_spacing, 1e-8)
    return (violations**2).mean(dim=-1)


def evaluate_isac_objective(
    positions_xy: torch.Tensor,
    comm_angles: torch.Tensor,
    sense_angles: torch.Tensor,
    alpha: float = 0.5,
    wavelength: float = 1.0,
    min_spacing: float = 0.5,
    spacing_penalty_weight: float = 1.0,
    return_components: bool = False,
) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Differentiable ISAC objective combining normalized comm gain, sensing gain,
    and inter-antenna coupling/spacing penalty.

    Objective:
        J(r) = alpha * G_comm(r) + (1 - alpha) * G_sense(r) - lambda_s * P_spacing(r)

    Args:
        positions_xy: Antenna coordinates of shape (..., N, 2).
        comm_angles: Communication user angles in radians, shape (K_c,) or (K_c, 2).
        sense_angles: Sensing target angles in radians, shape (K_s,) or (K_s, 2).
        alpha: Trade-off weight in [0, 1] between communication and sensing.
        wavelength: Carrier wavelength lambda.
        min_spacing: Minimum inter-antenna distance constraint.
        spacing_penalty_weight: Weight multiplier for spacing constraint violations.
        return_components: If True, also return dict with comm_gain, sense_gain, penalty.

    Returns:
        Scalar or batch tensor of ISAC scores of shape (...), and optionally metrics dict.
    """
    # Normalized beamforming gain toward communication users
    a_comm = compute_steering_vectors(positions_xy, comm_angles, wavelength=wavelength)
    # Coherent array factor squared magnitude averaged across users, normalized to [0, 1]
    num_antennas = positions_xy.shape[-2]
    comm_response = torch.abs(a_comm.sum(dim=-1)) ** 2 / float(num_antennas)
    comm_gain = comm_response.mean(dim=-1)

    # Normalized sensing beampattern gain toward sensing targets
    a_sense = compute_steering_vectors(positions_xy, sense_angles, wavelength=wavelength)
    sense_response = torch.abs(a_sense.sum(dim=-1)) ** 2 / float(num_antennas)
    sense_gain = sense_response.mean(dim=-1)

    # Spacing constraint penalty
    penalty = compute_spacing_penalty(positions_xy, min_spacing=min_spacing)

    score = (
        alpha * comm_gain
        + (1.0 - alpha) * sense_gain
        - spacing_penalty_weight * penalty
    )

    if return_components:
        return score, {
            "comm_gain": comm_gain,
            "sense_gain": sense_gain,
            "spacing_penalty": penalty,
        }
    return score


@torch.no_grad()
def chunked_baseline_search(
    num_candidates: int,
    num_antennas: int,
    aperture_size: float,
    comm_angles: torch.Tensor,
    sense_angles: torch.Tensor,
    alpha: float = 0.5,
    wavelength: float = 1.0,
    min_spacing: float = 0.5,
    spacing_penalty_weight: float = 1.0,
    chunk_size: int = 10_000,
    device: torch.device | str = "cpu",
    seed: int = 42,
) -> Dict[str, torch.Tensor | float]:
    """Evaluate a large pool of random 2D antenna layouts in memory-safe chunks.

    Args:
        num_candidates: Total number of candidate layouts to evaluate.
        num_antennas: Number of antenna elements (N).
        aperture_size: Side length of the 2D movable aperture.
        comm_angles: Communication angles tensor.
        sense_angles: Sensing angles tensor.
        alpha: ISAC comm-vs-sensing weight.
        wavelength: Carrier wavelength.
        min_spacing: Minimum element spacing.
        spacing_penalty_weight: Weight on spacing violation penalty.
        chunk_size: Batch size per evaluation chunk to prevent OOM on large searches.
        device: Torch device ('cpu' or 'cuda').
        seed: Random seed for deterministic candidate sampling.

    Returns:
        Dictionary containing:
            - best_positions: Tensor of shape (N, 2)
            - best_score: float
            - comm_gain: float
            - sense_gain: float
            - spacing_penalty: float
    """
    dev = torch.device(device)
    comm_angles = comm_angles.to(dev)
    sense_angles = sense_angles.to(dev)

    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    best_score = float("-inf")
    best_positions = None

    remaining = num_candidates
    while remaining > 0:
        batch_n = min(chunk_size, remaining)
        candidates = generate_candidate_layouts(
            num_candidates=batch_n,
            num_antennas=num_antennas,
            aperture_size=aperture_size,
            device=dev,
            generator=gen,
        )
        scores = evaluate_isac_objective(
            positions_xy=candidates,
            comm_angles=comm_angles,
            sense_angles=sense_angles,
            alpha=alpha,
            wavelength=wavelength,
            min_spacing=min_spacing,
            spacing_penalty_weight=spacing_penalty_weight,
        )

        chunk_max_val, chunk_max_idx = torch.max(scores, dim=0)
        if chunk_max_val.item() > best_score:
            best_score = float(chunk_max_val.item())
            best_positions = candidates[chunk_max_idx].detach().clone()

        remaining -= batch_n

    assert best_positions is not None
    final_score, comps = evaluate_isac_objective(
        positions_xy=best_positions,
        comm_angles=comm_angles,
        sense_angles=sense_angles,
        alpha=alpha,
        wavelength=wavelength,
        min_spacing=min_spacing,
        spacing_penalty_weight=spacing_penalty_weight,
        return_components=True,
    )

    return {
        "best_positions": best_positions,
        "best_score": float(final_score.item()),
        "comm_gain": float(comps["comm_gain"].item()),
        "sense_gain": float(comps["sense_gain"].item()),
        "spacing_penalty": float(comps["spacing_penalty"].item()),
    }
