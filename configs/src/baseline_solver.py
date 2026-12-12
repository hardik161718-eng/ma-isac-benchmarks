import time
import torch


def compute_steering(
    pos_xy: torch.Tensor, angle_rad: torch.Tensor, wavelength: float
) -> torch.Tensor:
    """
    pos_xy: (..., N, 2) antenna coordinates in meters
    angle_rad: (...,) azimuth angle in radians
    Returns complex steering vector of shape (..., N)
    """
    k = 2.0 * torch.pi / wavelength
    ux = torch.cos(angle_rad)[..., None]
    uy = torch.sin(angle_rad)[..., None]
    phase = k * (pos_xy[..., 0] * ux + pos_xy[..., 1] * uy)
    return torch.exp(-1j * phase)


def isac_objective(
    pos_xy: torch.Tensor,
    comm_angle: torch.Tensor,
    sense_angle: torch.Tensor,
    wavelength: float = 0.01,
    alpha: float = 0.5,
    min_spacing: float = 0.005,
    spacing_penalty: float = 2.0,
) -> torch.Tensor:
    """Computes ISAC score to maximize for antenna positions pos_xy: (B, N, 2)."""
    a_comm = compute_steering(pos_xy, comm_angle, wavelength)
    a_sense = compute_steering(pos_xy, sense_angle, wavelength)

    n_ant = pos_xy.shape[-2]
    comm_gain = (torch.abs(a_comm.sum(dim=-1)) ** 2) / (n_ant ** 2)
    sense_gain = (torch.abs(a_sense.sum(dim=-1)) ** 2) / (n_ant ** 2)

    diff = pos_xy.unsqueeze(-2) - pos_xy.unsqueeze(-3)
    dist = torch.linalg.norm(diff, dim=-1) + 1e-8
    eye = torch.eye(n_ant, device=pos_xy.device, dtype=torch.bool).unsqueeze(0)
    dist = torch.where(eye, torch.tensor(1e9, device=pos_xy.device), dist)
    spacing_violation = torch.relu(min_spacing - dist).sum(dim=(-2, -1))

    return alpha * comm_gain + (1.0 - alpha) * sense_gain - spacing_penalty * spacing_violation


def baseline_search(
    num_candidates: int,
    n_ant: int,
    aperture_m: float,
    comm_angle: torch.Tensor,
    sense_angle: torch.Tensor,
    wavelength: float,
    alpha: float,
    min_spacing: float,
    spacing_penalty: float,
    device: torch.device,
    chunk_size: int = 25000,
):
    """Evaluates random candidate layouts in chunks and returns best score + wall time (ms)."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    half = aperture_m / 2.0
    best_score = float("-inf")
    best_pos = None

    remaining = num_candidates
    while remaining > 0:
        b = min(chunk_size, remaining)
        remaining -= b
        candidates = (torch.rand(b, n_ant, 2, device=device) * 2.0 - 1.0) * half
        scores = isac_objective(
            candidates,
            comm_angle.expand(b),
            sense_angle.expand(b),
            wavelength=wavelength,
            alpha=alpha,
            min_spacing=min_spacing,
            spacing_penalty=spacing_penalty,
        )
        idx = torch.argmax(scores)
        val = scores[idx].item()
        if val > best_score:
            best_score = val
            best_pos = candidates[idx].detach()

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return best_pos, best_score, elapsed_ms
