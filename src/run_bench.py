import argparse
from pathlib import Path
import torch
import yaml

from src.baseline_solver import baseline_search
from src.surrogate_model import SurrogateMLP, surrogate_optimize, train_surrogate


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 2D MA-ISAC benchmark.")
    parser.add_argument("--config", type=str, default="configs/toy_2d.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    n_ant = cfg["n_ant"]
    wavelength = cfg["wavelength"]
    aperture_m = cfg["aperture_m"]
    alpha = cfg["alpha"]
    min_spacing = cfg["min_spacing"]
    spacing_penalty = cfg["spacing_penalty"]

    comm_angle = torch.tensor(cfg["comm_angle_rad"], device=device)
    sense_angle = torch.tensor(cfg["sense_angle_rad"], device=device)

    _, base_score, base_ms = baseline_search(
        num_candidates=cfg["baseline"]["num_candidates"],
        n_ant=n_ant,
        aperture_m=aperture_m,
        comm_angle=comm_angle,
        sense_angle=sense_angle,
        wavelength=wavelength,
        alpha=alpha,
        min_spacing=min_spacing,
        spacing_penalty=spacing_penalty,
        device=device,
        chunk_size=cfg["baseline"]["chunk_size"],
    )

    surrogate = SurrogateMLP(
        input_dim=2 * n_ant + 4,
        hidden_dim=cfg["surrogate"]["hidden_dim"],
    ).to(device)

    train_ms = train_surrogate(
        surrogate,
        n_ant=n_ant,
        aperture_m=aperture_m,
        wavelength=wavelength,
        alpha=alpha,
        min_spacing=min_spacing,
        spacing_penalty=spacing_penalty,
        device=device,
        train_samples=cfg["surrogate"]["train_samples"],
        epochs=cfg["surrogate"]["epochs"],
        batch_size=cfg["surrogate"]["batch_size"],
        lr=cfg["surrogate"]["lr"],
    )

    step_size = cfg["surrogate"]["step_scale"] * aperture_m
    _, surr_score, surr_ms = surrogate_optimize(
        surrogate,
        n_restarts=cfg["surrogate"]["n_restarts"],
        n_ant=n_ant,
        aperture_m=aperture_m,
        comm_angle=comm_angle,
        sense_angle=sense_angle,
        wavelength=wavelength,
        alpha=alpha,
        min_spacing=min_spacing,
        spacing_penalty=spacing_penalty,
        device=device,
        steps=cfg["surrogate"]["steps"],
        step_size=step_size,
    )

    speedup = base_ms / max(surr_ms, 1e-6)
    score_pct = (surr_score / max(base_score, 1e-8)) * 100.0

    print(f"Device: {device} | Config: {Path(args.config).name}")
    print(f"Baseline ({cfg['baseline']['num_candidates']} cand) -> Score: {base_score:.4f} | Time: {base_ms:.2f} ms")
    print(f"Surrogate ({cfg['surrogate']['n_restarts']} restarts) -> Score: {surr_score:.4f} ({score_pct:.1f}%) | Opt Time: {surr_ms:.2f} ms | Train Time: {train_ms:.1f} ms")
    print(f"Inference/Search Speedup: {speedup:.2f}x")


if __name__ == "__main__":
    main()
