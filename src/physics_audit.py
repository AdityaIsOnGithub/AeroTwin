import argparse
import json
from pathlib import Path
from typing import Dict

import numpy as np
import torch

from src.config import DEFAULT_CONFIG
from src.geometry import TurbineBladeGeometry
from src.model import AeroTwinPINN
from src.pde_heat import compute_heat_residual


def _eval_boundary(
    model: AeroTwinPINN, split: Dict[str, torch.Tensor]
) -> Dict[str, float]:
    with torch.no_grad():
        coords = torch.cat([split["x"], split["y"], split["z"], split["t"]], dim=1)
        pred_star = model(coords)
        err_star = pred_star - split["T_star"]

        mse_star = float(torch.mean(err_star ** 2).item())
        rmse_star = float(torch.sqrt(torch.mean(err_star ** 2)).item())
        mae_star = float(torch.mean(torch.abs(err_star)).item())

        # Convert normalized temperature error to real Kelvin (Delta T = 700 K)
        delta_t_k = DEFAULT_CONFIG.t_gas - DEFAULT_CONFIG.t_cool
        rmse_kelvin = rmse_star * delta_t_k
        mae_kelvin = mae_star * delta_t_k

    return {
        "mse_star": round(mse_star, 6),
        "rmse_star": round(rmse_star, 6),
        "rmse_kelvin": round(rmse_kelvin, 2),
        "mae_kelvin": round(mae_kelvin, 2),
    }


def run_physics_audit(args: argparse.Namespace) -> None:
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = AeroTwinPINN(**ckpt["model_kwargs"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Sample strictly unseen validation points using an independent seed
    geom = TurbineBladeGeometry()
    val_batch = geom.sample_training_batch(
        n_interior=args.n_interior,
        n_outer=args.n_outer,
        n_cooling=args.n_cooling,
        n_ic=args.n_ic,
        device=device,
        seed=args.seed,
    )

    # 1. Interior PDE Residual & Thermal Field Audit (requires autograd, no torch.no_grad)
    interior = val_batch["interior"]
    pde_out = compute_heat_residual(
        model,
        interior["x"],
        interior["y"],
        interior["z"],
        interior["t"],
    )

    res_abs = pde_out["residual"].detach().abs().cpu().numpy().ravel()
    t_star_np = pde_out["T_star"].detach().cpu().numpy().ravel()
    grad_star_np = pde_out["grad_norm_star"].detach().cpu().numpy().ravel()

    temp_k = DEFAULT_CONFIG.to_physical_temp(t_star_np)
    grad_k_per_m = DEFAULT_CONFIG.to_physical_grad_norm(grad_star_np)
    overheat_pct = float(np.mean(temp_k > DEFAULT_CONFIG.overheat_threshold_k) * 100.0)

    # 2. Boundary & Initial Condition Accuracy on Unseen Points
    outer_metrics = _eval_boundary(model, val_batch["outer_bc"])
    cooling_metrics = _eval_boundary(model, val_batch["cooling_bc"])
    ic_metrics = _eval_boundary(model, val_batch["initial"])

    pde_mse = float(pde_out["pde_loss"].item())
    audit_report = {
        "tag": args.tag,
        "checkpoint": str(ckpt_path),
        "device": device,
        "unseen_samples": {
            "interior": args.n_interior,
            "outer_bc": args.n_outer,
            "cooling_bc": args.n_cooling,
            "initial": args.n_ic,
        },
        "pde_residual": {
            "mse": round(pde_mse, 6),
            "rmse": round(float(np.sqrt(pde_mse)), 6),
            "mean_abs": round(float(np.mean(res_abs)), 6),
            "median_abs": round(float(np.median(res_abs)), 6),
            "p95_abs": round(float(np.percentile(res_abs, 95)), 6),
        },
        "boundary_accuracy": {
            "outer_hot_gas": outer_metrics,
            "cooling_channel": cooling_metrics,
            "initial_condition": ic_metrics,
        },
        "physical_blade_stats": {
            "temp_min_k": round(float(np.min(temp_k)), 1),
            "temp_mean_k": round(float(np.mean(temp_k)), 1),
            "temp_max_k": round(float(np.max(temp_k)), 1),
            "grad_mean_k_per_m": round(float(np.mean(grad_k_per_m)), 1),
            "grad_max_k_per_m": round(float(np.max(grad_k_per_m)), 1),
            "overheat_volume_pct": round(overheat_pct, 2),
        },
    }

    out_json = Path(f"artifacts/logs/physics_audit_{args.tag}.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(audit_report, f, indent=2)

    print(f"\n================ AeroTwin Physics Audit [{args.tag}] ================")
    print(f"Unseen Interior PDE MSE : {audit_report['pde_residual']['mse']:.6f} "
          f"(Mean |R|: {audit_report['pde_residual']['mean_abs']:.5f}, "
          f"P95 |R|: {audit_report['pde_residual']['p95_abs']:.5f})")
    print(f"Outer Hot-Gas Skin RMSE : {outer_metrics['rmse_kelvin']:.2f} K "
          f"(MAE: {outer_metrics['mae_kelvin']:.2f} K)")
    print(f"Cooling Channel RMSE    : {cooling_metrics['rmse_kelvin']:.2f} K "
          f"(MAE: {cooling_metrics['mae_kelvin']:.2f} K)")
    print(f"Initial Condition RMSE  : {ic_metrics['rmse_kelvin']:.2f} K "
          f"(MAE: {ic_metrics['mae_kelvin']:.2f} K)")
    print(f"Blade Temp Range        : {audit_report['physical_blade_stats']['temp_min_k']} K "
          f"-> {audit_report['physical_blade_stats']['temp_max_k']} K "
          f"(Overheat >1100 K: {overheat_pct:.1f}%)")
    print(f"Max Thermal Gradient    : {audit_report['physical_blade_stats']['grad_max_k_per_m']:,.1f} K/m")
    print(f"Saved audit JSON        -> {out_json}")

    # Optional visual figure for Mid-Review PPT / Report if matplotlib is installed
    try:
        import matplotlib.pyplot as plt

        loss_log_path = Path(args.loss_log)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

        if loss_log_path.exists():
            with loss_log_path.open("r", encoding="utf-8") as f:
                hist = json.load(f).get("history", [])
            steps = list(range(1, len(hist) + 1))
            axes[0].semilogy(steps, [h["total"] for h in hist], label="Total Loss", lw=2)
            axes[0].semilogy(steps, [h["pde"] for h in hist], label="PDE MSE", lw=1.8)
            axes[0].semilogy(steps, [h["outer"] for h in hist], label="Outer BC MSE", lw=1.8)
            axes[0].set_title(f"Training Convergence ({args.tag})")
            axes[0].set_xlabel("Logged Checkpoint Step")
            axes[0].set_ylabel("MSE Loss (log scale)")
            axes[0].grid(True, alpha=0.3)
            axes[0].legend()

        axes[1].hist(res_abs, bins=50, color="#2F4A3A", edgecolor="white", alpha=0.9)
        axes[1].axvline(
            audit_report["pde_residual"]["mean_abs"],
            color="#D9534F",
            linestyle="--",
            label=f"Mean |R| = {audit_report['pde_residual']['mean_abs']:.4f}",
        )
        axes[1].set_title(f"Unseen Interior PDE Residual |R| ({args.tag})")
        axes[1].set_xlabel("|R| = |dT*/dt* - alpha* Laplacian(T*)|")
        axes[1].set_ylabel("Collocation Point Count")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend()

        plt.tight_layout()
        plot_path = Path(f"artifacts/plots/physics_audit_{args.tag}.png")
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(plot_path, dpi=160)
        plt.close(fig)
        print(f"Saved audit figure      -> {plot_path}")
    except ImportError:
        print("Note: matplotlib not installed; skipped PNG plot export.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run unseen-point Physics Audit for AeroTwin PINN.")
    parser.add_argument("--tag", type=str, default="v1_baseline")
    parser.add_argument("--checkpoint", type=str, default="artifacts/checkpoints/forward_pinn.pt")
    parser.add_argument("--loss-log", type=str, default="artifacts/logs/forward_loss_history.json")
    parser.add_argument("--n-interior", type=int, default=10000)
    parser.add_argument("--n-outer", type=int, default=2500)
    parser.add_argument("--n-cooling", type=int, default=1500)
    parser.add_argument("--n-ic", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run_physics_audit(parse_args())