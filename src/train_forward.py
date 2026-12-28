import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn

from src.config import DEFAULT_CONFIG
from src.geometry import TurbineBladeGeometry
from src.model import AeroTwinPINN
from src.pde_heat import compute_heat_residual, compute_span_neumann_loss


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _bc_ic_loss(model: AeroTwinPINN, split: Dict[str, torch.Tensor]) -> torch.Tensor:
    coords = torch.cat([split["x"], split["y"], split["z"], split["t"]], dim=1)
    pred = model(coords)
    return torch.mean((pred - split["T_star"]) ** 2)


def compute_total_loss(
    model: AeroTwinPINN,
    batch: Dict[str, Dict[str, torch.Tensor]],
    weights: Dict[str, float],
    pde_scale: float = 1.0,
) -> Dict[str, torch.Tensor]:
    interior = batch["interior"]
    pde_out = compute_heat_residual(
        model,
        interior["x"],
        interior["y"],
        interior["z"],
        interior["t"],
    )
    loss_pde = pde_out["pde_loss"]
    loss_outer = _bc_ic_loss(model, batch["outer_bc"])
    loss_cooling = _bc_ic_loss(model, batch["cooling_bc"])
    loss_ic = _bc_ic_loss(model, batch["initial"])

    if "neumann_bc" in batch and weights.get("neumann", 0.0) > 0.0:
        nb = batch["neumann_bc"]
        loss_neumann = compute_span_neumann_loss(model, nb["x"], nb["y"], nb["z"], nb["t"])
    else:
        loss_neumann = torch.zeros_like(loss_pde)

    total = (
        (weights["pde"] * pde_scale) * loss_pde
        + weights["outer"] * loss_outer
        + weights["cooling"] * loss_cooling
        + weights["ic"] * loss_ic
        + weights.get("neumann", 0.0) * loss_neumann
    )
    return {
        "total": total,
        "pde": loss_pde,
        "outer": loss_outer,
        "cooling": loss_cooling,
        "ic": loss_ic,
        "neumann": loss_neumann,
    }


def train_forward_pinn(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    use_fourier = not args.no_fourier
    bound_output = not args.no_bound_output
    print(
        f"[AeroTwin] Training Forward 3D Heat PINN on {device} | "
        f"fourier={use_fourier} | y_scale={args.y_scale} | "
        f"hard_ic_tau={args.hard_ic_tau} | bound_output={bound_output}"
    )
    print(
        f"[AeroTwin] Inconel 718 alpha_physical={DEFAULT_CONFIG.alpha_physical:.3e} m^2/s "
        f"| alpha*={DEFAULT_CONFIG.alpha_star:.4f}"
    )

    geom = TurbineBladeGeometry()
    model_kwargs = {
        "in_dim": 4,
        "hidden_layers": args.hidden_layers,
        "hidden_units": args.hidden_units,
        "out_dim": 1,
        "learn_alpha": False,
        "initial_alpha_star": DEFAULT_CONFIG.alpha_star,
        "use_fourier": use_fourier,
        "fourier_features": args.fourier_features,
        "fourier_sigma_low": args.fourier_sigma_low,
        "fourier_sigma_high": args.fourier_sigma_high,
        "y_scale": args.y_scale,
        "hard_ic_tau": args.hard_ic_tau,
        "bound_output": bound_output,
    }
    model = AeroTwinPINN(**model_kwargs).to(device)

    weights = {
        "pde": args.w_pde,
        "outer": args.w_outer,
        "cooling": args.w_cooling,
        "ic": args.w_ic,
        "neumann": args.w_neumann,
    }

    batch = geom.sample_training_batch(
        n_interior=args.n_interior,
        n_outer=args.n_outer,
        n_cooling=args.n_cooling,
        n_ic=args.n_ic,
        device=device,
        seed=args.seed,
        n_neumann=args.n_neumann,
    )

    history: List[Dict[str, float]] = []
    start_time = time.perf_counter()

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(args.adam_epochs, 1), eta_min=args.lr * 0.05
    )

    warmup_end = max(int(args.adam_epochs * args.pde_warmup_frac), 1)
    print(f"\n--- Stage 1: Adam ({args.adam_epochs} epochs, PDE ramp 1->{warmup_end}) ---")
    for epoch in range(1, args.adam_epochs + 1):
        if args.resample_every > 0 and epoch > 1 and (epoch - 1) % args.resample_every == 0:
            batch = geom.sample_training_batch(
                n_interior=args.n_interior,
                n_outer=args.n_outer,
                n_cooling=args.n_cooling,
                n_ic=args.n_ic,
                device=device,
                seed=args.seed + epoch,
                n_neumann=args.n_neumann,
            )

        pde_scale = min(1.0, 0.15 + 0.85 * (epoch / warmup_end))
        optimizer.zero_grad(set_to_none=True)
        losses = compute_total_loss(model, batch, weights, pde_scale=pde_scale)
        losses["total"].backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        scheduler.step()

        if epoch == 1 or epoch % args.log_every == 0 or epoch == args.adam_epochs:
            record = {
                "stage": "adam",
                "step": epoch,
                "total": float(losses["total"].item()),
                "pde": float(losses["pde"].item()),
                "outer": float(losses["outer"].item()),
                "cooling": float(losses["cooling"].item()),
                "ic": float(losses["ic"].item()),
                "neumann": float(losses["neumann"].item()),
            }
            history.append(record)
            elapsed = time.perf_counter() - start_time
            print(
                f"Adam [{epoch:4d}/{args.adam_epochs}] | "
                f"Total: {record['total']:.5f} | PDE: {record['pde']:.5f} | "
                f"Outer: {record['outer']:.5f} | Cool: {record['cooling']:.5f} | "
                f"Neu: {record['neumann']:.5f} | {elapsed:.1f}s"
            )

    if args.lbfgs_steps > 0:
        print(f"\n--- Stage 2: L-BFGS Polish (max {args.lbfgs_steps} iterations) ---")
        lbfgs_batch = geom.sample_training_batch(
            n_interior=args.n_interior,
            n_outer=args.n_outer,
            n_cooling=args.n_cooling,
            n_ic=args.n_ic,
            device=device,
            seed=args.seed + 999,
            n_neumann=args.n_neumann,
        )

        lbfgs = torch.optim.LBFGS(
            model.parameters(),
            lr=1.0,
            max_iter=args.lbfgs_steps,
            history_size=50,
            tolerance_grad=1e-7,
            tolerance_change=1e-9,
            line_search_fn="strong_wolfe",
        )

        state = {"evals": 0, "last_losses": {}}

        def closure() -> torch.Tensor:
            lbfgs.zero_grad(set_to_none=True)
            losses = compute_total_loss(model, lbfgs_batch, weights, pde_scale=1.0)
            losses["total"].backward()
            state["evals"] += 1
            state["last_losses"] = {k: float(v.item()) for k, v in losses.items()}

            if state["evals"] == 1 or state["evals"] % 50 == 0:
                rec = {"stage": "lbfgs", "step": state["evals"], **state["last_losses"]}
                history.append(rec)
                elapsed = time.perf_counter() - start_time
                print(
                    f"L-BFGS [eval {state['evals']:4d}] | "
                    f"Total: {rec['total']:.6f} | PDE: {rec['pde']:.6f} | "
                    f"Outer: {rec['outer']:.6f} | Cool: {rec['cooling']:.6f} | "
                    f"Neu: {rec['neumann']:.6f} | {elapsed:.1f}s"
                )
            return losses["total"]

        lbfgs.step(closure)
        if state["last_losses"]:
            history.append({"stage": "lbfgs_final", "step": state["evals"], **state["last_losses"]})

    total_time = time.perf_counter() - start_time
    final_metrics = history[-1]

    ckpt_path = Path(args.checkpoint_out)
    log_path = Path(args.log_out)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_kwargs": model_kwargs,
            "weights": weights,
            "final_metrics": final_metrics,
            "train_time_sec": round(total_time, 2),
            "device": device,
        },
        ckpt_path,
    )

    with log_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "device": device,
                "train_time_sec": round(total_time, 2),
                "alpha_physical": DEFAULT_CONFIG.alpha_physical,
                "alpha_star": DEFAULT_CONFIG.alpha_star,
                "model_kwargs": model_kwargs,
                "weights": weights,
                "final_metrics": final_metrics,
                "history": history,
            },
            f,
            indent=2,
        )

    print(f"\n[AeroTwin] Training complete in {total_time:.1f}s")
    print(
        f"[AeroTwin] Final PDE MSE: {final_metrics['pde']:.6f} | "
        f"Outer: {final_metrics['outer']:.6f} | Cool: {final_metrics['cooling']:.6f}"
    )
    print(f"[AeroTwin] Saved checkpoint -> {ckpt_path}")
    print(f"[AeroTwin] Saved loss log   -> {log_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Forward 3D Heat Equation PINN for AeroTwin.")
    parser.add_argument("--adam-epochs", type=int, default=2400)
    parser.add_argument("--lbfgs-steps", type=int, default=500)
    parser.add_argument("--lr", type=float, default=2.0e-3)
    parser.add_argument("--resample-every", type=int, default=400)
    parser.add_argument("--log-every", type=int, default=300)
    parser.add_argument("--pde-warmup-frac", type=float, default=0.35)

    parser.add_argument("--n-interior", type=int, default=14000)
    parser.add_argument("--n-outer", type=int, default=6000)
    parser.add_argument("--n-cooling", type=int, default=3000)
    parser.add_argument("--n-ic", type=int, default=2000)
    parser.add_argument("--n-neumann", type=int, default=2000)

    parser.add_argument("--hidden-layers", type=int, default=5)
    parser.add_argument("--hidden-units", type=int, default=128)
    parser.add_argument("--no-fourier", action="store_true")
    parser.add_argument("--fourier-features", type=int, default=64)
    parser.add_argument("--fourier-sigma-low", type=float, default=1.0)
    parser.add_argument("--fourier-sigma-high", type=float, default=2.5)
    parser.add_argument("--y-scale", type=float, default=3.5)
    parser.add_argument("--hard-ic-tau", type=float, default=0.08)
    parser.add_argument("--no-bound-output", action="store_true")

    parser.add_argument("--w-pde", type=float, default=1.5)
    parser.add_argument("--w-outer", type=float, default=50.0)
    parser.add_argument("--w-cooling", type=float, default=50.0)
    parser.add_argument("--w-ic", type=float, default=10.0)
    parser.add_argument("--w-neumann", type=float, default=5.0)

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--checkpoint-out", type=str, default="artifacts/checkpoints/forward_pinn.pt")
    parser.add_argument("--log-out", type=str, default="artifacts/logs/forward_loss_history.json")
    return parser.parse_args()


if __name__ == "__main__":
    train_forward_pinn(parse_args())