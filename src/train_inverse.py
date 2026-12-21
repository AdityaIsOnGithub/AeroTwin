import math  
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
from src.pde_heat import compute_heat_residual
from src.sensors import exact_blade_temp_star, generate_virtual_thermocouples


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def alpha_star_to_conductivity(alpha_star_val: float) -> float:
    """Recover thermal conductivity k = alpha * rho * c_p [W/(m*K)] from dimensionless alpha*."""
    alpha_phys = DEFAULT_CONFIG.to_physical_alpha(alpha_star_val)
    return alpha_phys * DEFAULT_CONFIG.density * DEFAULT_CONFIG.specific_heat


def _sample_interior_tensors(
    geom: TurbineBladeGeometry, n_points: int, seed: int, device: str
) -> Dict[str, torch.Tensor]:
    arrs = geom.sample_interior(n_points=n_points, seed=seed, use_lhs=True)
    return {k: torch.tensor(v, dtype=torch.float32, device=device) for k, v in arrs.items()}


def _sample_boundary_envelope(
    geom: TurbineBladeGeometry,
    n_outer: int,
    n_cooling: int,
    n_ic: int,
    seed: int,
    device: str,
) -> Dict[str, torch.Tensor]:
    """
    Sample outer skin, internal cooling channel, and t=0 initial envelope coordinates
    with exact analytical boundary temperatures so the thin-wall y-profile is uniquely pinned.
    """
    outer = geom.sample_outer_surface(n_outer, seed=seed + 1)
    cooling = geom.sample_cooling_channel(n_cooling, seed=seed + 2)
    initial = geom.sample_initial_condition(n_ic, seed=seed + 3)

    x = np.concatenate([outer["x"], cooling["x"], initial["x"]], axis=0)
    y = np.concatenate([outer["y"], cooling["y"], initial["y"]], axis=0)
    z = np.concatenate([outer["z"], cooling["z"], initial["z"]], axis=0)
    t = np.concatenate([outer["t"], cooling["t"], initial["t"]], axis=0)
    t_star = exact_blade_temp_star(x, y, z, t, alpha_star=DEFAULT_CONFIG.alpha_star)

    coords = np.concatenate([x, y, z, t], axis=1).astype(np.float32)
    return {
        "coords": torch.tensor(coords, dtype=torch.float32, device=device),
        "T_star": torch.tensor(t_star, dtype=torch.float32, device=device),
    }


def compute_inverse_loss(
    model: AeroTwinPINN,
    interior: Dict[str, torch.Tensor],
    boundary: Dict[str, torch.Tensor],
    sensor_coords: torch.Tensor,
    sensor_targets: torch.Tensor,
    w_sensor: float,
    w_bc: float,
    w_pde: float,
) -> Dict[str, torch.Tensor]:
    pde_out = compute_heat_residual(
        model,
        interior["x"],
        interior["y"],
        interior["z"],
        interior["t"],
    )
    loss_pde = pde_out["pde_loss"]

    sensor_pred = model(sensor_coords)
    loss_sensor = torch.mean((sensor_pred - sensor_targets) ** 2)

    bc_pred = model(boundary["coords"])
    loss_bc = torch.mean((bc_pred - boundary["T_star"]) ** 2)

    total = w_sensor * loss_sensor + w_bc * loss_bc + w_pde * loss_pde
    return {"total": total, "pde": loss_pde, "sensor": loss_sensor, "bc": loss_bc}


def _make_record(
    stage: str,
    step: int,
    losses: Dict[str, float],
    alpha_star_val: float,
    elapsed_sec: float,
) -> Dict[str, float]:
    true_alpha_star = DEFAULT_CONFIG.alpha_star
    alpha_phys = DEFAULT_CONFIG.to_physical_alpha(alpha_star_val)
    k_val = alpha_star_to_conductivity(alpha_star_val)
    rel_err_pct = abs(alpha_star_val - true_alpha_star) / true_alpha_star * 100.0
    delta_t = DEFAULT_CONFIG.t_gas - DEFAULT_CONFIG.t_cool
    sensor_rmse_k = (losses["sensor"] ** 0.5) * delta_t
    bc_rmse_k = (losses["bc"] ** 0.5) * delta_t

    return {
        "stage": stage,
        "step": int(step),
        "elapsed_sec": round(elapsed_sec, 2),
        "total": round(losses["total"], 6),
        "pde": round(losses["pde"], 6),
        "sensor": round(losses["sensor"], 6),
        "bc": round(losses["bc"], 6),
        "sensor_rmse_k": round(sensor_rmse_k, 2),
        "bc_rmse_k": round(bc_rmse_k, 2),
        "alpha_star": round(alpha_star_val, 6),
        "alpha_physical_m2_s": alpha_phys,
        "conductivity_w_mk": round(k_val, 4),
        "rel_error_pct": round(rel_err_pct, 3),
    }


def train_inverse_pinn(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"

    sensors_path = Path(args.sensors_path)
    if not sensors_path.exists() or args.regenerate_sensors:
        sensor_payload = generate_virtual_thermocouples(
            output_path=str(sensors_path),
            n_sensors=args.n_sensors,
            n_times=args.n_times,
            noise_k=args.noise_k,
            seed=args.sensor_seed,
        )
    else:
        with sensors_path.open("r", encoding="utf-8") as f:
            sensor_payload = json.load(f)

    samples = sensor_payload["samples"]
    sensor_coords = torch.tensor(
        np.stack([samples["x"], samples["y"], samples["z"], samples["t"]], axis=1),
        dtype=torch.float32,
        device=device,
    )
    sensor_targets = torch.tensor(
        np.array(samples["T_star_noisy"], dtype=np.float32)[:, None],
        dtype=torch.float32,
        device=device,
    )

    true_alpha_star = DEFAULT_CONFIG.alpha_star
    init_alpha_star = true_alpha_star * args.init_scale
    init_k = alpha_star_to_conductivity(init_alpha_star)

    print(
        f"[AeroTwin Inverse] Device: {device} | Smooth Tanh MLP "
        f"({args.hidden_layers}x{args.hidden_units})"
    )
    print(
        f"[AeroTwin Inverse] True  Inconel 718: alpha*={true_alpha_star:.4f} | "
        f"alpha={DEFAULT_CONFIG.alpha_physical:.3e} m^2/s | k={DEFAULT_CONFIG.thermal_conductivity:.2f} W/(m*K)"
    )
    print(
        f"[AeroTwin Inverse] Init  Guess ({args.init_scale:.2f}x): alpha*={init_alpha_star:.4f} | "
        f"k={init_k:.2f} W/(m*K) | Thermocouples: {sensor_coords.shape[0]} "
        f"(noise=±{sensor_payload['metadata']['noise_std_k']:.1f} K)"
    )

    model_kwargs = {
        "in_dim": 4,
        "hidden_layers": args.hidden_layers,
        "hidden_units": args.hidden_units,
        "out_dim": 1,
        "learn_alpha": True,
        "initial_alpha_star": init_alpha_star,
        "use_fourier": False,
    }
    model = AeroTwinPINN(**model_kwargs).to(device)

    geom = TurbineBladeGeometry()
    interior = _sample_interior_tensors(geom, args.n_interior, seed=args.seed, device=device)
    boundary = _sample_boundary_envelope(
        geom, args.n_outer, args.n_cooling, args.n_ic, seed=args.seed, device=device
    )

    net_params = [p for name, p in model.named_parameters() if name != "log_alpha_star"]
    alpha_params = [model.log_alpha_star]

    history: List[Dict[str, float]] = []
    start_time = time.perf_counter()

    with torch.no_grad():
        init_sensor_mse = float(torch.mean((model(sensor_coords) - sensor_targets) ** 2).item())
        init_bc_mse = float(torch.mean((model(boundary["coords"]) - boundary["T_star"]) ** 2).item())
    history.append(
        _make_record(
            stage="init",
            step=0,
            losses={"total": 0.0, "pde": 0.0, "sensor": init_sensor_mse, "bc": init_bc_mse},
            alpha_star_val=float(model.alpha_star.item()),
            elapsed_sec=0.0,
        )
    )

    # ------------------------------------------------------------------
    # Phase 1A: Envelope + Sensor Warmup (log_alpha_star frozen)
    # ------------------------------------------------------------------
    if args.warmup_epochs > 0:
        print(f"\n--- Phase 1A: Field Warmup ({args.warmup_epochs} epochs, alpha* frozen) ---")
        model.log_alpha_star.requires_grad_(False)
        opt_warm = torch.optim.Adam(net_params, lr=args.lr)

        for epoch in range(1, args.warmup_epochs + 1):
            opt_warm.zero_grad(set_to_none=True)
            losses = compute_inverse_loss(
                model,
                interior,
                boundary,
                sensor_coords,
                sensor_targets,
                args.w_sensor,
                args.w_bc,
                args.w_pde_warmup,
            )
            losses["total"].backward()
            nn.utils.clip_grad_norm_(net_params, max_norm=5.0)
            opt_warm.step()

            if epoch == 1 or epoch % args.log_every == 0 or epoch == args.warmup_epochs:
                loss_vals = {k: float(v.item()) for k, v in losses.items()}
                rec = _make_record(
                    "warmup",
                    epoch,
                    loss_vals,
                    float(model.alpha_star.item()),
                    time.perf_counter() - start_time,
                )
                history.append(rec)
                print(
                    f"Warmup [{epoch:4d}/{args.warmup_epochs}] | PDE: {rec['pde']:.5f} | "
                    f"Sensor: {rec['sensor_rmse_k']:5.2f} K | BC: {rec['bc_rmse_k']:5.2f} K | "
                    f"alpha*: {rec['alpha_star']:.4f} (frozen) | {rec['elapsed_sec']:.1f}s"
                )

    # ------------------------------------------------------------------
    # Phase 1B: Joint Inverse Discovery (Adam with separate alpha LR)
    # ------------------------------------------------------------------
    print(f"\n--- Phase 1B: Joint Inverse Adam ({args.adam_epochs} epochs, alpha* unlocked) ---")
    model.log_alpha_star.requires_grad_(True)
    opt_joint = torch.optim.Adam(
        [
            {"params": net_params, "lr": args.lr},
            {"params": alpha_params, "lr": args.alpha_lr},
        ]
    )
    t_max = max(args.adam_epochs, 1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        opt_joint,
        lr_lambda=lambda ep: 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * ep / t_max)),
    )

    for epoch in range(1, args.adam_epochs + 1):
        if args.resample_every > 0 and epoch > 1 and (epoch - 1) % args.resample_every == 0:
            interior = _sample_interior_tensors(
                geom, args.n_interior, seed=args.seed + 500 + epoch, device=device
            )

        opt_joint.zero_grad(set_to_none=True)
        losses = compute_inverse_loss(
            model,
            interior,
            boundary,
            sensor_coords,
            sensor_targets,
            args.w_sensor,
            args.w_bc,
            args.w_pde,
        )
        losses["total"].backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        opt_joint.step()
        scheduler.step()

        if epoch == 1 or epoch % args.log_every == 0 or epoch == args.adam_epochs:
            loss_vals = {k: float(v.item()) for k, v in losses.items()}
            rec = _make_record(
                "adam_inverse",
                args.warmup_epochs + epoch,
                loss_vals,
                float(model.alpha_star.item()),
                time.perf_counter() - start_time,
            )
            history.append(rec)
            print(
                f"Adam   [{epoch:4d}/{args.adam_epochs}] | PDE: {rec['pde']:.5f} | "
                f"Sensor: {rec['sensor_rmse_k']:5.2f} K | BC: {rec['bc_rmse_k']:5.2f} K | "
                f"alpha*: {rec['alpha_star']:.4f} | k: {rec['conductivity_w_mk']:5.2f} W/(m*K) | "
                f"Err: {rec['rel_error_pct']:5.2f}% | {rec['elapsed_sec']:.1f}s"
            )

    # ------------------------------------------------------------------
    # Phase 2: Joint L-BFGS Polish
    # ------------------------------------------------------------------
    if args.lbfgs_steps > 0:
        print(f"\n--- Phase 2: Joint L-BFGS Polish (max {args.lbfgs_steps} iterations) ---")
        lbfgs_interior = _sample_interior_tensors(
            geom, args.n_interior, seed=args.seed + 1999, device=device
        )
        lbfgs_boundary = _sample_boundary_envelope(
            geom, args.n_outer, args.n_cooling, args.n_ic, seed=args.seed + 1999, device=device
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
        base_step = args.warmup_epochs + args.adam_epochs

        def closure() -> torch.Tensor:
            lbfgs.zero_grad(set_to_none=True)
            losses = compute_inverse_loss(
                model,
                lbfgs_interior,
                lbfgs_boundary,
                sensor_coords,
                sensor_targets,
                args.w_sensor,
                args.w_bc,
                args.w_pde,
            )
            losses["total"].backward()
            state["evals"] += 1
            state["last_losses"] = {k: float(v.item()) for k, v in losses.items()}

            if state["evals"] == 1 or state["evals"] % 25 == 0:
                rec = _make_record(
                    "lbfgs_inverse",
                    base_step + state["evals"],
                    state["last_losses"],
                    float(model.alpha_star.item()),
                    time.perf_counter() - start_time,
                )
                history.append(rec)
                print(
                    f"L-BFGS [eval {state['evals']:4d}] | PDE: {rec['pde']:.6f} | "
                    f"Sensor: {rec['sensor_rmse_k']:5.2f} K | BC: {rec['bc_rmse_k']:5.2f} K | "
                    f"alpha*: {rec['alpha_star']:.4f} | k: {rec['conductivity_w_mk']:5.2f} W/(m*K) | "
                    f"Err: {rec['rel_error_pct']:5.2f}% | {rec['elapsed_sec']:.1f}s"
                )
            return losses["total"]

        lbfgs.step(closure)
        if state["last_losses"]:
            history.append(
                _make_record(
                    "lbfgs_final",
                    base_step + state["evals"],
                    state["last_losses"],
                    float(model.alpha_star.item()),
                    time.perf_counter() - start_time,
                )
            )

    total_time = time.perf_counter() - start_time
    final = history[-1]

    summary = {
        "device": device,
        "train_time_sec": round(total_time, 2),
        "init_scale": float(args.init_scale),
        "noise_std_k": float(sensor_payload["metadata"]["noise_std_k"]),
        "n_sensors": int(sensor_payload["metadata"]["n_sensors"]),
        "total_readings": int(sensor_coords.shape[0]),
        "true_alpha_star": true_alpha_star,
        "true_alpha_physical_m2_s": DEFAULT_CONFIG.alpha_physical,
        "true_conductivity_w_mk": DEFAULT_CONFIG.thermal_conductivity,
        "initial_alpha_star": init_alpha_star,
        "initial_conductivity_w_mk": round(init_k, 4),
        "recovered_alpha_star": final["alpha_star"],
        "recovered_alpha_physical_m2_s": final["alpha_physical_m2_s"],
        "recovered_conductivity_w_mk": final["conductivity_w_mk"],
        "relative_error_pct": final["rel_error_pct"],
        "final_sensor_rmse_k": final["sensor_rmse_k"],
        "final_bc_rmse_k": final["bc_rmse_k"],
        "final_pde_mse": final["pde"],
    }

    weights_dict = {
        "sensor": args.w_sensor,
        "bc": args.w_bc,
        "pde": args.w_pde,
        "pde_warmup": args.w_pde_warmup,
    }

    ckpt_path = Path(args.checkpoint_out)
    log_path = Path(args.log_out)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_kwargs": model_kwargs,
            "weights": weights_dict,
            "summary": summary,
        },
        ckpt_path,
    )

    with log_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "summary": summary,
                "model_kwargs": model_kwargs,
                "weights": weights_dict,
                "history": history,
            },
            f,
            indent=2,
        )

    print(f"\n=== AeroTwin Week 3 Inverse Discovery Complete ({total_time:.1f}s) ===")
    print(
        f"  True      : alpha* = {true_alpha_star:.4f} | "
        f"alpha = {DEFAULT_CONFIG.alpha_physical:.3e} m^2/s | k = {DEFAULT_CONFIG.thermal_conductivity:.2f} W/(m*K)"
    )
    print(
        f"  Initial   : alpha* = {init_alpha_star:.4f} | "
        f"k = {init_k:.2f} W/(m*K) ({abs(args.init_scale - 1.0) * 100:.0f}% off)"
    )
    print(
        f"  Recovered : alpha* = {final['alpha_star']:.4f} | "
        f"alpha = {final['alpha_physical_m2_s']:.3e} m^2/s | "
        f"k = {final['conductivity_w_mk']:.2f} W/(m*K) (Error: {final['rel_error_pct']:.2f}%)"
    )
    print(f"  Saved checkpoint -> {ckpt_path}")
    print(f"  Saved log        -> {log_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Week 3 Inverse Physics Discovery: recover Inconel 718 diffusivity & conductivity."
    )
    parser.add_argument(
        "--sensors-path", type=str, default="artifacts/exports/inverse_sensors.json"
    )
    parser.add_argument("--regenerate-sensors", action="store_true")
    parser.add_argument("--n-sensors", type=int, default=64)
    parser.add_argument("--n-times", type=int, default=20)
    parser.add_argument("--noise-k", type=float, default=5.0)
    parser.add_argument("--sensor-seed", type=int, default=2027)

    parser.add_argument(
        "--init-scale",
        type=float,
        default=0.60,
        help="Multiplier on true alpha* for initial guess (0.60 = -40%, 1.40 = +40%).",
    )
    parser.add_argument("--warmup-epochs", type=int, default=600)
    parser.add_argument("--adam-epochs", type=int, default=1200)
    parser.add_argument("--lbfgs-steps", type=int, default=400)
    parser.add_argument("--lr", type=float, default=2.0e-3)
    parser.add_argument("--alpha-lr", type=float, default=1.5e-2)
    parser.add_argument("--resample-every", type=int, default=400)
    parser.add_argument("--log-every", type=int, default=150)

    parser.add_argument("--n-interior", type=int, default=8000)
    parser.add_argument("--n-outer", type=int, default=2000)
    parser.add_argument("--n-cooling", type=int, default=1500)
    parser.add_argument("--n-ic", type=int, default=1500)

    parser.add_argument("--hidden-layers", type=int, default=4)
    parser.add_argument("--hidden-units", type=int, default=48)

    parser.add_argument("--w-sensor", type=float, default=50.0)
    parser.add_argument("--w-bc", type=float, default=500.0)
    parser.add_argument("--w-pde-warmup", type=float, default=0.0)
    parser.add_argument("--w-pde", type=float, default=2.0)

    parser.add_argument("--seed", type=int, default=108)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument(
        "--checkpoint-out", type=str, default="artifacts/checkpoints/inverse_pinn.pt"
    )
    parser.add_argument(
        "--log-out", type=str, default="artifacts/logs/inverse_discovery.json"
    )
    return parser.parse_args()


if __name__ == "__main__":
    train_inverse_pinn(parse_args())