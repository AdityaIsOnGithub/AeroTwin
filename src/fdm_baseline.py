import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from src.config import DEFAULT_CONFIG
from src.geometry import TurbineBladeGeometry


def build_blade_grid(
    geom: TurbineBladeGeometry,
    nx: int,
    ny: int,
    nz: int,
    y_min: float = 0.15,
    y_max: float = 0.85,
) -> Dict[str, np.ndarray]:
    """Construct a structured 3D Cartesian grid and immersed-boundary masks for the hollow blade."""
    x_1d = np.linspace(0.0, 1.0, nx, dtype=np.float32)
    y_1d = np.linspace(y_min, y_max, ny, dtype=np.float32)
    z_1d = np.linspace(0.0, 1.0, nz, dtype=np.float32)

    X, Y, Z = np.meshgrid(x_1d, y_1d, z_1d, indexing="ij")
    u, v = geom.global_to_local(X, Y, Z)

    in_chord = (u >= 0.0) & (u <= 1.0)
    yc = geom.camber_line(u)
    yt = geom.half_thickness(u)
    in_airfoil = in_chord & (np.abs(v - yc) <= yt)

    cool_dist_sq = ((u - geom.cfg.cool_u_center) / geom.cfg.cool_r_u) ** 2 + (
        (v - yc) / geom.cfg.cool_r_v
    ) ** 2
    in_cooling = in_airfoil & (cool_dist_sq < 1.0)
    in_solid = in_airfoil & (~in_cooling)
    outside_airfoil = ~in_airfoil

    steady_outer = geom.outer_surface_temp_star(
        np.clip(u, 0.0, 1.0), Z, t=None
    ).astype(np.float32)

    return {
        "x_1d": x_1d,
        "y_1d": y_1d,
        "z_1d": z_1d,
        "in_solid": in_solid,
        "in_cooling": in_cooling,
        "outside_airfoil": outside_airfoil,
        "steady_outer": steady_outer,
    }


def _frame_stats(temp_star_3d: np.ndarray, solid_mask: np.ndarray, time_sec: float) -> Dict[str, float]:
    solid_t_k = DEFAULT_CONFIG.to_physical_temp(temp_star_3d[solid_mask])
    overheat_pct = float(np.mean(solid_t_k > DEFAULT_CONFIG.overheat_threshold_k) * 100.0)
    return {
        "time_sec": round(time_sec, 3),
        "temp_mean_k": round(float(np.mean(solid_t_k)), 2),
        "temp_max_k": round(float(np.max(solid_t_k)), 2),
        "temp_min_k": round(float(np.min(solid_t_k)), 2),
        "overheat_pct": round(overheat_pct, 2),
    }


def run_fdm_baseline(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    geom = TurbineBladeGeometry()

    grid = build_blade_grid(geom, nx=args.nx, ny=args.ny, nz=args.nz)
    dx = float(grid["x_1d"][1] - grid["x_1d"][0])
    dy = float(grid["y_1d"][1] - grid["y_1d"][0])
    dz = float(grid["z_1d"][1] - grid["z_1d"][0])

    alpha_star = DEFAULT_CONFIG.alpha_star
    inv_dx2 = 1.0 / (dx * dx)
    inv_dy2 = 1.0 / (dy * dy)
    inv_dz2 = 1.0 / (dz * dz)

    dt_max = 1.0 / (2.0 * alpha_star * (inv_dx2 + inv_dy2 + inv_dz2))
    dt_star = args.cfl_safety * dt_max
    n_steps = int(np.ceil(1.0 / dt_star))
    dt_star = 1.0 / n_steps
    cfl_actual = dt_star / dt_max

    total_voxels = args.nx * args.ny * args.nz
    solid_voxels = int(np.sum(grid["in_solid"]))
    cooling_voxels = int(np.sum(grid["in_cooling"]))

    print(f"[AeroTwin FDM] Device: {device} | Grid: {args.nx}x{args.ny}x{args.nz} ({total_voxels:,} voxels)")
    print(f"[AeroTwin FDM] Solid wall voxels: {solid_voxels:,} | Cooling voxels: {cooling_voxels:,}")
    print(
        f"[AeroTwin FDM] dx={dx:.4f}, dy={dy:.4f}, dz={dz:.4f} | "
        f"dt*={dt_star:.2e} ({n_steps:,} steps, CFL={cfl_actual:.2f})"
    )

    # Move masks and fields to target device
    in_solid_inner = torch.tensor(grid["in_solid"][1:-1, 1:-1, 1:-1], dtype=torch.bool, device=device)
    in_cooling = torch.tensor(grid["in_cooling"], dtype=torch.bool, device=device)
    outside_airfoil = torch.tensor(grid["outside_airfoil"], dtype=torch.bool, device=device)
    steady_outer = torch.tensor(grid["steady_outer"], dtype=torch.float32, device=device)

    # Cold-start initial condition T*(x, y, z, 0) = 0 (650 K everywhere)
    T = torch.zeros((args.nx, args.ny, args.nz), dtype=torch.float32, device=device)
    T_next = torch.zeros_like(T)

    # Target snapshot indices (21 frames: t* = 0.00, 0.05, ..., 1.00)
    target_t_stars = np.linspace(0.0, 1.0, args.n_frames, dtype=np.float32)
    snapshot_steps = {
        int(round(float(ts) * n_steps)): idx for idx, ts in enumerate(target_t_stars)
    }
    frames_np = np.zeros((args.n_frames, args.nx, args.ny, args.nz), dtype=np.float32)
    frame_logs: List[Dict[str, float]] = [{} for _ in range(args.n_frames)]

    # Record t* = 0 frame
    frames_np[0] = T.cpu().numpy()
    frame_logs[0] = _frame_stats(frames_np[0], grid["in_solid"], 0.0)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    coeff = alpha_star * dt_star
    tau = geom.cfg.ignition_tau

    with torch.no_grad():
        for step in range(1, n_steps + 1):
            t_star = step * dt_star
            ramp = 1.0 - float(np.exp(-t_star / tau))

            # 3D 7-point central-difference Laplacian on interior slice
            lap = (
                (T[2:, 1:-1, 1:-1] - 2.0 * T[1:-1, 1:-1, 1:-1] + T[:-2, 1:-1, 1:-1]) * inv_dx2
                + (T[1:-1, 2:, 1:-1] - 2.0 * T[1:-1, 1:-1, 1:-1] + T[1:-1, :-2, 1:-1]) * inv_dy2
                + (T[1:-1, 1:-1, 2:] - 2.0 * T[1:-1, 1:-1, 1:-1] + T[1:-1, 1:-1, :-2]) * inv_dz2
            )

            T_next.copy_(T)
            updated_inner = T[1:-1, 1:-1, 1:-1] + coeff * lap
            T_next[1:-1, 1:-1, 1:-1] = torch.where(
                in_solid_inner, updated_inner, T[1:-1, 1:-1, 1:-1]
            )

            # Zero-flux Neumann on root (z=0) and tip (z=1) span faces
            T_next[:, :, 0] = T_next[:, :, 1]
            T_next[:, :, -1] = T_next[:, :, -2]

            # Enforce Dirichlet BCs: outer hot-gas skin & internal 650 K cooling passage
            T_next = torch.where(outside_airfoil, steady_outer * ramp, T_next)
            T_next = torch.where(in_cooling, 0.0, T_next)

            T, T_next = T_next, T

            if step in snapshot_steps:
                f_idx = snapshot_steps[step]
                arr = T.cpu().numpy()
                frames_np[f_idx] = arr
                stats = _frame_stats(arr, grid["in_solid"], t_star * DEFAULT_CONFIG.t_max)
                frame_logs[f_idx] = stats
                if f_idx % 4 == 0 or f_idx == args.n_frames - 1:
                    print(
                        f"  t = {stats['time_sec']:4.1f} s | Mean: {stats['temp_mean_k']:6.1f} K | "
                        f"Peak: {stats['temp_max_k']:6.1f} K | Min: {stats['temp_min_k']:5.1f} K | "
                        f"Overheat (>1100 K): {stats['overheat_pct']:5.1f}%"
                    )

    if device.type == "cuda":
        torch.cuda.synchronize()
    solve_time = time.perf_counter() - t0

    npz_path = Path(args.field_out)
    log_path = Path(args.log_out)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        npz_path,
        x_1d=grid["x_1d"],
        y_1d=grid["y_1d"],
        z_1d=grid["z_1d"],
        t_star_frames=target_t_stars,
        solid_mask=grid["in_solid"],
        temp_star_frames=frames_np,
    )

    summary = {
        "device": str(device),
        "grid_shape": [args.nx, args.ny, args.nz],
        "total_voxels": total_voxels,
        "solid_voxels": solid_voxels,
        "cooling_voxels": cooling_voxels,
        "spacing": {"dx": round(dx, 6), "dy": round(dy, 6), "dz": round(dz, 6)},
        "dt_star": dt_star,
        "n_steps": n_steps,
        "cfl_number": round(cfl_actual, 3),
        "solve_time_sec": round(solve_time, 3),
        "final_frame": frame_logs[-1],
        "frames": frame_logs,
    }
    with log_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[AeroTwin FDM] 3D numerical solve complete in {solve_time:.2f} s ({n_steps:,} steps)")
    print(f"[AeroTwin FDM] Saved 3D field -> {npz_path}")
    print(f"[AeroTwin FDM] Saved summary  -> {log_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Vectorized 3D Finite-Difference Heat Equation baseline for AeroTwin."
    )
    parser.add_argument("--nx", type=int, default=96)
    parser.add_argument("--ny", type=int, default=64)
    parser.add_argument("--nz", type=int, default=48)
    parser.add_argument("--n-frames", type=int, default=21)
    parser.add_argument("--cfl-safety", type=float, default=0.85)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument(
        "--field-out", type=str, default="artifacts/exports/fdm_reference_3d.npz"
    )
    parser.add_argument(
        "--log-out", type=str, default="artifacts/logs/fdm_baseline_summary.json"
    )
    return parser.parse_args()


if __name__ == "__main__":
    run_fdm_baseline(parse_args())