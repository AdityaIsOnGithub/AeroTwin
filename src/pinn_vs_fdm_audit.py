import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.config import DEFAULT_CONFIG
from src.fdm_baseline import build_blade_grid
from src.geometry import TurbineBladeGeometry
from src.model import AeroTwinPINN


def _load_forward_model(checkpoint_path: Path, device: torch.device) -> AeroTwinPINN:
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = AeroTwinPINN(**ckpt["model_kwargs"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def _predict_chunked(
    model: AeroTwinPINN,
    coords: torch.Tensor,
    batch_size: int,
) -> torch.Tensor:
    n_pts = coords.shape[0]
    if n_pts <= batch_size:
        return model(coords).squeeze(-1)
    outputs = []
    for start in range(0, n_pts, batch_size):
        outputs.append(model(coords[start : start + batch_size]).squeeze(-1))
    return torch.cat(outputs, dim=0)


def _benchmark_fdm_cpu(
    nx: int,
    ny: int,
    nz: int,
    n_steps_total: int,
    bench_steps: int,
    dt_star: float,
) -> Dict[str, float]:
    geom = TurbineBladeGeometry()
    grid = build_blade_grid(geom, nx=nx, ny=ny, nz=nz)
    dx = float(grid["x_1d"][1] - grid["x_1d"][0])
    dy = float(grid["y_1d"][1] - grid["y_1d"][0])
    dz = float(grid["z_1d"][1] - grid["z_1d"][0])

    inv_dx2 = 1.0 / (dx * dx)
    inv_dy2 = 1.0 / (dy * dy)
    inv_dz2 = 1.0 / (dz * dz)
    coeff = DEFAULT_CONFIG.alpha_star * dt_star
    tau = geom.cfg.ignition_tau

    in_solid_inner = torch.tensor(grid["in_solid"][1:-1, 1:-1, 1:-1], dtype=torch.bool)
    in_cooling = torch.tensor(grid["in_cooling"], dtype=torch.bool)
    outside_airfoil = torch.tensor(grid["outside_airfoil"], dtype=torch.bool)
    steady_outer = torch.tensor(grid["steady_outer"], dtype=torch.float32)

    T = torch.zeros((nx, ny, nz), dtype=torch.float32)
    T_next = torch.zeros_like(T)

    def _step(step_idx: int) -> None:
        nonlocal T, T_next
        t_star = step_idx * dt_star
        ramp = 1.0 - float(np.exp(-t_star / tau))
        lap = (
            (T[2:, 1:-1, 1:-1] - 2.0 * T[1:-1, 1:-1, 1:-1] + T[:-2, 1:-1, 1:-1]) * inv_dx2
            + (T[1:-1, 2:, 1:-1] - 2.0 * T[1:-1, 1:-1, 1:-1] + T[1:-1, :-2, 1:-1]) * inv_dy2
            + (T[1:-1, 1:-1, 2:] - 2.0 * T[1:-1, 1:-1, 1:-1] + T[1:-1, 1:-1, :-2]) * inv_dz2
        )
        T_next.copy_(T)
        updated = T[1:-1, 1:-1, 1:-1] + coeff * lap
        T_next[1:-1, 1:-1, 1:-1] = torch.where(in_solid_inner, updated, T[1:-1, 1:-1, 1:-1])
        T_next[:, :, 0] = T_next[:, :, 1]
        T_next[:, :, -1] = T_next[:, :, -2]
        T_next = torch.where(outside_airfoil, steady_outer * ramp, T_next)
        T_next = torch.where(in_cooling, 0.0, T_next)
        T, T_next = T_next, T

    with torch.no_grad():
        for i in range(1, 11):
            _step(i)
        t0 = time.perf_counter()
        for i in range(11, 11 + bench_steps):
            _step(i)
        elapsed = time.perf_counter() - t0

    ms_per_step = (elapsed / bench_steps) * 1000.0
    est_total_sec = (elapsed / bench_steps) * n_steps_total
    return {
        "bench_steps": bench_steps,
        "bench_elapsed_sec": round(elapsed, 3),
        "ms_per_step": round(ms_per_step, 4),
        "est_total_solve_sec": round(est_total_sec, 2),
    }


def _benchmark_pinn_inference(
    model: AeroTwinPINN,
    xyz_solid: torch.Tensor,
    t_stars: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> Tuple[np.ndarray, float, float]:
    n_solid = xyz_solid.shape[0]
    n_frames = len(t_stars)

    single_t = torch.full((n_solid, 1), float(t_stars[-1]), dtype=torch.float32, device=device)
    single_coords = torch.cat([xyz_solid, single_t], dim=1)

    all_coords_list = []
    for ts in t_stars:
        t_col = torch.full((n_solid, 1), float(ts), dtype=torch.float32, device=device)
        all_coords_list.append(torch.cat([xyz_solid, t_col], dim=1))
    all_coords = torch.cat(all_coords_list, dim=0)

    with torch.no_grad():
        for _ in range(3):
            _ = _predict_chunked(model, single_coords, batch_size)
        if device.type == "cuda":
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        single_reps = 20
        for _ in range(single_reps):
            _ = _predict_chunked(model, single_coords, batch_size)
        if device.type == "cuda":
            torch.cuda.synchronize()
        single_frame_ms = ((time.perf_counter() - t0) / single_reps) * 1000.0

        t1 = time.perf_counter()
        full_reps = 5
        preds_all = None
        for _ in range(full_reps):
            preds_all = _predict_chunked(model, all_coords, batch_size)
        if device.type == "cuda":
            torch.cuda.synchronize()
        full_21f_ms = ((time.perf_counter() - t1) / full_reps) * 1000.0

    preds_np = preds_all.detach().cpu().numpy().reshape(n_frames, n_solid)
    return preds_np, single_frame_ms, full_21f_ms


def _plot_comparison(
    per_frame: List[Dict[str, float]],
    perf: Dict[str, float],
    acc: Dict[str, float],
    out_path: Path,
) -> None:
    cream_bg = "#F6F3EA"
    card_bg = "#FCFBF7"
    forest = "#154333"
    gold = "#B07D2B"
    indigo = "#242947"
    sage = "#5B7A6B"
    muted_red = "#9E3B33"
    grid_color = "#DCD6C8"

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#B8B0A0",
            "axes.linewidth": 0.9,
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=180)
    fig.patch.set_facecolor(cream_bg)

    times = [r["time_sec"] for r in per_frame]
    fdm_mean = [r["fdm_mean_k"] for r in per_frame]
    pinn_mean = [r["pinn_mean_k"] for r in per_frame]
    fdm_max = [r["fdm_max_k"] for r in per_frame]
    pinn_max = [r["pinn_max_k"] for r in per_frame]
    rmse_vals = [r["rmse_k"] for r in per_frame]

    ax1.set_facecolor(card_bg)
    ax1.plot(times, fdm_max, color=muted_red, linewidth=2.2, label="3D FDM Peak Temp")
    ax1.plot(
        times,
        pinn_max,
        color=gold,
        linewidth=2.0,
        linestyle="--",
        marker="o",
        markersize=3.4,
        label="PINN Peak Temp",
    )
    ax1.plot(times, fdm_mean, color=indigo, linewidth=2.2, label="3D FDM Mean Temp")
    ax1.plot(
        times,
        pinn_mean,
        color=forest,
        linewidth=2.0,
        linestyle="--",
        marker="s",
        markersize=3.4,
        label="PINN Mean Temp",
    )
    ax1.axhline(
        DEFAULT_CONFIG.overheat_threshold_k,
        color="#8D8576",
        linestyle=":",
        linewidth=1.2,
        label="1,100 K Overheat Limit",
    )

    ax1_r = ax1.twinx()
    ax1_r.fill_between(times, 0, rmse_vals, color=sage, alpha=0.16, label="Volumetric RMSE (K)")
    ax1_r.plot(times, rmse_vals, color=sage, linewidth=1.3, alpha=0.85)
    ax1_r.set_ylabel("Volumetric RMSE  [K]", fontsize=9.8, color=sage)
    ax1_r.tick_params(axis="y", colors=sage, labelsize=8.8)
    ax1_r.set_ylim(0.0, max(rmse_vals) * 2.6)
    ax1_r.spines["top"].set_visible(False)

    ax1.set_title(
        f"3D Transient Thermal Fidelity (34,990 Solid Voxels · Steady RMSE {acc['steady_state_rmse_k']:.1f} K)",
        fontsize=10.8,
        fontweight="bold",
        color=indigo,
        pad=10,
    )
    ax1.set_xlabel("Physical Time  [s]", fontsize=10, color=indigo)
    ax1.set_ylabel("Blade Temperature  [K]", fontsize=10, color=indigo)
    ax1.set_ylim(600, 1430)
    ax1.grid(True, linestyle="-", alpha=0.55, color=grid_color)
    ax1.legend(loc="lower right", frameon=True, facecolor=card_bg, edgecolor="#D0C9B8", fontsize=8.0)

    ax2.set_facecolor(card_bg)
    labels = [
        "PINN Single Frame\n(35k 3D pts, GPU)",
        "PINN Full 21 Frames\n(735k 3D pts, GPU)",
        "3D FDM Baseline\n(14.6k steps, GPU)",
        "3D FDM Baseline\n(14.6k steps, CPU*)",
    ]
    times_ms = [
        perf["pinn_single_frame_ms"],
        perf["pinn_full_21_frames_ms"],
        perf["fdm_gpu_solve_sec"] * 1000.0,
        perf["fdm_cpu_est_solve_sec"] * 1000.0,
    ]
    colors = [forest, sage, gold, indigo]
    x_pos = np.arange(len(labels))
    bars = ax2.bar(x_pos, times_ms, width=0.52, color=colors, edgecolor=indigo, linewidth=0.9, zorder=3)
    ax2.set_yscale("log")

    annotations = [
        f"{perf['pinn_single_frame_ms']:.1f} ms\n({perf['speedup_single_frame_vs_fdm_gpu']:.0f}x vs GPU FDM)",
        f"{perf['pinn_full_21_frames_ms']:.1f} ms\n({perf['speedup_full_21f_vs_fdm_gpu']:.0f}x vs GPU FDM)",
        f"{perf['fdm_gpu_solve_sec']:.2f} s\n(Measured CUDA)",
        f"{perf['fdm_cpu_est_solve_sec']:.1f} s\n({perf['speedup_full_21f_vs_fdm_cpu']:.0f}x slower than PINN)",
    ]
    for bar, note in zip(bars, annotations):
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            h * 1.28,
            note,
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color=indigo,
        )

    ax2.set_title(
        "Wall-Clock Inference vs. 3D Numerical Stepping (Log Scale)",
        fontsize=10.8,
        fontweight="bold",
        color=indigo,
        pad=10,
    )
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(labels, fontsize=8.6, color=indigo)
    ax2.set_ylabel("Wall-Clock Runtime  [ms, log scale]", fontsize=10, color=indigo)
    ax2.set_ylim(min(times_ms) * 0.35, max(times_ms) * 8.0)
    ax2.grid(True, axis="y", which="both", linestyle="-", alpha=0.45, color=grid_color, zorder=0)

    fig.suptitle(
        "AeroTwin Week 4 — Forward 3D PINN vs. Finite-Difference Numerical Audit (Inconel 718 NACA 2418)",
        fontsize=12.6,
        fontweight="bold",
        color=indigo,
        y=0.98,
    )
    fig.text(
        0.985,
        0.015,
        f"*CPU FDM time extrapolated from {perf['fdm_cpu_bench_steps']} measured 96×64×48 steps ({perf['fdm_cpu_ms_per_step']:.2f} ms/step).",
        ha="right",
        fontsize=7.8,
        color="#5A554A",
    )
    fig.tight_layout(rect=[0.0, 0.03, 1.0, 0.93])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, facecolor=cream_bg)
    plt.close(fig)


def run_pinn_vs_fdm_audit(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    ckpt_path = Path(args.checkpoint)
    fdm_npz_path = Path(args.fdm_npz)
    fdm_summary_path = Path(args.fdm_summary)

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing forward PINN checkpoint: {ckpt_path}")
    if not fdm_npz_path.exists() or not fdm_summary_path.exists():
        raise FileNotFoundError(
            "Missing FDM baseline outputs. Run `python -m src.fdm_baseline` first."
        )

    fdm_summary = json.loads(fdm_summary_path.read_text(encoding="utf-8"))
    npz = np.load(fdm_npz_path)
    x_1d = npz["x_1d"]
    y_1d = npz["y_1d"]
    z_1d = npz["z_1d"]
    t_stars = npz["t_star_frames"]
    solid_mask = npz["solid_mask"].astype(bool)
    fdm_frames_star = npz["temp_star_frames"]

    X, Y, Z = np.meshgrid(x_1d, y_1d, z_1d, indexing="ij")
    xyz_np = np.stack([X[solid_mask], Y[solid_mask], Z[solid_mask]], axis=1).astype(np.float32)
    xyz_solid = torch.tensor(xyz_np, dtype=torch.float32, device=device)

    n_frames = len(t_stars)
    n_solid = xyz_np.shape[0]
    total_pts = n_frames * n_solid

    print(
        f"[AeroTwin Audit] Evaluating {ckpt_path} on {device} against "
        f"{n_solid:,} solid FDM voxels x {n_frames} frames ({total_pts:,} points)"
    )

    model = _load_forward_model(ckpt_path, device)
    pinn_star, single_frame_ms, full_21f_ms = _benchmark_pinn_inference(
        model=model,
        xyz_solid=xyz_solid,
        t_stars=t_stars,
        batch_size=args.batch_size,
        device=device,
    )

    fdm_solid_star = np.stack([fdm_frames_star[i][solid_mask] for i in range(n_frames)], axis=0)
    fdm_k = DEFAULT_CONFIG.to_physical_temp(fdm_solid_star)
    pinn_k = DEFAULT_CONFIG.to_physical_temp(pinn_star)
    diff_k = pinn_k - fdm_k
    abs_diff_k = np.abs(diff_k)

    per_frame: List[Dict[str, float]] = []
    for i in range(n_frames):
        t_sec = float(t_stars[i]) * DEFAULT_CONFIG.t_max
        f_k = fdm_k[i]
        p_k = pinn_k[i]
        err = p_k - f_k
        rmse = float(np.sqrt(np.mean(err ** 2)))
        mae = float(np.mean(np.abs(err)))
        rel_l2 = float(np.linalg.norm(err) / max(np.linalg.norm(f_k), 1e-6) * 100.0)
        fdm_ov = float(np.mean(f_k > DEFAULT_CONFIG.overheat_threshold_k) * 100.0)
        pinn_ov = float(np.mean(p_k > DEFAULT_CONFIG.overheat_threshold_k) * 100.0)
        per_frame.append(
            {
                "time_sec": round(t_sec, 3),
                "fdm_mean_k": round(float(np.mean(f_k)), 2),
                "pinn_mean_k": round(float(np.mean(p_k)), 2),
                "fdm_max_k": round(float(np.max(f_k)), 2),
                "pinn_max_k": round(float(np.max(p_k)), 2),
                "fdm_overheat_pct": round(fdm_ov, 2),
                "pinn_overheat_pct": round(pinn_ov, 2),
                "rmse_k": round(rmse, 2),
                "mae_k": round(mae, 2),
                "rel_l2_pct": round(rel_l2, 3),
            }
        )

    overall_rmse = float(np.sqrt(np.mean(diff_k ** 2)))
    overall_mae = float(np.mean(abs_diff_k))
    overall_p95 = float(np.percentile(abs_diff_k, 95))
    overall_max = float(np.max(abs_diff_k))
    overall_rel_l2 = float(np.linalg.norm(diff_k) / max(np.linalg.norm(fdm_k), 1e-6) * 100.0)

    steady_err = diff_k[-1]
    steady_rmse = float(np.sqrt(np.mean(steady_err ** 2)))
    steady_mae = float(np.mean(np.abs(steady_err)))
    steady_rel_l2 = float(np.linalg.norm(steady_err) / max(np.linalg.norm(fdm_k[-1]), 1e-6) * 100.0)

    nx, ny, nz = fdm_summary["grid_shape"]
    print(f"[AeroTwin Audit] Benchmarking 3D FDM stencil on CPU ({args.cpu_bench_steps} steps)...")
    cpu_bench = _benchmark_fdm_cpu(
        nx=nx,
        ny=ny,
        nz=nz,
        n_steps_total=fdm_summary["n_steps"],
        bench_steps=args.cpu_bench_steps,
        dt_star=fdm_summary["dt_star"],
    )

    fdm_gpu_sec = float(fdm_summary["solve_time_sec"])
    fdm_cpu_sec = float(cpu_bench["est_total_solve_sec"])
    pinn_full_sec = full_21f_ms / 1000.0
    pinn_single_sec = single_frame_ms / 1000.0

    accuracy_summary = {
        "overall_rmse_k": round(overall_rmse, 2),
        "overall_mae_k": round(overall_mae, 2),
        "overall_p95_abs_err_k": round(overall_p95, 2),
        "overall_max_abs_err_k": round(overall_max, 2),
        "overall_rel_l2_pct": round(overall_rel_l2, 3),
        "steady_state_rmse_k": round(steady_rmse, 2),
        "steady_state_mae_k": round(steady_mae, 2),
        "steady_state_rel_l2_pct": round(steady_rel_l2, 3),
        "fdm_steady_mean_k": per_frame[-1]["fdm_mean_k"],
        "pinn_steady_mean_k": per_frame[-1]["pinn_mean_k"],
        "fdm_steady_peak_k": per_frame[-1]["fdm_max_k"],
        "pinn_steady_peak_k": per_frame[-1]["pinn_max_k"],
        "fdm_steady_overheat_pct": per_frame[-1]["fdm_overheat_pct"],
        "pinn_steady_overheat_pct": per_frame[-1]["pinn_overheat_pct"],
        "overheat_delta_pct": round(
            abs(per_frame[-1]["pinn_overheat_pct"] - per_frame[-1]["fdm_overheat_pct"]), 2
        ),
    }

    performance_benchmark = {
        "pinn_device": str(device),
        "pinn_single_frame_ms": round(single_frame_ms, 3),
        "pinn_full_21_frames_ms": round(full_21f_ms, 3),
        "pinn_throughput_pts_per_sec": int(round(total_pts / max(pinn_full_sec, 1e-6))),
        "fdm_gpu_solve_sec": round(fdm_gpu_sec, 3),
        "fdm_cpu_est_solve_sec": round(fdm_cpu_sec, 2),
        "fdm_cpu_bench_steps": cpu_bench["bench_steps"],
        "fdm_cpu_ms_per_step": cpu_bench["ms_per_step"],
        "speedup_single_frame_vs_fdm_gpu": round(fdm_gpu_sec / max(pinn_single_sec, 1e-6), 1),
        "speedup_full_21f_vs_fdm_gpu": round(fdm_gpu_sec / max(pinn_full_sec, 1e-6), 1),
        "speedup_single_frame_vs_fdm_cpu": round(fdm_cpu_sec / max(pinn_single_sec, 1e-6), 1),
        "speedup_full_21f_vs_fdm_cpu": round(fdm_cpu_sec / max(pinn_full_sec, 1e-6), 1),
    }

    payload = {
        "checkpoint": str(ckpt_path),
        "fdm_grid_shape": fdm_summary["grid_shape"],
        "fdm_steps": fdm_summary["n_steps"],
        "solid_voxels": n_solid,
        "n_frames": n_frames,
        "total_spatiotemporal_points": total_pts,
        "accuracy_summary": accuracy_summary,
        "performance_benchmark": performance_benchmark,
        "per_frame": per_frame,
    }

    log_out = Path(args.log_out)
    log_out.parent.mkdir(parents=True, exist_ok=True)
    with log_out.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    plot_out = Path(args.plot_out)
    _plot_comparison(per_frame, performance_benchmark, accuracy_summary, plot_out)

    print("\n=== AeroTwin Week 4: PINN vs. 3D FDM Comparative Audit ===")
    print(
        f"  Overall 3D Volume (735k pts): RMSE = {accuracy_summary['overall_rmse_k']:.2f} K | "
        f"MAE = {accuracy_summary['overall_mae_k']:.2f} K | Rel L2 = {accuracy_summary['overall_rel_l2_pct']:.2f}%"
    )
    print(
        f"  Steady State (t = 10.0 s)   : RMSE = {accuracy_summary['steady_state_rmse_k']:.2f} K | "
        f"MAE = {accuracy_summary['steady_state_mae_k']:.2f} K | Rel L2 = {accuracy_summary['steady_state_rel_l2_pct']:.2f}%"
    )
    print(
        f"  Steady Mean / Peak (FDM vs PINN): "
        f"{accuracy_summary['fdm_steady_mean_k']:.1f} vs {accuracy_summary['pinn_steady_mean_k']:.1f} K | "
        f"{accuracy_summary['fdm_steady_peak_k']:.1f} vs {accuracy_summary['pinn_steady_peak_k']:.1f} K"
    )
    print(
        f"  Overheat >1100 K (FDM vs PINN)  : "
        f"{accuracy_summary['fdm_steady_overheat_pct']:.1f}% vs {accuracy_summary['pinn_steady_overheat_pct']:.1f}% "
        f"(delta {accuracy_summary['overheat_delta_pct']:.1f}%)"
    )
    print(
        f"  PINN Inference (GPU): {performance_benchmark['pinn_single_frame_ms']:.2f} ms/frame | "
        f"{performance_benchmark['pinn_full_21_frames_ms']:.2f} ms full 21 frames "
        f"({performance_benchmark['pinn_throughput_pts_per_sec']:,} pts/s)"
    )
    print(
        f"  Speedup vs 3D FDM GPU ({fdm_gpu_sec:.2f} s): "
        f"{performance_benchmark['speedup_full_21f_vs_fdm_gpu']:.1f}x (21f) | "
        f"{performance_benchmark['speedup_single_frame_vs_fdm_gpu']:.1f}x (1f)"
    )
    print(
        f"  Speedup vs 3D FDM CPU ({fdm_cpu_sec:.1f} s): "
        f"{performance_benchmark['speedup_full_21f_vs_fdm_cpu']:.1f}x (21f) | "
        f"{performance_benchmark['speedup_single_frame_vs_fdm_cpu']:.1f}x (1f)"
    )
    print(f"  Saved audit JSON -> {log_out}")
    print(f"  Saved audit plot -> {plot_out}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare Forward 3D Heat PINN accuracy and wall-clock speed against 3D FDM baseline."
    )
    parser.add_argument("--checkpoint", type=str, default="artifacts/checkpoints/forward_pinn.pt")
    parser.add_argument("--fdm-npz", type=str, default="artifacts/exports/fdm_reference_3d.npz")
    parser.add_argument("--fdm-summary", type=str, default="artifacts/logs/fdm_baseline_summary.json")
    parser.add_argument("--batch-size", type=int, default=65536)
    parser.add_argument("--cpu-bench-steps", type=int, default=200)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--log-out", type=str, default="artifacts/logs/pinn_vs_fdm_audit.json")
    parser.add_argument(
        "--plot-out", type=str, default="artifacts/plots/pinn_vs_fdm_comparison.png"
    )
    return parser.parse_args()


if __name__ == "__main__":
    run_pinn_vs_fdm_audit(parse_args())