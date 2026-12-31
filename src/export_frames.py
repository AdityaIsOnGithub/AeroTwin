import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from src.config import DEFAULT_CONFIG
from src.geometry import TurbineBladeGeometry
from src.model import AeroTwinPINN
from src.pde_heat import compute_heat_residual


def export_webgl_assets(args: argparse.Namespace) -> None:
    start_time = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = AeroTwinPINN(**ckpt["model_kwargs"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # 1. Build structured 3D turbine blade surface mesh
    geom = TurbineBladeGeometry()
    verts, faces = geom.generate_surface_mesh(n_chord=args.n_chord, n_span=args.n_span)
    n_verts = int(verts.shape[0])
    n_faces = int(faces.shape[0])

    # Preload fixed spatial vertex coordinates on target device
    x_v = torch.tensor(verts[:, 0:1], dtype=torch.float32, device=device)
    y_v = torch.tensor(verts[:, 1:2], dtype=torch.float32, device=device)
    z_v = torch.tensor(verts[:, 2:3], dtype=torch.float32, device=device)

    # 2. Evaluate PINN (Temperature, Thermal Gradient, PDE Residual) across 0..10s timeline
    t_star_grid = np.linspace(0.0, 1.0, args.n_frames)
    frames: List[Dict] = []

    global_temp_min = float("inf")
    global_temp_max = float("-inf")
    global_grad_max = 0.0
    global_res_max = 0.0
    all_abs_res: List[np.ndarray] = []

    for frame_idx, t_val in enumerate(t_star_grid):
        t_v = torch.full((n_verts, 1), float(t_val), dtype=torch.float32, device=device)

        out = compute_heat_residual(model, x_v, y_v, z_v, t_v)

        t_star_np = out["T_star"].detach().cpu().numpy().ravel()
        grad_star_np = out["grad_norm_star"].detach().cpu().numpy().ravel()
        abs_res_np = out["residual"].detach().abs().cpu().numpy().ravel()
        all_abs_res.append(abs_res_np)

        temp_k = DEFAULT_CONFIG.to_physical_temp(t_star_np)
        grad_k_per_m = DEFAULT_CONFIG.to_physical_grad_norm(grad_star_np)

        t_min = float(np.min(temp_k))
        t_max = float(np.max(temp_k))
        t_mean = float(np.mean(temp_k))
        g_max = float(np.max(grad_k_per_m))
        r_mean = float(np.mean(abs_res_np))
        r_max = float(np.max(abs_res_np))
        overheat_pct = float(np.mean(temp_k > DEFAULT_CONFIG.overheat_threshold_k) * 100.0)

        global_temp_min = min(global_temp_min, t_min)
        global_temp_max = max(global_temp_max, t_max)
        global_grad_max = max(global_grad_max, g_max)
        global_res_max = max(global_res_max, r_max)

        frames.append(
            {
                "frame": frame_idx,
                "t_star": round(float(t_val), 4),
                "time_sec": round(float(t_val * args.t_max_sec), 2),
                "stats": {
                    "temp_min_k": round(t_min, 1),
                    "temp_mean_k": round(t_mean, 1),
                    "temp_max_k": round(t_max, 1),
                    "overheat_pct": round(overheat_pct, 2),
                    "grad_max_k_per_m": round(g_max, 1),
                    "mean_abs_residual": round(r_mean, 5),
                },
                "temp_k": [round(float(v), 1) for v in temp_k],
                "grad_k_per_m": [round(float(v), 0) for v in grad_k_per_m],
                "abs_residual": [round(float(v), 4) for v in abs_res_np],
            }
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mesh_path = out_dir / "blade_mesh.json"
    frames_path = out_dir / "thermal_frames.json"

    mesh_payload = {
        "geometry": "Hollow Twisted NACA 2418 Gas-Turbine Blade",
        "material": "Inconel 718",
        "vertex_count": n_verts,
        "face_count": n_faces,
        "bounds": {
            "min": [round(float(v), 4) for v in verts.min(axis=0)],
            "max": [round(float(v), 4) for v in verts.max(axis=0)],
        },
        "physics": {
            "t_cool_k": DEFAULT_CONFIG.t_cool,
            "t_gas_k": DEFAULT_CONFIG.t_gas,
            "overheat_threshold_k": DEFAULT_CONFIG.overheat_threshold_k,
            "alpha_physical_m2_s": DEFAULT_CONFIG.alpha_physical,
            "t_max_sec": args.t_max_sec,
        },
        "vertices": [[round(float(c), 5) for c in row] for row in verts],
        "faces": faces.tolist(),
    }

    global_res_p95 = float(np.percentile(np.concatenate(all_abs_res), 95))

    frames_payload = {
        "checkpoint": str(ckpt_path),
        "device": device,
        "vertex_count": n_verts,
        "frame_count": args.n_frames,
        "t_max_sec": args.t_max_sec,
        "global_ranges": {
            "temp_k": [round(global_temp_min, 1), round(global_temp_max, 1)],
            "grad_k_per_m": [0.0, round(global_grad_max, 1)],
            "abs_residual": [0.0, round(global_res_max, 4)],
            "abs_residual_p95": round(global_res_p95, 4),
        },
        "frames": frames,
    }

    # Compact JSON separators keep multi-frame WebGL bundles lightweight for GitHub & Vercel
    with mesh_path.open("w", encoding="utf-8") as f:
        json.dump(mesh_payload, f, separators=(",", ":"))
    with frames_path.open("w", encoding="utf-8") as f:
        json.dump(frames_payload, f, separators=(",", ":"))

    elapsed = time.perf_counter() - start_time
    mesh_kb = mesh_path.stat().st_size / 1024.0
    frames_kb = frames_path.stat().st_size / 1024.0

    print(f"\n[AeroTwin] Exported WebGL dataset on {device} in {elapsed:.2f}s")
    print(f"[AeroTwin] Mesh   -> {mesh_path} ({n_verts} verts, {n_faces} faces, {mesh_kb:.1f} KB)")
    print(f"[AeroTwin] Frames -> {frames_path} ({args.n_frames} frames, {frames_kb:.1f} KB)")
    print(
        f"[AeroTwin] Surface Temp Range: {global_temp_min:.1f} K -> {global_temp_max:.1f} K "
        f"| Max |grad T|: {global_grad_max:,.1f} K/m "
        f"| Final Frame Mean |R|: {frames[-1]['stats']['mean_abs_residual']:.5f}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export 3D blade mesh and PINN time-series frames for Three.js.")
    parser.add_argument("--checkpoint", type=str, default="artifacts/checkpoints/forward_pinn.pt")
    parser.add_argument("--out-dir", type=str, default="artifacts/exports")
    parser.add_argument("--n-chord", type=int, default=40)
    parser.add_argument("--n-span", type=int, default=28)
    parser.add_argument("--n-frames", type=int, default=21)
    parser.add_argument("--t-max-sec", type=float, default=10.0)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    export_webgl_assets(parse_args())