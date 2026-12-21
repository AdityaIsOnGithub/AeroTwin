import argparse
import json
from pathlib import Path
from typing import Dict

import numpy as np

from src.config import DEFAULT_CONFIG
from src.geometry import TurbineBladeGeometry


def exact_blade_temp_star(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    t: np.ndarray,
    alpha_star: float = DEFAULT_CONFIG.alpha_star,
) -> np.ndarray:
    """
    Exact analytical 3D transient solution to dT*/dt* = alpha* (T*_xx + T*_yy + T*_zz)
    on the hollow twisted NACA 2418 blade domain for true Inconel 718 diffusivity.

    Spatial wavenumbers are scaled to the blade's 5.5:1 aspect ratio so chord/span
    curvatures carry high SNR (>25x above ±5 K sensor noise) across the 0-10 s window.
    """
    # Exact 3D harmonic steady-state base (Laplacian identically zero)
    steady = (
        0.68
        - 0.16 * (x - 0.5)
        + 0.14 * (z - 0.5)
        + 0.30 * (y - 0.5) * (z - 0.5)
    )

    # Mode 1: ||k1||^2 = 2.4^2 + 0.6^2 + 2.0^2 = 10.12 -> lam1 = 3.2384
    k1_sq = 2.4**2 + 0.6**2 + 2.0**2
    lam1 = alpha_star * k1_sq
    mode1 = (
        np.sin(2.4 * x + 0.2)
        * np.cos(0.6 * (y - 0.5))
        * np.cos(2.0 * z + 0.1)
        * np.exp(-lam1 * t)
    )

    # Mode 2: ||k2||^2 = 1.8^2 + 0.8^2 + 1.6^2 = 6.44 -> lam2 = 2.0608
    k2_sq = 1.8**2 + 0.8**2 + 1.6**2
    lam2 = alpha_star * k2_sq
    mode2 = (
        np.cos(1.8 * x + 0.3)
        * np.sin(0.8 * y + 0.4)
        * np.sin(1.6 * z + 0.2)
        * np.exp(-lam2 * t)
    )

    return (steady - 0.36 * mode1 - 0.22 * mode2).astype(np.float32)


def generate_virtual_thermocouples(
    output_path: str = "artifacts/exports/inverse_sensors.json",
    n_sensors: int = 64,
    n_times: int = 20,
    noise_k: float = 5.0,
    seed: int = 2027,
) -> Dict:
    """
    Generate sparse, noisy virtual thermocouple measurements strictly inside the solid
    NACA 2418 Inconel 718 blade wall from the exact 3D transient Heat Equation solution.
    """
    out_path = Path(output_path)
    geom = TurbineBladeGeometry()
    rng = np.random.default_rng(seed)

    # 1. Fixed 3D spatial locations strictly inside the solid blade wall (LHS)
    spatial = geom.sample_interior(n_points=n_sensors, seed=seed, use_lhs=True)
    x_s = spatial["x"][:, 0]
    y_s = spatial["y"][:, 0]
    z_s = spatial["z"][:, 0]
    u_s, v_s = geom.global_to_local(x_s, y_s, z_s)

    # 2. Uniformly spaced transient timestamps across the full 0-10 s window
    t_steps = np.linspace(0.0, 1.0, n_times, dtype=np.float32)

    # 3. Spatiotemporal grid (n_sensors * n_times)
    x_all = np.repeat(x_s, n_times).astype(np.float32)
    y_all = np.repeat(y_s, n_times).astype(np.float32)
    z_all = np.repeat(z_s, n_times).astype(np.float32)
    t_all = np.tile(t_steps, n_sensors).astype(np.float32)

    t_star_clean = exact_blade_temp_star(
        x_all, y_all, z_all, t_all, alpha_star=DEFAULT_CONFIG.alpha_star
    )
    temp_clean_k = DEFAULT_CONFIG.to_physical_temp(t_star_clean).astype(np.float32)

    if noise_k > 0.0:
        noise = rng.normal(0.0, noise_k, size=temp_clean_k.shape).astype(np.float32)
    else:
        noise = np.zeros_like(temp_clean_k, dtype=np.float32)

    temp_noisy_k = (temp_clean_k + noise).astype(np.float32)
    t_star_noisy = DEFAULT_CONFIG.to_nondim_temp(temp_noisy_k).astype(np.float32)

    sensors = []
    for idx in range(n_sensors):
        sl = slice(idx * n_times, (idx + 1) * n_times)
        sensors.append(
            {
                "id": f"TC-{idx + 1:02d}",
                "x": round(float(x_s[idx]), 5),
                "y": round(float(y_s[idx]), 5),
                "z": round(float(z_s[idx]), 5),
                "u_chord": round(float(u_s[idx]), 4),
                "v_camber": round(float(v_s[idx]), 4),
                "temp_clean_k": [round(float(v), 2) for v in temp_clean_k[sl]],
                "temp_noisy_k": [round(float(v), 2) for v in temp_noisy_k[sl]],
            }
        )

    payload = {
        "metadata": {
            "source": "exact_3d_heat_analytical_inconel718",
            "n_sensors": n_sensors,
            "n_times": n_times,
            "total_readings": int(n_sensors * n_times),
            "noise_std_k": float(noise_k),
            "seed": int(seed),
            "true_alpha_physical_m2_s": DEFAULT_CONFIG.alpha_physical,
            "true_alpha_star": DEFAULT_CONFIG.alpha_star,
            "true_conductivity_w_mk": DEFAULT_CONFIG.thermal_conductivity,
            "density_kg_m3": DEFAULT_CONFIG.density,
            "specific_heat_j_kgk": DEFAULT_CONFIG.specific_heat,
        },
        "time_steps_norm": [round(float(t), 4) for t in t_steps],
        "time_steps_sec": [round(float(t * DEFAULT_CONFIG.t_max), 2) for t in t_steps],
        "sensors": sensors,
        "samples": {
            "x": x_all.tolist(),
            "y": y_all.tolist(),
            "z": z_all.tolist(),
            "t": t_all.tolist(),
            "T_star_clean": t_star_clean.tolist(),
            "T_star_noisy": t_star_noisy.tolist(),
            "temp_clean_k": temp_clean_k.tolist(),
            "temp_noisy_k": temp_noisy_k.tolist(),
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(
        f"[AeroTwin Sensors] Generated {n_sensors} virtual thermocouples x {n_times} timestamps "
        f"= {n_sensors * n_times} exact-PDE readings (noise=±{noise_k:.1f} K)"
    )
    print(
        f"[AeroTwin Sensors] Temp range: {temp_noisy_k.min():.1f}–{temp_noisy_k.max():.1f} K | "
        f"True k={DEFAULT_CONFIG.thermal_conductivity:.2f} W/(m*K), alpha*={DEFAULT_CONFIG.alpha_star:.4f}"
    )
    print(f"[AeroTwin Sensors] Saved -> {out_path}")
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate exact-PDE virtual thermocouple dataset for AeroTwin inverse discovery."
    )
    parser.add_argument(
        "--out", type=str, default="artifacts/exports/inverse_sensors.json"
    )
    parser.add_argument("--n-sensors", type=int, default=64)
    parser.add_argument("--n-times", type=int, default=20)
    parser.add_argument("--noise-k", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=2027)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generate_virtual_thermocouples(
        output_path=args.out,
        n_sensors=args.n_sensors,
        n_times=args.n_times,
        noise_k=args.noise_k,
        seed=args.seed,
    )