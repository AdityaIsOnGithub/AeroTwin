import argparse
import json
import tempfile
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.config import DEFAULT_CONFIG
from src.train_inverse import train_inverse_pinn


def _load_json(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _run_noise_trial(
    noise_k: float,
    init_scale: float,
    seed: int,
    sensor_seed: int,
    use_cpu: bool,
) -> Dict:
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        sensors_path = tmp / f"sensors_noise_{noise_k:.1f}.json"
        ckpt_path = tmp / f"inverse_noise_{noise_k:.1f}.pt"
        log_path = tmp / f"inverse_noise_{noise_k:.1f}.json"

        run_args = argparse.Namespace(
            sensors_path=str(sensors_path),
            regenerate_sensors=True,
            n_sensors=64,
            n_times=20,
            noise_k=noise_k,
            sensor_seed=sensor_seed,
            init_scale=init_scale,
            warmup_epochs=600,
            adam_epochs=1200,
            lbfgs_steps=400,
            lr=2.0e-3,
            alpha_lr=1.5e-2,
            resample_every=400,
            log_every=150,
            n_interior=8000,
            n_outer=2000,
            n_cooling=1500,
            n_ic=1500,
            hidden_layers=4,
            hidden_units=48,
            w_sensor=50.0,
            w_bc=500.0,
            w_pde_warmup=0.0,
            w_pde=2.0,
            seed=seed,
            cpu=use_cpu,
            checkpoint_out=str(ckpt_path),
            log_out=str(log_path),
        )
        train_inverse_pinn(run_args)
        return _load_json(log_path)


def _plot_inverse_analysis(
    low_log: Dict,
    high_log: Dict,
    sweep_rows: List[Dict],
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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=180)
    fig.patch.set_facecolor(cream_bg)

    true_k = DEFAULT_CONFIG.thermal_conductivity
    low_hist = low_log["history"]
    high_hist = high_log["history"]

    steps_low = [r["step"] for r in low_hist]
    k_low = [r["conductivity_w_mk"] for r in low_hist]
    steps_high = [r["step"] for r in high_hist]
    k_high = [r["conductivity_w_mk"] for r in high_hist]

    ax1.set_facecolor(card_bg)
    ax1.axhspan(
        true_k * 0.95,
        true_k * 1.05,
        color=sage,
        alpha=0.14,
        label="±5% Target Band (10.83–11.97)",
    )
    ax1.axhline(
        true_k,
        color=indigo,
        linestyle="--",
        linewidth=1.5,
        label=f"True Inconel 718 k = {true_k:.2f} W/(m·K)",
    )
    ax1.axvline(600, color="#8D8576", linestyle=":", linewidth=1.1)
    ax1.axvline(1800, color="#8D8576", linestyle=":", linewidth=1.1)

    low_sum = low_log["summary"]
    high_sum = high_log["summary"]
    ax1.plot(
        steps_low,
        k_low,
        color=forest,
        linewidth=2.3,
        marker="o",
        markersize=3.2,
        label=(
            f"-40% Init (6.84 → {low_sum['recovered_conductivity_w_mk']:.2f}, "
            f"{low_sum['relative_error_pct']:.2f}% err)"
        ),
    )
    ax1.plot(
        steps_high,
        k_high,
        color=gold,
        linewidth=2.3,
        marker="s",
        markersize=3.2,
        label=(
            f"+40% Init (15.96 → {high_sum['recovered_conductivity_w_mk']:.2f}, "
            f"{high_sum['relative_error_pct']:.2f}% err)"
        ),
    )

    ax1.text(300, 16.45, "Warmup\n(α* frozen)", ha="center", va="top", fontsize=8.5, color="#5A554A")
    ax1.text(1200, 16.45, "Joint Adam\n(α* unlocked)", ha="center", va="top", fontsize=8.5, color="#5A554A")
    ax1.text(2030, 16.45, "L-BFGS\nPolish", ha="center", va="top", fontsize=8.5, color="#5A554A")

    ax1.set_title(
        "Bidirectional Conductivity Discovery (±5 K Sensors)",
        fontsize=11.5,
        fontweight="bold",
        color=indigo,
        pad=10,
    )
    ax1.set_xlabel("Optimization Step", fontsize=10, color=indigo)
    ax1.set_ylabel("Thermal Conductivity k  [W / (m·K)]", fontsize=10, color=indigo)
    ax1.set_ylim(6.0, 16.9)
    ax1.grid(True, linestyle="-", alpha=0.55, color=grid_color)
    ax1.legend(loc="lower right", frameon=True, facecolor=card_bg, edgecolor="#D0C9B8", fontsize=8.3)

    ax2.set_facecolor(card_bg)
    labels = [f"±{row['noise_std_k']:.0f} K" if row["noise_std_k"] > 0 else "0 K (Clean)" for row in sweep_rows]
    errs = [row["relative_error_pct"] for row in sweep_rows]
    bar_colors = [forest if e <= 5.0 else muted_red for e in errs]

    x_pos = np.arange(len(labels))
    bars = ax2.bar(x_pos, errs, width=0.52, color=bar_colors, edgecolor=indigo, linewidth=0.9, zorder=3)
    ax2.axhline(5.0, color=gold, linestyle="--", linewidth=1.5, label="5.0% Engineering Tolerance", zorder=4)

    max_err = max(errs + [6.0])
    for bar, row in zip(bars, sweep_rows):
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + max_err * 0.04,
            f"{h:.2f}%\nk = {row['recovered_conductivity_w_mk']:.2f}\nRMSE: {row['final_sensor_rmse_k']:.2f} K",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color=indigo,
            fontweight="bold",
        )

    ax2.set_title(
        "Noise Robustness Sweep (64 Thermocouples, -40% Init)",
        fontsize=11.5,
        fontweight="bold",
        color=indigo,
        pad=10,
    )
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(labels, fontsize=9.8, color=indigo)
    ax2.set_xlabel("Injected K-Type Thermocouple Gaussian Noise (σ)", fontsize=10, color=indigo)
    ax2.set_ylabel("Conductivity Recovery Error  [%]", fontsize=10, color=indigo)
    ax2.set_ylim(0.0, max_err * 1.42)
    ax2.grid(True, axis="y", linestyle="-", alpha=0.55, color=grid_color, zorder=0)
    ax2.legend(loc="upper left", frameon=True, facecolor=card_bg, edgecolor="#D0C9B8", fontsize=8.8)

    fig.suptitle(
        "AeroTwin Week 3 — 3D Inverse Physics Discovery Audit (Inconel 718 NACA 2418 Blade)",
        fontsize=13,
        fontweight="bold",
        color=indigo,
        y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, facecolor=cream_bg)
    plt.close(fig)


def run_inverse_audit(args: argparse.Namespace) -> None:
    low_log_path = Path(args.low_init_log)
    high_log_path = Path(args.high_init_log)

    if not low_log_path.exists() or not high_log_path.exists():
        raise FileNotFoundError(
            "Both inverse_discovery.json and inverse_discovery_high_init.json must exist before auditing."
        )

    low_log = _load_json(low_log_path)
    high_log = _load_json(high_log_path)

    sweep_rows: List[Dict] = []
    for noise_k in args.noise_levels:
        if (
            not args.force_rerun
            and abs(noise_k - low_log["summary"]["noise_std_k"]) < 1e-6
            and abs(args.init_scale - low_log["summary"]["init_scale"]) < 1e-6
        ):
            print(f"[AeroTwin Audit] Reusing verified ±{noise_k:.1f} K run from {low_log_path}")
            summary = dict(low_log["summary"])
            summary["source"] = str(low_log_path)
        else:
            print(f"\n[AeroTwin Audit] Running noise-sweep trial: noise=±{noise_k:.1f} K (init={args.init_scale:.2f}x)")
            trial_log = _run_noise_trial(
                noise_k=noise_k,
                init_scale=args.init_scale,
                seed=args.seed,
                sensor_seed=args.sensor_seed,
                use_cpu=args.cpu,
            )
            summary = dict(trial_log["summary"])
            summary["source"] = "fresh_noise_sweep"
        sweep_rows.append(summary)

    low_sum = low_log["summary"]
    high_sum = high_log["summary"]
    spread_pct = (
        abs(low_sum["recovered_alpha_star"] - high_sum["recovered_alpha_star"])
        / DEFAULT_CONFIG.alpha_star
        * 100.0
    )

    audit_payload = {
        "true_inconel718": {
            "alpha_star": DEFAULT_CONFIG.alpha_star,
            "alpha_physical_m2_s": DEFAULT_CONFIG.alpha_physical,
            "conductivity_w_mk": DEFAULT_CONFIG.thermal_conductivity,
        },
        "bidirectional_identifiability": {
            "low_init_0_60x": low_sum,
            "high_init_1_40x": high_sum,
            "bidirectional_spread_pct": round(spread_pct, 3),
        },
        "noise_robustness_sweep": sweep_rows,
    }

    sweep_log_path = Path(args.sweep_log_out)
    sweep_log_path.parent.mkdir(parents=True, exist_ok=True)
    with sweep_log_path.open("w", encoding="utf-8") as f:
        json.dump(audit_payload, f, indent=2)

    plot_path = Path(args.plot_out)
    _plot_inverse_analysis(low_log, high_log, sweep_rows, plot_path)

    print("\n=== AeroTwin Week 3 Inverse Audit Summary ===")
    print(f"  Bidirectional spread (-40% vs +40%): {spread_pct:.2f}%")
    for row in sweep_rows:
        print(
            f"  Noise ±{row['noise_std_k']:4.1f} K | k = {row['recovered_conductivity_w_mk']:5.2f} W/(m*K) | "
            f"alpha* = {row['recovered_alpha_star']:.4f} | Err = {row['relative_error_pct']:5.2f}% | "
            f"Sensor RMSE = {row['final_sensor_rmse_k']:5.2f} K | BC RMSE = {row['final_bc_rmse_k']:4.2f} K"
        )
    print(f"  Saved audit JSON -> {sweep_log_path}")
    print(f"  Saved audit plot -> {plot_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Week 3 inverse noise-robustness sweep and generate convergence plots."
    )
    parser.add_argument(
        "--low-init-log", type=str, default="artifacts/logs/inverse_discovery.json"
    )
    parser.add_argument(
        "--high-init-log", type=str, default="artifacts/logs/inverse_discovery_high_init.json"
    )
    parser.add_argument(
        "--noise-levels", type=float, nargs="+", default=[0.0, 5.0, 10.0]
    )
    parser.add_argument("--init-scale", type=float, default=0.60)
    parser.add_argument("--seed", type=int, default=108)
    parser.add_argument("--sensor-seed", type=int, default=2027)
    parser.add_argument("--force-rerun", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument(
        "--sweep-log-out", type=str, default="artifacts/logs/inverse_noise_sweep.json"
    )
    parser.add_argument(
        "--plot-out", type=str, default="artifacts/plots/inverse_discovery_analysis.png"
    )
    return parser.parse_args()


if __name__ == "__main__":
    run_inverse_audit(parse_args())