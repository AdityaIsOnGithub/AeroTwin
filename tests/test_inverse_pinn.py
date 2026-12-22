import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.config import DEFAULT_CONFIG
from src.geometry import TurbineBladeGeometry
from src.model import AeroTwinPINN
from src.sensors import exact_blade_temp_star, generate_virtual_thermocouples
from src.train_inverse import (
    _sample_boundary_envelope,
    _sample_interior_tensors,
    alpha_star_to_conductivity,
    compute_inverse_loss,
)


def _exact_blade_temp_torch(
    x: torch.Tensor,
    y: torch.Tensor,
    z: torch.Tensor,
    t: torch.Tensor,
    alpha_star: float = DEFAULT_CONFIG.alpha_star,
) -> torch.Tensor:
    steady = (
        0.68
        - 0.16 * (x - 0.5)
        + 0.14 * (z - 0.5)
        + 0.30 * (y - 0.5) * (z - 0.5)
    )
    lam1 = alpha_star * (2.4**2 + 0.6**2 + 2.0**2)
    mode1 = (
        torch.sin(2.4 * x + 0.2)
        * torch.cos(0.6 * (y - 0.5))
        * torch.cos(2.0 * z + 0.1)
        * torch.exp(-lam1 * t)
    )
    lam2 = alpha_star * (1.8**2 + 0.8**2 + 1.6**2)
    mode2 = (
        torch.cos(1.8 * x + 0.3)
        * torch.sin(0.8 * y + 0.4)
        * torch.sin(1.6 * z + 0.2)
        * torch.exp(-lam2 * t)
    )
    return steady - 0.36 * mode1 - 0.22 * mode2


def test_exact_3d_heat_solution_satisfies_pde() -> None:
    geom = TurbineBladeGeometry()
    pts = geom.sample_interior(1000, seed=123, use_lhs=True)

    x = torch.tensor(pts["x"], dtype=torch.float64, requires_grad=True)
    y = torch.tensor(pts["y"], dtype=torch.float64, requires_grad=True)
    z = torch.tensor(pts["z"], dtype=torch.float64, requires_grad=True)
    t = torch.tensor(pts["t"], dtype=torch.float64, requires_grad=True)

    u = _exact_blade_temp_torch(x, y, z, t, alpha_star=DEFAULT_CONFIG.alpha_star)
    ones = torch.ones_like(u)
    ux, uy, uz, ut = torch.autograd.grad(u, (x, y, z, t), ones, create_graph=True)
    uxx = torch.autograd.grad(ux, x, ones, create_graph=True)[0]
    uyy = torch.autograd.grad(uy, y, ones, create_graph=True)[0]
    uzz = torch.autograd.grad(uz, z, ones, create_graph=True)[0]

    residual = ut - DEFAULT_CONFIG.alpha_star * (uxx + uyy + uzz)
    mse = float(torch.mean(residual**2).item())
    assert mse < 1e-12

    np_vals = exact_blade_temp_star(pts["x"], pts["y"], pts["z"], pts["t"])
    max_diff = float(np.max(np.abs(np_vals - u.detach().numpy().astype(np.float32))))
    assert max_diff < 1e-5


def test_virtual_thermocouples_strictly_inside_solid_wall(tmp_path: Path) -> None:
    out_file = tmp_path / "sensors_test.json"
    payload = generate_virtual_thermocouples(
        output_path=str(out_file),
        n_sensors=16,
        n_times=6,
        noise_k=5.0,
        seed=77,
    )

    assert out_file.exists()
    assert payload["metadata"]["total_readings"] == 96
    assert len(payload["sensors"]) == 16

    geom = TurbineBladeGeometry()
    xs = np.array([s["x"] for s in payload["sensors"]], dtype=np.float32)
    ys = np.array([s["y"] for s in payload["sensors"]], dtype=np.float32)
    zs = np.array([s["z"] for s in payload["sensors"]], dtype=np.float32)
    assert bool(np.all(geom.is_inside_solid(xs, ys, zs)))

    temps = np.array(payload["samples"]["temp_noisy_k"], dtype=np.float32)
    assert np.all(np.isfinite(temps))
    assert float(temps.min()) > 550.0
    assert float(temps.max()) < 1450.0


def test_conductivity_conversion_roundtrip() -> None:
    recovered_k = alpha_star_to_conductivity(DEFAULT_CONFIG.alpha_star)
    assert recovered_k == pytest.approx(DEFAULT_CONFIG.thermal_conductivity, rel=1e-6)


def test_inverse_loss_propagates_gradient_to_log_alpha() -> None:
    geom = TurbineBladeGeometry()
    interior = _sample_interior_tensors(geom, n_points=128, seed=11, device="cpu")
    boundary = _sample_boundary_envelope(geom, n_outer=64, n_cooling=32, n_ic=32, seed=11, device="cpu")

    sensor_coords = boundary["coords"][:32]
    sensor_targets = boundary["T_star"][:32]

    model = AeroTwinPINN(
        in_dim=4,
        hidden_layers=3,
        hidden_units=32,
        out_dim=1,
        learn_alpha=True,
        initial_alpha_star=DEFAULT_CONFIG.alpha_star * 0.60,
        use_fourier=False,
    )

    losses = compute_inverse_loss(
        model=model,
        interior=interior,
        boundary=boundary,
        sensor_coords=sensor_coords,
        sensor_targets=sensor_targets,
        w_sensor=50.0,
        w_bc=500.0,
        w_pde=2.0,
    )
    losses["total"].backward()

    assert model.log_alpha_star.grad is not None
    assert torch.isfinite(model.log_alpha_star.grad).all()
    assert float(torch.abs(model.log_alpha_star.grad).item()) > 0.0


def test_logged_bidirectional_inverse_recovery_under_5_percent() -> None:
    low_path = Path("artifacts/logs/inverse_discovery.json")
    high_path = Path("artifacts/logs/inverse_discovery_high_init.json")
    assert low_path.exists() and high_path.exists()

    low_sum = json.loads(low_path.read_text(encoding="utf-8"))["summary"]
    high_sum = json.loads(high_path.read_text(encoding="utf-8"))["summary"]

    assert low_sum["init_scale"] == pytest.approx(0.60, abs=1e-3)
    assert high_sum["init_scale"] == pytest.approx(1.40, abs=1e-3)
    assert low_sum["relative_error_pct"] < 5.0
    assert high_sum["relative_error_pct"] < 5.0
    assert low_sum["final_sensor_rmse_k"] < 6.0
    assert high_sum["final_sensor_rmse_k"] < 6.0

    spread_pct = (
        abs(low_sum["recovered_alpha_star"] - high_sum["recovered_alpha_star"])
        / DEFAULT_CONFIG.alpha_star
        * 100.0
    )
    assert spread_pct < 2.0