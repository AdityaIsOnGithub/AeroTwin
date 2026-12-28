import math
import numpy as np
import pytest
import torch
import torch.nn as nn

from src.config import DEFAULT_CONFIG, Inconel718Config
from src.geometry import TurbineBladeGeometry
from src.model import AeroTwinPINN
from src.pde_heat import compute_heat_residual, compute_span_neumann_loss


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class AnalyticalHeatModel(nn.Module):
    """
    Exact solution to dT/dt = alpha * (d2T/dx2 + d2T/dy2 + d2T/dz2):
        T*(x, y, z, t) = x^2 + 2*y^2 + 3*z^2 + 12*alpha*t
    Here Laplacian(T*) = 2 + 4 + 6 = 12 and dT*/dt = 12*alpha, so Residual == 0 everywhere.
    """

    def __init__(self, alpha_star: float = 0.32) -> None:
        super().__init__()
        self.register_buffer("alpha_star", torch.tensor([alpha_star], dtype=torch.float32))

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        x, y, z, t = coords[:, 0:1], coords[:, 1:2], coords[:, 2:3], coords[:, 3:4]
        return x ** 2 + 2.0 * (y ** 2) + 3.0 * (z ** 2) + 12.0 * self.alpha_star * t


# ------------------------------------------------------------------
# 1. Inconel 718 Config & Unit Scaling Tests
# ------------------------------------------------------------------
def test_inconel718_constants_and_roundtrip() -> None:
    cfg = DEFAULT_CONFIG
    expected_alpha = 11.4 / (8190.0 * 435.0)
    assert math.isclose(cfg.alpha_physical, expected_alpha, rel_tol=1e-9)
    assert 0.30 < cfg.alpha_star < 0.35  # Numerically well-conditioned for Tanh MLP

    # Temperature round-trip (Kelvin <-> T*)
    temps_k = np.array([650.0, 1000.0, 1350.0], dtype=np.float64)
    t_star = cfg.to_nondim_temp(temps_k)
    assert np.allclose(t_star, [0.0, 0.5, 1.0], atol=1e-9)
    assert np.allclose(cfg.to_physical_temp(t_star), temps_k, atol=1e-9)

    # Diffusivity round-trip
    assert math.isclose(cfg.to_physical_alpha(cfg.alpha_star), cfg.alpha_physical, rel_tol=1e-9)

    # Thermal gradient scaling: delta_T / L = 700 K / 0.01 m = 70,000 K/m
    assert math.isclose(cfg.to_physical_grad_norm(1.0), 70000.0, rel_tol=1e-9)


# ------------------------------------------------------------------
# 2. Hollow Twisted NACA 2418 Blade Geometry Tests
# ------------------------------------------------------------------
def test_blade_coordinate_transform_and_cooling_channel_mask() -> None:
    geom = TurbineBladeGeometry()

    # Verify local <-> global coordinate invertibility across span
    u_in = np.array([0.1, 0.35, 0.75, 0.95])
    v_in = np.array([0.02, -0.01, 0.03, 0.0])
    z_in = np.array([0.0, 0.33, 0.67, 1.0])
    x, y, z = geom.local_to_global(u_in, v_in, z_in)
    u_out, v_out = geom.global_to_local(x, y, z)
    assert np.allclose(u_out, u_in, atol=1e-6)
    assert np.allclose(v_out, v_in, atol=1e-6)

    # Points right down the center of the internal cooling channel must be excluded
    u_cool = np.full(10, geom.cfg.cool_u_center)
    v_cool = geom.camber_line(u_cool)
    z_cool = np.linspace(0.05, 0.95, 10)
    xc, yc, zc = geom.local_to_global(u_cool, v_cool, z_cool)
    assert not np.any(geom.is_inside_solid(xc, yc, zc))


def test_blade_samplers_and_surface_mesh() -> None:
    geom = TurbineBladeGeometry()
    batch = geom.sample_training_batch(
        n_interior=512, n_outer=256, n_cooling=128, n_ic=256, device=DEVICE, seed=7
    )

    # Interior collocation points must all lie strictly inside the solid wall
    interior = batch["interior"]
    mask = geom.is_inside_solid(
        interior["x"].cpu().numpy().ravel(),
        interior["y"].cpu().numpy().ravel(),
        interior["z"].cpu().numpy().ravel(),
    )
    assert np.all(mask)

    # Boundary and initial temperature sanity checks
    assert torch.all(batch["cooling_bc"]["T_star"] == 0.0)
    assert torch.all(batch["initial"]["t"] == 0.0)
    assert torch.all(batch["outer_bc"]["T_star"] >= 0.0)
    assert torch.all(batch["outer_bc"]["T_star"] <= 1.0)
    assert np.allclose(
        geom.outer_surface_temp_star(np.array([0.0, 0.5]), np.array([1.0, 0.5]), t=np.zeros(2)),
        0.0,
    )

    # Surface mesh topology check for Three.js export
    verts, faces = geom.generate_surface_mesh(n_chord=32, n_span=20)
    assert verts.ndim == 2 and verts.shape[1] == 3
    assert faces.ndim == 2 and faces.shape[1] == 3
    assert not np.isnan(verts).any()
    assert faces.min() >= 0 and faces.max() < verts.shape[0]
    assert verts[:, 2].min() == pytest.approx(0.0)
    assert verts[:, 2].max() == pytest.approx(1.0)


# ------------------------------------------------------------------
# 3. PINN Architecture & Inverse Parameter Hook Tests
# ------------------------------------------------------------------
def test_pinn_forward_inverse_and_parametric_modes() -> None:
    with pytest.raises(ValueError):
        AeroTwinPINN(initial_alpha_star=0.0)

    # Forward mode: alpha_star is a fixed buffer (not trainable)
    m_fwd = AeroTwinPINN(in_dim=4, learn_alpha=False, initial_alpha_star=DEFAULT_CONFIG.alpha_star)
    assert "log_alpha_star" not in dict(m_fwd.named_parameters())
    assert math.isclose(m_fwd.alpha_star.item(), DEFAULT_CONFIG.alpha_star, rel_tol=1e-6)

    # Inverse mode (Week 3): log_alpha_star is a learnable nn.Parameter
    m_inv = AeroTwinPINN(in_dim=4, learn_alpha=True, initial_alpha_star=0.50)
    assert "log_alpha_star" in dict(m_inv.named_parameters())
    assert m_inv.alpha_star.item() > 0.0

    # Parametric mode (Week 4 cooling-blockage hook): in_dim=5
    m_param = AeroTwinPINN(in_dim=5, hidden_layers=3, hidden_units=32)
    out = m_param(torch.rand(16, 5))
    assert out.shape == (16, 1)


# ------------------------------------------------------------------
# 4. Autograd 3D Heat Equation PDE Verification & CUDA Backprop
# ------------------------------------------------------------------
def test_autograd_heat_residual_exact_analytical_solution() -> None:
    alpha = DEFAULT_CONFIG.alpha_star
    exact_model = AnalyticalHeatModel(alpha_star=alpha).to(DEVICE)

    torch.manual_seed(0)
    x = torch.rand(128, 1, device=DEVICE)
    y = torch.rand(128, 1, device=DEVICE)
    z = torch.rand(128, 1, device=DEVICE)
    t = torch.rand(128, 1, device=DEVICE)

    out = compute_heat_residual(exact_model, x, y, z, t)

    # Residual must vanish identically on the exact analytical solution
    max_abs_res = out["residual"].abs().max().item()
    assert max_abs_res < 1e-5, f"Expected near-zero residual, got {max_abs_res}"

    # Verify exact spatial gradient norm ||grad T*|| = sqrt((2x)^2 + (4y)^2 + (6z)^2)
    expected_grad = torch.sqrt((2.0 * x) ** 2 + (4.0 * y) ** 2 + (6.0 * z) ** 2 + 1e-12)
    assert torch.allclose(out["grad_norm_star"], expected_grad, atol=1e-5)


def test_pinn_pde_backward_on_device_and_inverse_grad() -> None:
    model = AeroTwinPINN(
        in_dim=4,
        hidden_layers=4,
        hidden_units=32,
        learn_alpha=True,
        initial_alpha_star=DEFAULT_CONFIG.alpha_star,
    ).to(DEVICE)

    x, y, z, t = [torch.rand(64, 1, device=DEVICE) for _ in range(4)]
    out = compute_heat_residual(model, x, y, z, t)
    out["pde_loss"].backward()

    assert torch.isfinite(out["pde_loss"])
    assert model.log_alpha_star.grad is not None
    assert torch.isfinite(model.log_alpha_star.grad).all()


def test_fourier_pinn_forward_and_pde_grad() -> None:
    model = AeroTwinPINN(
        in_dim=4,
        hidden_layers=3,
        hidden_units=64,
        use_fourier=True,
        fourier_features=32,
    ).to(DEVICE)
    x = torch.rand(64, 1, device=DEVICE)
    y = torch.rand(64, 1, device=DEVICE) * 0.1
    z = torch.rand(64, 1, device=DEVICE)
    t = torch.rand(64, 1, device=DEVICE)
    out = compute_heat_residual(model, x, y, z, t)
    assert out["T_star"].shape == (64, 1)
    assert torch.isfinite(out["pde_loss"])
    out["pde_loss"].backward()
    has_grad = any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert has_grad


def test_v4_bounded_hard_ic_and_span_neumann() -> None:
    geom = TurbineBladeGeometry()
    nb = geom.sample_span_neumann(64, seed=19)
    assert bool(np.all(geom.is_inside_solid(nb["x"].ravel(), nb["y"].ravel(), nb["z"].ravel())))
    assert set(np.unique(nb["z"])).issubset({0.0, 1.0})

    model = AeroTwinPINN(
        in_dim=4,
        hidden_layers=3,
        hidden_units=32,
        use_fourier=True,
        fourier_features=32,
        y_scale=3.5,
        hard_ic_tau=0.08,
        bound_output=True,
    ).to(DEVICE)

    x = torch.tensor(nb["x"], device=DEVICE)
    y = torch.tensor(nb["y"], device=DEVICE)
    z = torch.tensor(nb["z"], device=DEVICE)
    t_zero = torch.zeros_like(x)
    t_pos = torch.tensor(nb["t"], device=DEVICE)

    with torch.no_grad():
        pred_zero = model(torch.cat([x, y, z, t_zero], dim=1))
        pred_pos = model(torch.cat([x, y, z, t_pos], dim=1))
    assert torch.allclose(pred_zero, torch.zeros_like(pred_zero), atol=1e-7)
    assert float(pred_pos.min().item()) >= 0.0
    assert float(pred_pos.max().item()) <= 1.0

    neu_loss = compute_span_neumann_loss(model, x, y, z, t_pos)
    assert torch.isfinite(neu_loss)
    neu_loss.backward()