# AeroTwin — 3D Gas-Turbine Blade Thermal Digital Twin (PINN)

**AeroTwin** is a PyTorch Physics-Informed Neural Network (PINN) that solves the 3D unsteady Heat Equation across a hollow, twisted **NACA 2418** gas-turbine blade made of **Inconel 718** superalloy—trained with zero labeled interior CFD data using second-order automatic differentiation (`torch.autograd`).

Once trained, the network acts as a continuous 4D thermal surrogate $(x, y, z, t) \mapsto T$ that evaluates temperature fields, spatial thermal stress gradients ($\lVert\nabla T\rVert$), and point-wise PDE residuals ($\lvert\mathcal{R}\rvert$) in milliseconds and exports lightweight JSON frames for interactive Three.js WebGL inspection.

---

## Governing Physics & Material Model

The solid blade wall is governed by the non-dimensional 3D transient Heat Equation:

$$\frac{\partial T^{\ast}}{\partial t^{\ast}} = \alpha^{\ast} \left( \frac{\partial^2 T^{\ast}}{\partial (x^{\ast})^2} + \frac{\partial^2 T^{\ast}}{\partial (y^{\ast})^2} + \frac{\partial^2 T^{\ast}}{\partial (z^{\ast})^2} \right)$$

Residual loss is enforced directly across interior solid-wall collocation points via second-order `autograd`:

$$\mathcal{R}(x^{\ast}, y^{\ast}, z^{\ast}, t^{\ast}) = \frac{\partial T^{\ast}}{\partial t^{\ast}} - \alpha^{\ast} \nabla^2 T^{\ast}$$

### Inconel 718 Physical Scaling

| Parameter | Physical Value | Normalized / Model Value |
| :--- | :--- | :--- |
| **Thermal Conductivity ($k$)** | `11.4 W/(m·K)` | — |
| **Density ($\rho$)** | `8,190 kg/m³` | — |
| **Specific Heat ($c_p$)** | `435 J/(kg·K)` | — |
| **Thermal Diffusivity ($\alpha$)** | `3.200 × 10⁻⁶ m²/s` | $\alpha^{\ast} = 0.3200$ |
| **Internal Cooling Air ($T_{\text{cool}}$)** | `650 K` | $T^{\ast} = 0.0$ |
| **Peak Hot Gas Skin ($T_{\text{gas}}$)** | `1,350 K` | $T^{\ast} = 1.0$ |
| **Thermal Gradient Scale ($\Delta T / L$)** | `70,000 K/m` | per unit $\lVert\nabla T^{\ast}\rVert$ |
| **Overheat Alert Threshold** | `> 1,100 K` | $T^{\ast} > 0.643$ |

### Procedural Blade Geometry (`src/geometry.py`)
- **Airfoil Profile:** Twisted, tapered hollow NACA 2418 section spanning $z^{\ast} \in [0, 1]$.
- **Internal Cooling Passage:** Elliptical cooling tunnel carved along the camber line (`u = 0.32`) held at $650\text{ K}$, strictly excluded from interior solid-wall sampling.
- **Combustor Ignition Ramp:** Outer gas temperature peaks at the leading-edge stagnation line and blade tip, modulated by a smooth startup ramp $1 - e^{-t^{\ast}/\tau}$ ($\tau = 0.08$, corresponding to $0.8\text{ s}$ over a $10\text{ s}$ transient window) to avoid an unphysical $t=0$ step discontinuity.

---

## Model & Training Pipeline

- **Network (`src/model.py`):** 5-layer, 64-unit `Tanh` MLP with Xavier initialization, configurable input dimensionality (`in_dim=4` for forward/inverse; `in_dim=5` ready for parametric cooling-blockage inputs), and an optional trainable `log_alpha_star` parameter for inverse diffusivity discovery.
- **Sampling:** Latin Hypercube Sampling (LHS) inside the solid blade wall (`8,192` interior, `2,048` outer skin, `1,536` cooling passage, `2,048` initial condition points), with periodic interior resampling during Adam warmup.
- **Two-Stage CUDA Optimization (`src/train_forward.py`):**
  1. **Stage 1 — Adam Warmup:** `1,500` epochs with cosine annealing LR decay and gradient clipping (`max_norm=5.0`).
  2. **Stage 2 — L-BFGS Polish:** `300` iterations with `strong_wolfe` line search to tighten PDE residuals.

---

## Unseen-Point Physics Audit & Ablation (`v1` vs. `v2`)

Audited on `16,000` held-out validation points (`10,000` unseen interior wall points, `2,500` outer skin, `1,500` cooling channel, `2,000` initial condition; independent seed `2026`) trained on an NVIDIA RTX 3050 (6 GB):

| Metric (Unseen Validation Set) | `v1_baseline` (Step BC) | `v2_smooth_ramp` ($\tau = 0.08$) | Improvement |
| :--- | :---: | :---: | :---: |
| **CUDA Training Time** | `52.6 s` | `53.4 s` | Matched budget |
| **Unseen Interior PDE MSE** | `0.037776` | `0.021652` | **-42.7%** |
| **Mean PDE Residual $\lvert\mathcal{R}\rvert$** | `0.12703` | `0.10810` | **-14.9%** |
| **P95 PDE Residual $\lvert\mathcal{R}\rvert$** | `0.35454` | `0.29039` | **-18.1%** |
| **Initial Condition RMSE** | `27.13 K` | `10.56 K` | **-61.1%** |
| **Outer Hot-Gas Skin RMSE** | `231.75 K` | `210.53 K` | **-9.2%** |
| **Cooling Channel RMSE** | `127.82 K` | `122.02 K` | **-4.5%** |
| **Predicted Blade Temp Range** | `571.7 – 1,430.3 K` | `616.4 – 1,411.6 K` | Tighter bounds |
| **Max Thermal Gradient** | `507,123.9 K/m` | `450,682.8 K/m` | Smoother field |

### Diagnostic Audit Plots

| Baseline Step BC (`v1_baseline`) | Smooth Ignition Ramp (`v2_smooth_ramp`) |
| :---: | :---: |
| ![v1 Physics Audit](artifacts/plots/physics_audit_v1_baseline.png) | ![v2 Physics Audit](artifacts/plots/physics_audit_v2_smooth_ramp.png) |

> **Active Engineering Note:** Removing the $t=0$ step discontinuity cut interior PDE MSE by `42.7%` and Initial Condition RMSE by `61.1%`. Remaining boundary error (`210.5 K` outer / `122.0 K` cooling) stems from `Tanh` spectral bias across the thin wall separating the `650 K` cooling channel from the `1,350 K` hot gas skin. Next iteration (`v3`) introduces Fourier Feature Embeddings, stronger boundary weighting, and an extended L-BFGS budget to bring surface RMSE down sharply and enforce the `650–1,350 K` Maximum Principle.

---

## WebGL Export Bridge (`src/export_frames.py`)

Evaluates the trained PINN across `21` timestamps (`0.0 s` to `10.0 s` at `0.5 s` steps) on the structured blade surface mesh in `~3.6 s` on CUDA, producing compact WebGL-ready assets:
- `artifacts/exports/blade_mesh.json` — `2,184` vertices, `4,212` triangle faces, physical metadata (`118.4 KB`).
- `artifacts/exports/thermal_frames.json` — per-vertex `temp_k`, `grad_k_per_m`, and `abs_residual` arrays plus per-frame telemetry (`993.5 KB`).

---

## Repository Structure

```text
AeroTwin/
├── src/
│   ├── config.py              # Inconel 718 constants & non-dimensional unit converters
│   ├── geometry.py            # Hollow twisted NACA 2418 blade, LHS samplers & mesh builder
│   ├── model.py               # AeroTwinPINN (forward, inverse alpha, & parametric modes)
│   ├── pde_heat.py            # Second-order autograd 3D Heat Equation residual & grad norm
│   ├── train_forward.py       # CUDA two-stage training loop (Adam warmup + L-BFGS polish)
│   ├── physics_audit.py       # Unseen-point PDE residual & Kelvin boundary error auditor
│   └── export_frames.py       # Three.js JSON exporter (mesh + 21-frame thermal/stress fields)
├── tests/
│   └── test_pinn_baseline.py  # 6-test pytest suite including exact analytical 3D heat verification
├── artifacts/
│   ├── exports/               # WebGL-ready blade_mesh.json & thermal_frames.json
│   ├── logs/                  # Training loss histories & v1/v2 audit JSON reports
│   └── plots/                 # Convergence curves & PDE residual histograms (PNG)
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1. Environment Setup (Python 3.11 + CUDA)

```bash
git clone [https://github.com/AdityaIsOnGithub/AeroTwin.git](https://github.com/AdityaIsOnGithub/AeroTwin.git)
cd AeroTwin
python -m venv .venv
```

Activate the virtual environment:
```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```
```bash
# Linux / macOS
source .venv/bin/activate
```

Install CUDA PyTorch and project dependencies:
```bash
pip install torch --index-url [https://download.pytorch.org/whl/cu124](https://download.pytorch.org/whl/cu124)
pip install -r requirements.txt
```

### 2. Run Verification Suite (6 Analytical & Unit Tests)

Verifies Inconel 718 round-trip unit scaling, coordinate invertibility, cooling-channel masking, CUDA backprop, and exact zero PDE residual ($\lvert\mathcal{R}\rvert < 10^{-5}$) on $T^{\ast}(x,y,z,t) = x^2 + 2y^2 + 3z^2 + 12\alpha^{\ast} t$:

```bash
python -m pytest -v
```

### 3. Train, Audit, and Export

```bash
# Train forward 3D Heat Equation PINN (saves checkpoint to artifacts/checkpoints/forward_pinn.pt)
python -m src.train_forward

# Run unseen-point Physics Audit and generate plots
python -m src.physics_audit --tag v2_smooth_ramp

# Bake 21-frame WebGL mesh & field JSONs for Three.js
python -m src.export_frames
```

*(Pass `--cpu` to any script if running without an NVIDIA GPU.)*

---

## Roadmap

- [x] **Week 1 — Core Physics Engine & Verification:** Inconel 718 non-dimensionalization, hollow NACA 2418 geometry, 6-test analytical verification suite, CUDA Adam + L-BFGS training, `v1` vs. `v2` Physics Audit, and WebGL JSON exporter.
- [ ] **Week 2 — `v3` High-Accuracy PINN & 3D WebGL Digital Twin:** Fourier Feature Embeddings + stronger boundary weighting to slash thin-wall surface RMSE; React + Vite + Three.js interactive blade viewer with a 3-Mode Engineering Inspector (**Temperature**, **Thermal Stress Gradient + >1,100 K Overheat Alert**, and **PDE Residual Trust Overlay**).
- [ ] **Week 3 — Inverse Physics Discovery:** Recover unknown thermal diffusivity $\alpha$ from noisy virtual thermocouple readings via `learn_alpha=True`.
- [ ] **Week 4 — Parametric What-If Twin & Deployment:** 5D parametric inference for cooling-channel blockage scenarios and live frontend deployment.

---

## Author

**Aditya Tiwari** ([@AdityaIsOnGithub](https://github.com/AdityaIsOnGithub))  
B.Tech CSE (AI) · Data Science & Machine Learning Intern, Infotact Solutions