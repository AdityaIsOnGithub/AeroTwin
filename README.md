# AeroTwin — 3D Gas-Turbine Blade Thermal Digital Twin (PINN)

**Live 3D Workbench:** https://aero-twin-ten.vercel.app/

**AeroTwin** is a PyTorch Physics-Informed Neural Network (PINN) that solves the 3D unsteady Heat Equation across a hollow, twisted **NACA 2418** gas-turbine blade made of **Inconel 718** superalloy—trained with zero labeled interior CFD data using second-order automatic differentiation (`torch.autograd`).

Once trained, the network acts as a continuous 4D thermal surrogate $(x, y, z, t) \mapsto T$ that evaluates temperature fields, spatial thermal stress gradients ($\lVert\nabla T\rVert$), and point-wise PDE residuals ($\lvert\mathcal{R}\rvert$) in milliseconds, streaming lightweight JSON frames into an interactive React + Three.js WebGL Digital Twin.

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
- **Combustor Ignition Ramp:** Outer gas temperature peaks at the leading-edge stagnation line and blade tip, modulated by a smooth startup ramp $1 - e^{-t^{\ast}/\tau}$ ($\tau = 0.08$, corresponding to $0.8\text{ s}$ over a $10\text{ s}$ transient window) to eliminate the unphysical $t=0$ step discontinuity.

---

## Model & Training Pipeline (`v3.1 Balanced`)

- **Network (`src/model.py`):** 5-layer, 128-unit `Tanh` MLP with Xavier initialization and a multi-scale `FourierFeatureEmbedding` (`64` random Fourier features split across $\sigma_{\text{low}} = 1.0$ and $\sigma_{\text{high}} = 2.5$ with damped temporal frequency), configurable input dimensionality (`in_dim=4` for forward/inverse; `in_dim=5` ready for parametric cooling-blockage inputs), and an optional trainable `log_alpha_star` parameter for Week 3 inverse diffusivity discovery.
- **Sampling:** Latin Hypercube Sampling (LHS) inside the solid blade wall (`10,000` interior, `3,000` outer skin, `2,500` cooling passage, `2,500` initial condition points), with periodic interior resampling every `450` epochs during Adam warmup.
- **Two-Stage CUDA Optimization (`src/train_forward.py`):**
  1. **Stage 1 — Adam Warmup:** `1,800` epochs (`lr = 1.5e-3`, cosine annealing decay, gradient clipping `max_norm=5.0`) with balanced loss weights (`w_pde=5.0`, `w_outer=20.0`, `w_cooling=20.0`, `w_ic=15.0`).
  2. **Stage 2 — L-BFGS Polish:** `400` iterations with `strong_wolfe` line search to tighten PDE residuals.

---

## Unseen-Point Physics Audit & Ablation (`v1` → `v3.1`)

Every iteration is audited on `16,000` held-out validation points (`10,000` unseen interior wall points, `2,500` outer skin, `1,500` cooling channel, `2,000` initial condition; independent seed `2026`) trained on an NVIDIA RTX 3050 (6 GB):

| Metric (Unseen Validation Set) | `v1_baseline` (Step BC) | `v2_smooth_ramp` ($\tau = 0.08$) | `v3_fourier` ($\sigma_{\text{hi}} = 6.0$) | **`v3_1_balanced` (Active)** | Change vs. `v2` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **CUDA Training Time** | `52.6 s` | `53.4 s` | `255.8 s` | **`177.7 s`** | — |
| **Unseen Interior PDE MSE** | `0.037776` | `0.021652` | `1.614865` | **`0.007192`** | **-66.8%** |
| **Mean PDE Residual $\lvert\mathcal{R}\rvert$** | `0.12703` | `0.10810` | `0.58602` | **`0.06064`** | **-43.9%** |
| **P95 PDE Residual $\lvert\mathcal{R}\rvert$** | `0.35454` | `0.29039` | `1.99946` | **`0.16898`** | **-41.8%** |
| **Initial Condition RMSE** | `27.13 K` | `10.56 K` | `13.63 K` | **`10.60 K`** (MAE `8.18 K`) | Matched |
| **Outer Hot-Gas Skin RMSE** | `231.75 K` | `210.53 K` | `150.42 K` | **`202.00 K`** (MAE `108.72 K`) | **-4.1%** |
| **Cooling Channel RMSE** | `127.82 K` | `122.02 K` | `106.31 K` | **`117.86 K`** (MAE `104.59 K`) | **-3.4%** |
| **Audit Blade Temp Range** | `571.7 – 1,430.3 K` | `616.4 – 1,411.6 K` | `286.6 – 1,371.8 K` | **`403.0 – 1,372.4 K`** | Tighter than `v3` |
| **Max Thermal Gradient** | `507,123.9 K/m` | `450,682.8 K/m` | `2,063,558.9 K/m` | **`575,362.8 K/m`** | **-72.1% vs. `v3`** |

### Diagnostic Audit Plots

| Baseline Step BC (`v1_baseline`) | Smooth Ignition Ramp (`v2_smooth_ramp`) |
| :---: | :---: |
| ![v1 Physics Audit](artifacts/plots/physics_audit_v1_baseline.png) | ![v2 Physics Audit](artifacts/plots/physics_audit_v2_smooth_ramp.png) |

![v3.1 Balanced Physics Audit](artifacts/plots/physics_audit_v3_1_balanced.png)

> **Key Engineering Finding:** Removing the $t=0$ step discontinuity (`v2`) cut interior PDE MSE by `42.7%` and Initial Condition RMSE by `61.1%`. Aggressive high-frequency Fourier features (`sigma_high=6.0`, `w_pde=1.0` in `v3_fourier`) lowered surface RMSE to `150.4 K` but amplified second-order spatial derivatives ($\nabla^2 T^{\ast}$), driving unseen interior PDE MSE up to `1.61`. Re-balancing to `sigma_low=1.0`, `sigma_high=2.5`, and `w_pde=5.0` in **`v3_1_balanced`** reduced unseen interior PDE MSE by **66.8% vs. `v2`** (and **99.6% vs. `v3`**) while cutting final-frame surface mean $\lvert\mathcal{R}\rvert$ to `0.14624`.

---

## Interactive 3D WebGL Digital Twin (`frontend/` & `src/export_frames.py`)

**Live Deployment:** https://aero-twin-ten.vercel.app/

`src/export_frames.py` evaluates the trained `v3_1_balanced` PINN across `21` timestamps (`0.0 s` to `10.0 s` at `0.5 s` steps) on the structured blade surface mesh in **`1.66 s`** on CUDA, producing compact WebGL-ready assets:
- `artifacts/exports/blade_mesh.json` — `2,184` vertices, `4,212` triangle faces, and Inconel 718 physical metadata (`118.4 KB`).
- `artifacts/exports/thermal_frames.json` — per-vertex `temp_k`, `grad_k_per_m`, and `abs_residual` arrays plus per-frame telemetry (`989.3 KB`).

The **React + Vite + Three.js** workbench (`frontend/`) streams these pre-baked tensors onto the GPU with:
- **3-Mode Engineering Inspector:** Instant vertex-color switching across **Temperature ($K$)**, **Thermal Gradient ($\lVert\nabla T\rVert$, $K/m$)**, and **PDE Residual ($\lvert\mathcal{R}\rvert$)**.
- **Transient Thermal Playback (`0–10 s`):** Play/Pause, timeline scrubber, and `0.5x / 1x / 2x` speed controls.
- **Safety & Mesh Diagnostics:** Live `> 1,100 K` overheat surface-area alert banner, overheat zone mask toggle, wireframe topology overlay, and damped 360° orbit/zoom/pan controls.

---

## Repository Structure

```text
AeroTwin/
├── src/
│   ├── config.py              # Inconel 718 constants & non-dimensional unit converters
│   ├── geometry.py            # Hollow twisted NACA 2418 blade, LHS samplers & mesh builder
│   ├── model.py               # AeroTwinPINN (FourierFeatureEmbedding, inverse alpha & parametric modes)
│   ├── pde_heat.py            # Second-order autograd 3D Heat Equation residual & grad norm
│   ├── train_forward.py       # CUDA two-stage training loop (Adam warmup + L-BFGS polish)
│   ├── physics_audit.py       # Unseen-point PDE residual & Kelvin boundary error auditor
│   └── export_frames.py       # Three.js JSON exporter (mesh + 21-frame thermal/stress fields)
├── tests/
│   └── test_pinn_baseline.py  # Pytest suite (analytical 3D heat, geometry, inverse & Fourier grad)
├── artifacts/
│   ├── exports/               # WebGL-ready blade_mesh.json & thermal_frames.json
│   ├── logs/                  # Training loss histories & v1/v2/v3/v3.1 audit JSON reports
│   └── plots/                 # Convergence curves & PDE residual histograms (PNG)
├── frontend/                  # React + Vite + Three.js 3D Digital Twin workbench
│   ├── public/data/           # Served blade_mesh.json & thermal_frames.json
│   └── src/                   # App.jsx, BladeViewport.jsx, colormap.js, styles.css
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1. Clone & Python Environment Setup (Python 3.11 + CUDA)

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

Install CUDA PyTorch and Python dependencies:

```bash
pip install torch --index-url [https://download.pytorch.org/whl/cu124](https://download.pytorch.org/whl/cu124)
pip install -r requirements.txt
```

### 2. Run Verification Suite

Verifies Inconel 718 round-trip unit scaling, coordinate invertibility, cooling-channel masking, CUDA backprop, multi-scale Fourier feature autograd, and exact zero PDE residual ($\lvert\mathcal{R}\rvert < 10^{-5}$) on $T^{\ast}(x,y,z,t) = x^2 + 2y^2 + 3z^2 + 12\alpha^{\ast} t$:

```bash
python -m pytest -v
```

### 3. Train, Audit, and Export WebGL Frames

```bash
# Train v3.1 balanced forward 3D Heat Equation PINN (saves artifacts/checkpoints/forward_pinn.pt)
python -m src.train_forward

# Run 16,000-point unseen Physics Audit and generate diagnostic plots
python -m src.physics_audit --tag v3_1_balanced

# Bake 21-frame WebGL mesh & field JSONs for Three.js
python -m src.export_frames
```

*(Pass `--cpu` to any script if running without an NVIDIA GPU.)*

Sync fresh exports into the frontend data folder:

```powershell
# Windows PowerShell
Copy-Item artifacts\exports\blade_mesh.json frontend\public\data\ -Force
Copy-Item artifacts\exports\thermal_frames.json frontend\public\data\ -Force
```

```bash
# Linux / macOS
cp artifacts/exports/blade_mesh.json artifacts/exports/thermal_frames.json frontend/public/data/
```

### 4. Run & Build the 3D WebGL Workbench Locally (Node.js 18+)

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser. To create a production build:

```bash
npm run build
```

---

## Roadmap

- [x] **Week 1 — Core Physics Engine & Verification:** Inconel 718 non-dimensionalization, hollow NACA 2418 geometry, analytical verification suite, CUDA Adam + L-BFGS training, `v1` vs. `v2` Physics Audit, and WebGL JSON exporter.
- [x] **Week 2 / Mid-Review — `v3.1` Balanced Fourier PINN & 3D WebGL Digital Twin:** Multi-scale Fourier Feature Embeddings (`-66.8%` unseen PDE MSE vs. `v2`), React + Vite + Three.js interactive blade viewer with 3-Mode Engineering Inspector (**Temperature**, **Thermal Gradient**, **PDE Residual**), `0–10 s` transient playback, `> 1,100 K` overheat alert, and live Vercel deployment.
- [ ] **Week 3 — Inverse Physics Discovery:** Recover unknown thermal diffusivity $\alpha$ and conductivity $k$ from noisy virtual thermocouple readings via `learn_alpha=True`.
- [ ] **Week 4 — Parametric What-If Twin & Benchmarks:** GPU inference speedup benchmarks vs. traditional 3D CFD, 5D cooling-blockage parametric inference, final report, and presentation.

---

## Author

**Aditya Tiwari** ([@AdityaIsOnGithub](https://github.com/AdityaIsOnGithub))  
B.Tech CSE (AI) · Data Science & Machine Learning Intern, Infotact Solutions