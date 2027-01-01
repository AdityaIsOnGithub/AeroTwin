# AeroTwin — 3D Gas-Turbine Blade Thermal Digital Twin (PINN)

**Live 3D Workbench:** https://aero-twin-ten.vercel.app/

**AeroTwin** is a PyTorch Physics-Informed Neural Network (PINN) that solves both the **forward** and **inverse** 3D unsteady Heat Equation across a hollow, twisted **NACA 2418** gas-turbine blade made of **Inconel 718** superalloy—trained with zero labeled interior CFD data using second-order automatic differentiation (`torch.autograd`).

Once trained, the `v4` Bounded Neumann PINN acts as a continuous 4D thermal surrogate $(x, y, z, t) \mapsto T$ achieving **`25.74 K` volumetric RMSE (`2.42%` Rel L2)** against an independent 3D Finite-Difference solver while running **`95.0×` faster than GPU FDM** (`4.92 ms/frame`) and streaming lightweight JSON tensors into an interactive **React + Three.js** WebGL Digital Twin.

---

## Governing Physics & Material Model

The solid blade wall is governed by the non-dimensional 3D transient Heat Equation:

$$\frac{\partial T^{\ast}}{\partial t^{\ast}} = \alpha^{\ast} \left( \frac{\partial^2 T^{\ast}}{\partial (x^{\ast})^2} + \frac{\partial^2 T^{\ast}}{\partial (y^{\ast})^2} + \frac{\partial^2 T^{\ast}}{\partial (z^{\ast})^2} \right)$$

Residual loss is enforced directly across interior solid-wall collocation points via second-order `autograd`:

$$\mathcal{R}(x^{\ast}, y^{\ast}, z^{\ast}, t^{\ast}) = \frac{\partial T^{\ast}}{\partial t^{\ast}} - \alpha^{\ast} \nabla^2 T^{\ast}$$

### Inconel 718 Physical Scaling

| Parameter | Physical Value | Normalized / Model Value |
| :--- | :--- | :--- |
| **Thermal Conductivity ($k$)** | `11.40 W/(m·K)` | — |
| **Density ($\rho$)** | `8,190 kg/m³` | — |
| **Specific Heat ($c_p$)** | `435 J/(kg·K)` | — |
| **Thermal Diffusivity ($\alpha$)** | `3.200 × 10⁻⁶ m²/s` | $\alpha^{\ast} = 0.3200$ |
| **Internal Cooling Air ($T_{\text{cool}}$)** | `650 K` | $T^{\ast} = 0.0$ |
| **Peak Hot Gas Skin ($T_{\text{gas}}$)** | `1,350 K` | $T^{\ast} = 1.0$ |
| **Thermal Gradient Scale ($\Delta T / L$)** | `70,000 K/m` | per unit $\lVert\nabla T^{\ast}\rVert$ |
| **Overheat Alert Threshold** | `> 1,100 K` | $T^{\ast} > 0.643$ |

### Procedural Blade Geometry (`src/geometry.py`)
- **Airfoil Profile:** Twisted, tapered hollow NACA 2418 section spanning $z^{\ast} \in [0, 1]$.
- **Internal Cooling Passage:** Elliptical cooling tunnel carved along the camber line (`u = 0.32`) held at `650 K`, strictly excluded from solid-wall collocation sampling and embedded sensor placement.
- **Combustor Ignition Ramp & Spanwise BCs:** Outer hot-gas temperature peaks at the leading-edge stagnation line and blade tip, modulated by a smooth ignition ramp $1 - e^{-t^{\ast}/\tau}$ ($\tau = 0.08$, i.e. `0.8 s` over a `10 s` transient window), paired with zero-flux Neumann boundaries ($\partial T^{\ast} / \partial z^{\ast} = 0$) at the blade root and tip ($z^{\ast} \in \{0, 1\}$).

---

## `v4` Bounded Neumann PINN Architecture (`src/model.py`, `src/train_forward.py`)

- **Hard Physics Constraints:**
  - **Exact Initial Condition:** Output parameterization $T^{\ast} = (1 - e^{-t^{\ast}/\tau})\,\sigma(\hat{T})$ guarantees $T(x, y, z, 0) \equiv 650.0\text{ K}$ (`0.00 K` IC RMSE by construction).
  - **Maximum Principle Guarantee:** Bounded sigmoid head restricts predictions strictly inside $[650\text{ K}, 1,350\text{ K}]$, eliminating unphysical cold-wall undershoots and hot-skin overshoots.
  - **Anisotropic Thin-Wall Encoding:** Scales the thin thickness coordinate (`y_scale = 3.0`) before a multi-scale `FourierFeatureEmbedding` (`64` features, $\sigma_{\text{low}} = 1.0$, $\sigma_{\text{high}} = 2.0$) to resolve the steep `700 K` temperature drop across the thin wall separating the cooling tunnel and outer skin.
- **Two-Stage CUDA Training (`443.2 s` on NVIDIA RTX 3050 6 GB):**
  1. **Stage 1 — Adam Warmup:** `2,400` epochs (`lr = 2.0e-3`, cosine annealing, PDE warmup ramp over first `35%` of epochs, `20,000` interior / `6,000` outer / `3,000` cooling / `2,000` Neumann / `2,000` IC Latin Hypercube points resampled every `400` epochs; `w_pde = 2.5`, `w_outer = 50.0`, `w_cooling = 50.0`).
  2. **Stage 2 — L-BFGS Polish:** `250` iterations with `strong_wolfe` line search to tighten interior PDE and boundary convergence.

---

## 3D Finite-Difference Baseline & Speedup Benchmark (`src/fdm_baseline.py`, `src/pinn_vs_fdm_audit.py`)

To validate accuracy against numerical ground truth, an independent 7-point explicit 3D Finite-Difference Heat Equation solver (`96 × 64 × 48` immersed-boundary grid: `34,990` solid wall voxels, `3,755` cooling-channel voxels, `14,557` time steps at `CFL = 0.85`, solved in `8.42 s` on CUDA) was compared against the PINN across all **`734,790` spatiotemporal points** (`34,990` voxels × `21` frames over `0–10 s`):

| Benchmark Metric (PINN vs. 3D FDM Ground Truth) | `v3.1_balanced` | **`v4_bounded_neumann` (Active)** | Improvement |
| :--- | :---: | :---: | :---: |
| **Overall 3D Volume RMSE (`735k` pts)** | `141.30 K` (`13.29%` Rel L2) | **`25.74 K`** (`MAE 19.00 K`, **`2.42%` Rel L2**) | **-81.8%** |
| **Steady-State RMSE (`t = 10.0 s`)** | `163.91 K` (`14.83%` Rel L2) | **`26.08 K`** (`MAE 19.23 K`, **`2.36%` Rel L2**) | **-84.1%** |
| **Steady-State Mean Temp (FDM: `1,098.2 K`)** | `991.7 K` (`-106.5 K`) | **`1,097.0 K`** (**`-1.2 K` error**) | **98.9% tighter** |
| **Steady-State Peak Temp (FDM: `1,342.3 K`)** | `1,396.3 K` (overshoot) | **`1,317.4 K`** (strictly bounded) | Zero overshoot |
| **Overheat `> 1,100 K` Area (FDM: `66.6%`)** | `40.6%` (`26.0%` gap) | **`64.0%`** (**`2.6%` gap**) | **-23.4 pts** |
| **GPU Inference Time (`21` frames / `1` frame)** | `90.44 ms` / `4.99 ms` | **`88.65 ms`** / **`4.92 ms`** (`8.29M pts/s`) | — |
| **Speedup vs. 3D FDM GPU (`8.42 s`)** | `93.1×` (`21f`) | **`95.0×`** (`21f`) / **`1,711.7×`** (`1f`) | Real-time ready |
| **Speedup vs. 3D FDM CPU (`13.6 s`)** | — | **`153.8×`** (`21f`) / **`2,771.2×`** (`1f`) | Real-time ready |

![PINN vs 3D FDM Volumetric Comparison](artifacts/plots/pinn_vs_fdm_comparison.png)

---

## Unseen-Point Physics Audit & Ablation (`v1` → `v4`)

Every forward iteration is audited on `16,000` held-out validation points (`10,000` interior, `2,500` outer skin, `1,500` cooling channel, `2,000` initial condition; independent seed `2026`):

| Metric (Unseen Validation Set) | `v1_baseline` (Step BC) | `v2_smooth_ramp` ($\tau = 0.08$) | `v3_1_balanced` (Fourier) | **`v4_bounded_neumann` (Active)** |
| :--- | :---: | :---: | :---: | :---: |
| **CUDA Training Time** | `52.6 s` | `53.4 s` | `177.7 s` | **`443.2 s`** |
| **Initial Condition RMSE** | `27.13 K` | `10.56 K` | `10.60 K` | **`0.00 K`** (`MAE 0.00 K`) |
| **Outer Hot-Gas Skin RMSE** | `231.75 K` | `210.53 K` | `202.00 K` | **`64.41 K`** (`MAE 47.63 K`) |
| **Cooling Channel RMSE** | `127.82 K` | `122.02 K` | `117.86 K` | **`75.94 K`** (`MAE 71.20 K`) |
| **Blade Temp Range** | `571.7 – 1,430.3 K` | `616.4 – 1,411.6 K` | `403.0 – 1,372.4 K` | **`650.0 – 1,317.5 K`** |
| **Unseen Interior PDE MSE (`Mean \|R\|` / `P95`)** | `0.0378` (`0.127` / `0.355`) | `0.0217` (`0.108` / `0.290`) | `0.0072` (`0.061` / `0.169`) | **`3.7404`** (`0.344` / `0.991`) |
| **Max Thermal Gradient** | `507,124 K/m` | `450,683 K/m` | `575,363 K/m` | **`1,238,550 K/m`** |

| `v3.1` Balanced Audit | `v4` Bounded Neumann Audit |
| :---: | :---: |
| ![v3.1 Physics Audit](artifacts/plots/physics_audit_v3_1_balanced.png) | ![v4 Physics Audit](artifacts/plots/physics_audit_v4_bounded_neumann.png) |

> **Engineering Finding:** While `v3_1_balanced` minimized unconstrained interior residual (`0.0072`), it achieved smoothness by under-fitting the thin cooling-to-skin wall (`202 K` outer RMSE, `141.3 K` volumetric FDM RMSE, and `403 K` cold-wall undershoots). Introducing bounded sigmoid outputs, hard IC enforcement, spanwise Neumann BCs, and `y_scale = 3.0` in **`v4`** resolved the real `~1.2M K/m` thin-wall gradient, cutting outer-skin RMSE by **68.1%** and volumetric FDM error by **81.8%** while keeping `P95 |R| < 1.0`.

---

## Inverse Physics Discovery & Noise Robustness (`learn_alpha=True`)

Using `64` virtual thermocouples embedded strictly inside the solid blade wall (avoiding the internal cooling passage), AeroTwin jointly optimizes the neural field and a trainable `log_alpha_star` parameter to recover unknown Inconel 718 thermal conductivity ($k_{\text{true}} = 11.40\text{ W/(m·K)}$) from noisy sensor observations:

- **Bidirectional Initialization Consistency:** Starting from both `-40%` (`6.84 W/(m·K)`) and `+40%` (`15.96 W/(m·K)`) initial guesses converges to **`10.85 W/(m·K)`** and **`11.01 W/(m·K)`** (`1.34%` bidirectional spread).
- **Sensor Noise Robustness Sweep (`artifacts/logs/inverse_noise_sweep.json`):**

| Gaussian Sensor Noise ($\sigma$) | Recovered Conductivity ($k$) | Relative Error vs. `11.40 W/(m·K)` | Target (`< 5.0%`) |
| :---: | :---: | :---: | :---: |
| **`0 K`** | `11.01 W/(m·K)` | **`3.43%`** | Pass |
| **`±5 K`** | `10.85 W/(m·K)` | **`4.80%`** | Pass |
| **`±10 K`** | `10.97 W/(m·K)` | **`3.81%`** | Pass |

![Inverse Diffusivity Discovery Analysis](artifacts/plots/inverse_discovery_analysis.png)

---

## Interactive 3D WebGL Digital Twin (`frontend/` & `src/export_frames.py`)

**Live Deployment:** https://aero-twin-ten.vercel.app/

`src/export_frames.py` evaluates the `v4` checkpoint across `21` timestamps (`0.0–10.0 s` at `0.5 s` steps) on the structured blade surface mesh in **`4.08 s`** on CUDA (`650.0–1,319.1 K`, `Max |grad T| = 890,593 K/m`, `P95 |R| = 2.3033`):
- `artifacts/exports/blade_mesh.json` — `2,184` vertices, `4,212` triangle faces, and Inconel 718 metadata (`118.4 KB`).
- `artifacts/exports/thermal_frames.json` — per-vertex `temp_k`, `grad_k_per_m`, `abs_residual`, P95 residual cap, and frame telemetry (`986.4 KB`).

The **React + Vite + Three.js** workbench (`frontend/`) provides:
- **3-Mode Engineering Inspector:** Real-time GPU vertex-color switching across **Temperature (`K`)**, **Thermal Gradient (`K/m`)**, and **PDE Residual (`|R|`, P95-capped)**.
- **Non-Destructive Overheat Isolation:** Live `> 1,100 K` skin-area alert banner plus an overheat isolation toggle that dims safe zones while preserving peak hot-spot shading.
- **Virtual Thermocouples & Inverse Analytics Drawer:** Toggle `64` embedded 3D sensor probes with a translucent blade shell, raycast hover/click inspection, live noisy-vs-clean time-series traces, bidirectional $k$-convergence plots, and noise-sweep benchmarks.
- **Transient Playback & Viewport Controls:** `0–10 s` playback (`0.5x / 1x / 2x`), scrubber, wireframe topology overlay, and damped 360° orbit/zoom/pan controls.

---

## Repository Structure

```text
AeroTwin/
├── src/
│   ├── config.py              # Inconel 718 constants & non-dimensional unit converters
│   ├── geometry.py            # Hollow twisted NACA 2418 blade, LHS samplers & mesh builder
│   ├── model.py               # AeroTwinPINN (bounded hard-IC, y_scale, Fourier & learn_alpha)
│   ├── pde_heat.py            # Second-order autograd 3D Heat Equation residual & grad norm
│   ├── train_forward.py       # CUDA two-stage forward trainer (Adam warmup + L-BFGS polish)
│   ├── physics_audit.py       # 16,000-point unseen residual & Kelvin boundary auditor
│   ├── fdm_baseline.py        # Vectorized 3D explicit Finite-Difference ground-truth solver
│   ├── pinn_vs_fdm_audit.py   # 735k-point volumetric PINN vs. 3D FDM accuracy & speedup audit
│   ├── sensors.py             # 64-pin solid-wall virtual thermocouple generator
│   ├── train_inverse.py       # Joint inverse thermal diffusivity discovery trainer
│   ├── inverse_audit.py       # Bidirectional init & ±10 K noise robustness auditor
│   └── export_frames.py       # Three.js JSON exporter (mesh + 21-frame fields + P95 bounds)
├── tests/
│   ├── test_pinn_baseline.py  # Forward PINN, geometry, analytical PDE & v4 hard-IC tests
│   └── test_inverse_pinn.py   # Virtual thermocouple masking, conductivity & inverse grad tests
├── artifacts/
│   ├── exports/               # WebGL blade_mesh.json, thermal_frames.json & inverse_sensors.json
│   ├── logs/                  # Training histories, v1–v4 audits, FDM & inverse JSON logs
│   └── plots/                 # Physics audit, PINN-vs-FDM & inverse discovery PNG figures
├── frontend/                  # React + Vite + Three.js 3D Digital Twin workbench
│   ├── public/data/           # Served mesh, thermal frames & inverse analytics JSONs
│   └── src/                   # App.jsx, BladeViewport.jsx, InverseDrawer.jsx, utils/, styles.css
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1. Clone & Python Environment Setup (Python 3.11 + CUDA)

```bash
git clone https://github.com/AdityaIsOnGithub/AeroTwin.git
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
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

### 2. Run Verification Suite (`13/13` Tests)

Verifies Inconel 718 scaling, NACA 2418 coordinate invertibility, cooling-channel exclusion, exact analytical PDE residual ($\lvert\mathcal{R}\rvert < 10^{-5}$), `v4` hard-IC/bounded outputs, virtual thermocouple wall placement, and bidirectional inverse conductivity recovery:

```bash
python -m pytest -v
```

### 3. Train, Audit against 3D FDM, and Export WebGL Frames

```bash
# 1. Generate 3D Finite-Difference numerical ground truth (CUDA)
python -m src.fdm_baseline

# 2. Train v4 Bounded Neumann forward PINN (saves artifacts/checkpoints/forward_pinn.pt)
python -m src.train_forward

# 3. Run 16,000-point unseen Physics Audit and 735k-point PINN vs. 3D FDM benchmark
python -m src.physics_audit --tag v4_bounded_neumann
python -m src.pinn_vs_fdm_audit

# 4. Bake 21-frame WebGL mesh & thermal/residual JSONs
python -m src.export_frames
```

*(Pass `--cpu` if running without an NVIDIA GPU.)*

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
npm run lint
npm run dev
```

Open `http://localhost:5173` in your browser. To create a production build:

```bash
npm run build
```

---

## Project Milestones

- [x] **Week 1 — Core Physics Engine & Verification:** Inconel 718 non-dimensionalization, hollow NACA 2418 geometry, analytical verification suite, CUDA Adam + L-BFGS training, `v1` vs. `v2` Physics Audit, and WebGL JSON exporter.
- [x] **Week 2 / Mid-Review — `v3.1` Fourier PINN & 3D WebGL Workbench:** Multi-scale Fourier embeddings, React + Vite + Three.js blade inspector (**Temperature**, **Thermal Gradient**, **PDE Residual**), `0–10 s` playback, `> 1,100 K` overheat alerts, and live Vercel deployment.
- [x] **Week 3 — 3D FDM Baseline, Inverse Discovery & `v4` Bounded Neumann PINN:** 7-point 3D FDM ground-truth solver, `64`-pin inverse thermal diffusivity discovery (`< 5%` error up to `±10 K` noise, `1.34%` bidirectional spread), and `v4` thin-wall physics upgrade (`-81.8%` volumetric RMSE vs. `v3.1`, `95.0×` GPU speedup).
- [x] **Week 4 / Final Review — `v4` Digital Twin Sync & Verification:** Exported `v4` WebGL tensors to Vercel, added P95 residual colorbar capping, non-destructive overheat highlighting, embedded 3D thermocouple inspection + Inverse Analytics drawer, `13/13` passing tests, and Final Review documentation.

---

## Author

**Aditya Tiwari** ([@AdityaIsOnGithub](https://github.com/AdityaIsOnGithub))  
B.Tech CSE (AI) · Data Science & Machine Learning Intern, Infotact Solutions