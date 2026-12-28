from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import torch
from scipy.stats import qmc


@dataclass(frozen=True)
class BladeGeometryConfig:
    """Parametric definition of a twisted hollow NACA 2418 turbine blade in normalized [0, 1]^3 space."""

    # NACA 4-digit airfoil parameters (NACA 2418: 2% camber at 40% chord, 18% thickness)
    max_camber: float = 0.02
    camber_pos: float = 0.40
    thickness: float = 0.18

    # Spanwise 3D shaping (z in [0, 1])
    root_chord: float = 1.00
    tip_chord: float = 0.75
    max_twist_deg: float = 25.0

    # Internal elliptical cooling channel in local (u, v) chord coordinates
    cool_u_center: float = 0.32
    cool_r_u: float = 0.09
    cool_r_v: float = 0.042

    # Smooth combustor ignition ramp time constant in normalized time t* (0.08 -> 0.8s in 10s window)
    ignition_tau: float = 0.08

class TurbineBladeGeometry:
    """Procedural 3D hollow turbine blade geometry, collocation sampler, and surface mesh builder."""

    def __init__(self, cfg: BladeGeometryConfig = BladeGeometryConfig()) -> None:
        self.cfg = cfg

    # ------------------------------------------------------------------
    # Airfoil profile & coordinate transforms
    # ------------------------------------------------------------------
    def _chord_scale(self, z: np.ndarray) -> np.ndarray:
        return self.cfg.root_chord + (self.cfg.tip_chord - self.cfg.root_chord) * z

    def _twist_rad(self, z: np.ndarray) -> np.ndarray:
        return np.deg2rad(self.cfg.max_twist_deg) * z

    def camber_line(self, u: np.ndarray) -> np.ndarray:
        """Mean camber line y_c(u) for normalized chord u in [0, 1]."""
        m = self.cfg.max_camber
        p = self.cfg.camber_pos
        u_clipped = np.clip(u, 0.0, 1.0)
        front = (m / (p ** 2)) * (2.0 * p * u_clipped - u_clipped ** 2)
        rear = (m / ((1.0 - p) ** 2)) * ((1.0 - 2.0 * p) + 2.0 * p * u_clipped - u_clipped ** 2)
        return np.where(u_clipped < p, front, rear)

    def half_thickness(self, u: np.ndarray) -> np.ndarray:
        """Closed-trailing-edge NACA thickness half-width y_t(u)."""
        u_clipped = np.clip(u, 0.0, 1.0)
        return 5.0 * self.cfg.thickness * (
            0.2969 * np.sqrt(u_clipped)
            - 0.1260 * u_clipped
            - 0.3516 * (u_clipped ** 2)
            + 0.2843 * (u_clipped ** 3)
            - 0.1036 * (u_clipped ** 4)
        )

    def local_to_global(
        self, u: np.ndarray, v: np.ndarray, z: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Map local chord-normalized (u, v, z) to global normalized (x, y, z) in [0, 1]^3."""
        c = self._chord_scale(z)
        theta = self._twist_rad(z)
        x_loc = (u - 0.5) * c
        y_loc = v * c

        cos_t = np.cos(theta)
        sin_t = np.sin(theta)
        x = 0.5 + x_loc * cos_t - y_loc * sin_t
        y = 0.5 + x_loc * sin_t + y_loc * cos_t
        return x, y, z

    def global_to_local(
        self, x: np.ndarray, y: np.ndarray, z: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Inverse map from global (x, y, z) to local blade-section coordinates (u, v)."""
        c = self._chord_scale(z)
        theta = self._twist_rad(z)
        dx = x - 0.5
        dy = y - 0.5

        cos_t = np.cos(theta)
        sin_t = np.sin(theta)
        x_loc = dx * cos_t + dy * sin_t
        y_loc = -dx * sin_t + dy * cos_t

        u = (x_loc / c) + 0.5
        v = y_loc / c
        return u, v

    def is_inside_solid(self, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Return boolean mask for points strictly inside the solid blade wall (excluding cooling channel)."""
        in_span = (z >= 0.0) & (z <= 1.0)
        u, v = self.global_to_local(x, y, z)
        in_chord = (u >= 0.0) & (u <= 1.0)

        yc = self.camber_line(u)
        yt = self.half_thickness(u)
        in_airfoil = np.abs(v - yc) <= yt

        # Exclude internal cooling passage ellipse centered on the camber line
        cool_dist_sq = ((u - self.cfg.cool_u_center) / self.cfg.cool_r_u) ** 2 + (
            (v - yc) / self.cfg.cool_r_v
        ) ** 2
        outside_cooling = cool_dist_sq >= 1.0

        return in_span & in_chord & in_airfoil & outside_cooling

    # ------------------------------------------------------------------
    # Boundary temperature profile
    # ------------------------------------------------------------------
    def outer_surface_temp_star(
        self, u: np.ndarray, z: np.ndarray, t: np.ndarray | None = None
    ) -> np.ndarray:
        """
        Physically grounded normalized outer gas-surface temperature T* in [0.0, 1.0].
        Peaks at the leading edge (u -> 0) and blade tip (z -> 1), with a smooth combustor
        ignition ramp (1 - exp(-t* / tau)) so t* = 0 matches the cold-start initial condition.
        """
        steady_t_star = np.clip(0.75 + 0.25 * np.exp(-3.5 * u) - 0.10 * (1.0 - z), 0.55, 1.0)
        if t is None:
            return steady_t_star
        ramp = 1.0 - np.exp(-np.maximum(t, 0.0) / self.cfg.ignition_tau)
        return steady_t_star * ramp

    # ------------------------------------------------------------------
    # Collocation, Boundary & Initial Condition Samplers
    # ------------------------------------------------------------------
    def sample_interior(
        self, n_points: int, seed: int = 42, use_lhs: bool = True
    ) -> Dict[str, np.ndarray]:
        """Sample interior solid-wall collocation points (x, y, z, t) with uniform volumetric density."""
        rng = np.random.default_rng(seed)
        collected = []
        total = 0
        batch_size = max(n_points * 12, 4096)
        iteration = 0

        while total < n_points:
            if use_lhs:
                sampler = qmc.LatinHypercube(d=4, seed=seed + iteration)
                raw = sampler.random(n=batch_size)
            else:
                raw = rng.random((batch_size, 4))

            x = raw[:, 0]
            y = 0.15 + 0.70 * raw[:, 1]  # Tight vertical bounding box around twisted blade
            z = raw[:, 2]
            t = raw[:, 3]

            mask = self.is_inside_solid(x, y, z)
            if np.any(mask):
                pts = np.stack([x[mask], y[mask], z[mask], t[mask]], axis=1)
                collected.append(pts)
                total += pts.shape[0]
            iteration += 1

        all_pts = np.concatenate(collected, axis=0)[:n_points]
        return {
            "x": all_pts[:, 0:1].astype(np.float32),
            "y": all_pts[:, 1:2].astype(np.float32),
            "z": all_pts[:, 2:3].astype(np.float32),
            "t": all_pts[:, 3:4].astype(np.float32),
        }

    def sample_outer_surface(self, n_points: int, seed: int = 101) -> Dict[str, np.ndarray]:
        rng = np.random.default_rng(seed)
        n_uniform = n_points // 2
        n_cosine = (n_points * 3) // 10
        n_cool_band = n_points - n_uniform - n_cosine

        u_uniform = rng.uniform(1e-4, 1.0 - 1e-4, size=n_uniform)
        s_cos = rng.random(n_cosine)
        u_cosine = np.clip(0.5 * (1.0 - np.cos(np.pi * s_cos)), 1e-4, 1.0 - 1e-4)
        u_cool = rng.uniform(0.18, 0.46, size=n_cool_band)

        u = np.concatenate([u_uniform, u_cosine, u_cool])
        rng.shuffle(u)

        sign = rng.choice([-1.0, 1.0], size=n_points)
        v = self.camber_line(u) + sign * self.half_thickness(u)
        z = rng.random(n_points)
        t = rng.random(n_points)

        x, y, z = self.local_to_global(u, v, z)
        t_star = self.outer_surface_temp_star(u, z, t=t)

        return {
            "x": x[:, None].astype(np.float32),
            "y": y[:, None].astype(np.float32),
            "z": z[:, None].astype(np.float32),
            "t": t[:, None].astype(np.float32),
            "T_star": t_star[:, None].astype(np.float32),
        }

    def sample_cooling_channel(self, n_points: int, seed: int = 202) -> Dict[str, np.ndarray]:
        rng = np.random.default_rng(seed)
        phi = rng.uniform(0.0, 2.0 * np.pi, size=n_points)
        u = self.cfg.cool_u_center + self.cfg.cool_r_u * np.cos(phi)
        v = self.camber_line(u) + self.cfg.cool_r_v * np.sin(phi)
        z = rng.random(n_points)
        t = rng.random(n_points)

        x, y, z = self.local_to_global(u, v, z)
        t_star = np.zeros(n_points, dtype=np.float32)

        return {
            "x": x[:, None].astype(np.float32),
            "y": y[:, None].astype(np.float32),
            "z": z[:, None].astype(np.float32),
            "t": t[:, None].astype(np.float32),
            "T_star": t_star[:, None],
        }

    def sample_initial_condition(
        self, n_points: int, seed: int = 303, initial_t_star: float = 0.0
    ) -> Dict[str, np.ndarray]:
        pts = self.sample_interior(n_points=n_points, seed=seed, use_lhs=True)
        pts["t"] = np.zeros_like(pts["t"], dtype=np.float32)
        pts["T_star"] = np.full_like(pts["t"], fill_value=initial_t_star, dtype=np.float32)
        return pts

    def sample_span_neumann(self, n_points: int, seed: int = 404) -> Dict[str, np.ndarray]:
        rng = np.random.default_rng(seed)
        collected = []
        total = 0
        batch_size = max(n_points * 12, 4096)

        while total < n_points:
            x = rng.random(batch_size)
            y = 0.15 + 0.70 * rng.random(batch_size)
            z = rng.choice([0.0, 1.0], size=batch_size)
            t = rng.random(batch_size)
            mask = self.is_inside_solid(x, y, z)
            if np.any(mask):
                pts = np.stack([x[mask], y[mask], z[mask], t[mask]], axis=1)
                collected.append(pts)
                total += pts.shape[0]

        all_pts = np.concatenate(collected, axis=0)[:n_points]
        return {
            "x": all_pts[:, 0:1].astype(np.float32),
            "y": all_pts[:, 1:2].astype(np.float32),
            "z": all_pts[:, 2:3].astype(np.float32),
            "t": all_pts[:, 3:4].astype(np.float32),
        }

    def sample_training_batch(
        self,
        n_interior: int = 12000,
        n_outer: int = 3000,
        n_cooling: int = 2000,
        n_ic: int = 3000,
        device: str = "cpu",
        seed: int = 42,
        n_neumann: int = 0,
    ) -> Dict[str, Dict[str, torch.Tensor]]:
        datasets = {
            "interior": self.sample_interior(n_interior, seed=seed),
            "outer_bc": self.sample_outer_surface(n_outer, seed=seed + 1),
            "cooling_bc": self.sample_cooling_channel(n_cooling, seed=seed + 2),
            "initial": self.sample_initial_condition(n_ic, seed=seed + 3),
        }
        if n_neumann > 0:
            datasets["neumann_bc"] = self.sample_span_neumann(n_neumann, seed=seed + 4)
        return {
            split: {
                k: torch.tensor(v, dtype=torch.float32, device=device)
                for k, v in arrays.items()
            }
            for split, arrays in datasets.items()
        }
    # ------------------------------------------------------------------
    # Structured 3D Surface Mesh (Ready for Three.js / PyVista Export)
    # ------------------------------------------------------------------
    def generate_surface_mesh(
        self, n_chord: int = 40, n_span: int = 28
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Build a structured triangle mesh of the outer turbine blade surface with outward normals.

        Returns:
            vertices: float32 array of shape (V, 3) with normalized (x, y, z) coordinates.
            faces: int32 array of shape (F, 3) with triangle vertex indices.
        """
        s = np.linspace(0.0, 1.0, n_chord)
        u_half = 0.5 * (1.0 - np.cos(np.pi * s))  # Smooth cosine clustering at LE/TE

        # Upper surface (LE -> TE), then lower surface (TE -> LE, excluding duplicate endpoints)
        u_upper = u_half
        v_upper = self.camber_line(u_upper) + self.half_thickness(u_upper)

        u_lower = u_half[-2:0:-1]
        v_lower = self.camber_line(u_lower) - self.half_thickness(u_lower)

        u_loop = np.concatenate([u_upper, u_lower])
        v_loop = np.concatenate([v_upper, v_lower])
        n_profile = u_loop.shape[0]

        z_levels = np.linspace(0.0, 1.0, n_span)
        vertices_list = []

        for z_val in z_levels:
            z_arr = np.full(n_profile, z_val)
            x, y, z = self.local_to_global(u_loop, v_loop, z_arr)
            vertices_list.append(np.stack([x, y, z], axis=1))

        vertices = np.concatenate(vertices_list, axis=0).astype(np.float32)

        faces_list = []
        for j in range(n_span - 1):
            row0 = j * n_profile
            row1 = (j + 1) * n_profile
            for i in range(n_profile):
                ni = (i + 1) % n_profile
                p00 = row0 + i
                p01 = row0 + ni
                p10 = row1 + i
                p11 = row1 + ni
                # Outward-facing counter-clockwise winding
                faces_list.append([p00, p10, p01])
                faces_list.append([p01, p10, p11])

        faces = np.array(faces_list, dtype=np.int32)
        return vertices, faces
