import math
import torch
import torch.nn as nn
from src.config import DEFAULT_CONFIG


class FourierFeatureEmbedding(nn.Module):
    def __init__(
        self,
        in_dim: int,
        num_features: int = 64,
        sigma_low: float = 1.5,
        sigma_high: float = 6.0,
        seed: int = 42,
    ) -> None:
        super().__init__()
        half = num_features // 2
        rest = num_features - half
        gen = torch.Generator().manual_seed(seed)
        b_low = torch.randn(in_dim, half, generator=gen) * sigma_low
        b_high = torch.randn(in_dim, rest, generator=gen) * sigma_high
        if in_dim >= 4:
            b_high[3, :] *= 0.4
        self.register_buffer("B", torch.cat([b_low, b_high], dim=1))
        self.out_dim = in_dim + 2 * num_features

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        proj = coords @ self.B
        return torch.cat([coords, torch.sin(proj), torch.cos(proj)], dim=-1)


class AeroTwinPINN(nn.Module):
    def __init__(
        self,
        in_dim: int = 4,
        hidden_layers: int = 5,
        hidden_units: int = 64,
        out_dim: int = 1,
        learn_alpha: bool = False,
        initial_alpha_star: float = DEFAULT_CONFIG.alpha_star,
        use_fourier: bool = False,
        fourier_features: int = 64,
        fourier_sigma_low: float = 1.5,
        fourier_sigma_high: float = 6.0,
        y_scale: float = 1.0,
        hard_ic_tau: float = 0.0,
        bound_output: bool = False,
    ) -> None:
        super().__init__()

        if initial_alpha_star <= 0:
            raise ValueError("initial_alpha_star must be strictly positive.")

        self.use_fourier = use_fourier
        self.y_scale = float(y_scale)
        self.hard_ic_tau = float(hard_ic_tau)
        self.bound_output = bool(bound_output)

        if use_fourier:
            self.encoder = FourierFeatureEmbedding(
                in_dim=in_dim,
                num_features=fourier_features,
                sigma_low=fourier_sigma_low,
                sigma_high=fourier_sigma_high,
            )
            first_in_dim = self.encoder.out_dim
        else:
            self.encoder = None
            first_in_dim = in_dim

        layers: list[nn.Module] = []
        dims = [first_in_dim] + [hidden_units] * hidden_layers + [out_dim]

        for i in range(len(dims) - 1):
            linear = nn.Linear(dims[i], dims[i + 1])
            nn.init.xavier_uniform_(linear.weight)
            nn.init.zeros_(linear.bias)
            layers.append(linear)
            if i < len(dims) - 2:
                layers.append(nn.Tanh())

        self.net = nn.Sequential(*layers)
        self.learn_alpha = learn_alpha

        init_log_alpha = torch.tensor([math.log(initial_alpha_star)], dtype=torch.float32)
        if learn_alpha:
            self.log_alpha_star = nn.Parameter(init_log_alpha)
        else:
            self.register_buffer("log_alpha_star", init_log_alpha)

    @property
    def alpha_star(self) -> torch.Tensor:
        return torch.exp(self.log_alpha_star)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        t_coord = coords[:, 3:4] if self.hard_ic_tau > 0.0 and coords.shape[1] >= 4 else None
        if self.y_scale != 1.0 and coords.shape[1] >= 2:
            y_scaled = 0.5 + (coords[:, 1:2] - 0.5) * self.y_scale
            coords = torch.cat([coords[:, 0:1], y_scaled, coords[:, 2:]], dim=1)
        if self.encoder is not None:
            coords = self.encoder(coords)
        out = self.net(coords)
        if self.bound_output:
            out = torch.sigmoid(out)
        if t_coord is not None:
            ramp = 1.0 - torch.exp(-t_coord / self.hard_ic_tau)
            out = out * ramp
        return out