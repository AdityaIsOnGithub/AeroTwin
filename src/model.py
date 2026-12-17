import math
from src.config import DEFAULT_CONFIG
import torch
import torch.nn as nn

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
    """Physics-Informed Neural Network predicting normalized blade temperature T*(x*, y*, z*, t*)."""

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
) -> None:
        super().__init__()
        
        self.use_fourier = use_fourier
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

        if initial_alpha_star <= 0:
            raise ValueError("initial_alpha_star must be strictly positive.")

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
            # Optimizing log(alpha*) guarantees physically valid alpha* > 0
            self.log_alpha_star = nn.Parameter(init_log_alpha)
        else:
            self.register_buffer("log_alpha_star", init_log_alpha)

    @property
    def alpha_star(self) -> torch.Tensor:
        """Current dimensionless thermal diffusivity alpha*."""
        return torch.exp(self.log_alpha_star)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        """
        Args:
            coords: Tensor of shape (N, in_dim) containing normalized (x*, y*, z*, t*, ...).
        Returns:
            Normalized temperature T* of shape (N, 1).
        """
        if self.encoder is not None:
            coords = self.encoder(coords)
        return self.net(coords)