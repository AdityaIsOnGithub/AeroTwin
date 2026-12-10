import math
import torch
import torch.nn as nn


class AeroTwinPINN(nn.Module):
    """Physics-Informed Neural Network predicting normalized blade temperature T*(x*, y*, z*, t*)."""

    def __init__(
        self,
        in_dim: int = 4,
        hidden_layers: int = 5,
        hidden_units: int = 64,
        out_dim: int = 1,
        learn_alpha: bool = False,
        initial_alpha_star: float = 0.32,
    ) -> None:
        super().__init__()
        if initial_alpha_star <= 0:
            raise ValueError("initial_alpha_star must be strictly positive.")

        layers: list[nn.Module] = []
        dims = [in_dim] + [hidden_units] * hidden_layers + [out_dim]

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
        return self.net(coords)