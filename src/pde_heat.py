from typing import Dict, Optional
import torch
from src.model import AeroTwinPINN


def _ensure_grad(tensor: torch.Tensor) -> torch.Tensor:
    return tensor if tensor.requires_grad else tensor.detach().requires_grad_(True)


def compute_heat_residual(
    model: AeroTwinPINN,
    x: torch.Tensor,
    y: torch.Tensor,
    z: torch.Tensor,
    t: torch.Tensor,
    extra_inputs: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    x = _ensure_grad(x)
    y = _ensure_grad(y)
    z = _ensure_grad(z)
    t = _ensure_grad(t)

    parts = [x, y, z, t]
    if extra_inputs is not None:
        parts.append(extra_inputs)
    coords = torch.cat(parts, dim=1)

    t_star = model(coords)
    ones = torch.ones_like(t_star)

    t_x, t_y, t_z, t_t = torch.autograd.grad(
        outputs=t_star,
        inputs=(x, y, z, t),
        grad_outputs=ones,
        create_graph=True,
        retain_graph=True,
    )

    t_xx = torch.autograd.grad(t_x, x, grad_outputs=ones, create_graph=True, retain_graph=True)[0]
    t_yy = torch.autograd.grad(t_y, y, grad_outputs=ones, create_graph=True, retain_graph=True)[0]
    t_zz = torch.autograd.grad(t_z, z, grad_outputs=ones, create_graph=True, retain_graph=True)[0]

    laplacian = t_xx + t_yy + t_zz
    residual = t_t - model.alpha_star * laplacian
    grad_norm_star = torch.sqrt(t_x ** 2 + t_y ** 2 + t_z ** 2 + 1e-12)

    return {
        "T_star": t_star,
        "residual": residual,
        "grad_norm_star": grad_norm_star,
        "pde_loss": torch.mean(residual ** 2),
    }


def compute_span_neumann_loss(
    model: AeroTwinPINN,
    x: torch.Tensor,
    y: torch.Tensor,
    z: torch.Tensor,
    t: torch.Tensor,
) -> torch.Tensor:
    z = _ensure_grad(z)
    coords = torch.cat([x, y, z, t], dim=1)
    t_star = model(coords)
    t_z = torch.autograd.grad(
        outputs=t_star,
        inputs=z,
        grad_outputs=torch.ones_like(t_star),
        create_graph=True,
        retain_graph=True,
    )[0]
    return torch.mean(t_z ** 2)