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
    """
    Evaluate the 3D unsteady Heat Equation residual and spatial gradient magnitude via PyTorch autograd.

    Args:
        model: AeroTwinPINN instance.
        x, y, z, t: Normalized coordinate tensors of shape (N, 1).
        extra_inputs: Optional parametric inputs of shape (N, K) (e.g., cooling efficiency).

    Returns:
        Dictionary with keys:
            - "T_star": Predicted normalized temperature (N, 1)
            - "residual": Heat equation PDE residual R (N, 1)
            - "grad_norm_star": Spatial thermal gradient norm ||grad* T*|| (N, 1)
            - "pde_loss": Mean squared PDE residual scalar
    """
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

    # First-order spatiotemporal derivatives in one autograd pass
    t_x, t_y, t_z, t_t = torch.autograd.grad(
        outputs=t_star,
        inputs=(x, y, z, t),
        grad_outputs=ones,
        create_graph=True,
        retain_graph=True,
    )

    # Second-order spatial derivatives for the 3D Laplacian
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