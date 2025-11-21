import math
import torch


def clip_and_noise(model, max_grad_norm: float, noise_multiplier: float, device: str = "cpu"):
    """Simple DP-SGD step: global L2 gradient clipping + Gaussian noise.

    This is kept for comparison / ablations. For rigorous accounting,
    prefer Opacus-based DP in training.client_update.
    """
    total_norm = 0.0
    for p in model.parameters():
        if p.grad is None:
            continue
        param_norm = p.grad.data.norm(2)
        total_norm += param_norm.item() ** 2
    total_norm = math.sqrt(total_norm)

    clip_coef = max_grad_norm / (total_norm + 1e-6)
    if clip_coef < 1.0:
        for p in model.parameters():
            if p.grad is None:
                continue
            p.grad.data.mul_(clip_coef)

    for p in model.parameters():
        if p.grad is None:
            continue
        noise = torch.normal(
            mean=0.0,
            std=noise_multiplier * max_grad_norm,
            size=p.grad.data.shape,
            device=device,
        )
        p.grad.data.add_(noise)
