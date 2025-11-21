from typing import Tuple

import numpy as np
import torch


def quantize_tensor(tensor: torch.Tensor, bits: int = 8) -> Tuple[Tuple[torch.Tensor, float], float]:
    """Symmetric uniform quantization to `bits` bits.

    Returns ((q, scale), bytes_count).
    """
    qmin = -(2 ** (bits - 1))
    qmax = (2 ** (bits - 1)) - 1
    max_val = tensor.abs().max()
    if max_val == 0:
        return (torch.zeros_like(tensor, dtype=torch.int32), 1.0), 0.0

    scale = max_val / qmax
    q = (tensor / scale).round().clamp(qmin, qmax).to(torch.int32)
    bytes_count = tensor.numel() * (bits / 8.0)
    return (q, float(scale)), bytes_count


def dequantize_tensor(q_scale_pair: Tuple[torch.Tensor, float]) -> torch.Tensor:
    q, scale = q_scale_pair
    return q.float() * scale


def top_k_sparsify(tensor: torch.Tensor, k: int):
    """Return indices and values of top-k absolute values with estimated bytes count."""
    flat = tensor.view(-1)
    k = min(k, flat.numel())
    if k <= 0:
        idx = torch.zeros(0, dtype=torch.int64)
        vals = torch.zeros(0, dtype=torch.float32)
    else:
        _, idx = torch.topk(flat.abs(), k)
        vals = flat[idx]
    bytes_count = idx.numel() * (4 + 4)  # int32 index + float32 value
    return idx.cpu().numpy(), vals.cpu().numpy(), bytes_count
