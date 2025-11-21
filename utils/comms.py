from typing import Dict

import torch


def model_bytes(state_dict: Dict[str, torch.Tensor], dtype_size: int = 4) -> int:
    """Approximate number of bytes for a model state_dict (assuming float32)."""
    total = 0
    for _, v in state_dict.items():
        total += v.numel() * dtype_size
    return total
