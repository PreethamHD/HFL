from typing import Dict, List, Tuple

import numpy as np
import torch


StateDict = Dict[str, torch.Tensor]


def fedavg(updates: List[StateDict]) -> StateDict:
    """Standard FedAvg over a list of state dicts."""
    avg: StateDict = {}
    n = len(updates)
    for k in updates[0].keys():
        vals = torch.stack([u[k].float() for u in updates], dim=0)
        avg[k] = torch.mean(vals, dim=0)
    return avg


def coordinate_median(updates: List[StateDict]) -> StateDict:
    """Coordinate-wise median aggregation."""
    med: StateDict = {}
    for k in updates[0].keys():
        vals = torch.stack([u[k].float() for u in updates], dim=0)
        med[k] = torch.median(vals, dim=0).values
    return med


def trimmed_mean(updates: List[StateDict], trim_ratio: float = 0.1) -> StateDict:
    """Coordinate-wise trimmed mean aggregation."""
    tm: StateDict = {}
    m = len(updates)
    t = int(m * trim_ratio)

    for k in updates[0].keys():
        vals = torch.stack([u[k].float() for u in updates], dim=0)  # [m, ...]
        vals_sorted, _ = torch.sort(vals, dim=0)
        if 2 * t >= m:
            trimmed = vals_sorted
        else:
            trimmed = vals_sorted[t : m - t]
        tm[k] = torch.mean(trimmed, dim=0)
    return tm


# ----- Helpers for Krum -----


def state_to_vector(state_dict: StateDict) -> Tuple[torch.Tensor, List[Tuple[str, torch.Size, int]]]:
    """Flatten state_dict into a single vector and return metadata."""
    vecs = []
    meta: List[Tuple[str, torch.Size, int]] = []
    for k, v in state_dict.items():
        t = v.detach().view(-1).float()
        vecs.append(t)
        meta.append((k, v.shape, v.numel()))
    flat = torch.cat(vecs)
    return flat, meta


def vector_to_state(
    vec: torch.Tensor,
    meta: List[Tuple[str, torch.Size, int]],
    template_state: StateDict,
) -> StateDict:
    """Reconstruct a state_dict from flat vector using metadata and template_state."""
    state: StateDict = {}
    offset = 0
    for (k, shape, numel) in meta:
        chunk = vec[offset : offset + numel].view(shape)
        tmpl = template_state[k]
        chunk = chunk.to(dtype=tmpl.dtype, device=tmpl.device)
        state[k] = chunk
        offset += numel
    return state


def krum(updates: List[StateDict], f: int = 1, device=None) -> StateDict:
    """Krum aggregation (Byzantine-resilient).

    Args:
        updates: list of client state_dicts.
        f: maximum number of Byzantine clients.
    """
    m = len(updates)
    if m <= 2 * f + 2:
        raise ValueError(f"Krum requires m > 2f + 2, got m={m}, f={f}")

    flat_updates = []
    meta = None
    for sd in updates:
        flat, meta = state_to_vector(sd)
        flat_updates.append(flat)

    X = torch.stack(flat_updates, dim=0)  # [m, d]
    if device is None:
        device = X.device
    X = X.to(device)

    # pairwise squared distances
    dist = torch.cdist(X, X, p=2) ** 2  # [m, m]
    for i in range(m):
        dist[i, i] = float("inf")

    scores = []
    to_keep = m - f - 2
    for i in range(m):
        sorted_dists, _ = torch.sort(dist[i])
        score = torch.sum(sorted_dists[:to_keep])
        scores.append(score.item())

    chosen_idx = int(np.argmin(scores))
    chosen_vec = X[chosen_idx].cpu()

    template = updates[0]
    chosen_state = vector_to_state(chosen_vec, meta, template)
    return chosen_state
