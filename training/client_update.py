from typing import Optional, Tuple
import copy

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset

from opacus import PrivacyEngine

from utils.dp import clip_and_noise


def client_update(
    global_model: torch.nn.Module,
    data_idx,
    trainset,
    epochs: int = 1,
    batch_size: int = 64,
    device: str = "cpu",
    dp_config: Optional[dict] = None,
    attack: Optional[str] = None,
) -> Tuple[dict, Optional[float]]:
    """Perform local client training. Returns (state_dict, epsilon).epsilon is None if no Opacus engine is used."""
    model = copy.deepcopy(global_model).to(device)

    optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4)
    subset = Subset(trainset, data_idx)
    loader = DataLoader(subset, batch_size=batch_size, shuffle=True)
    criterion = nn.CrossEntropyLoss()

    use_opacus = dp_config is not None and dp_config.get("engine", "opacus") == "opacus"
    privacy_engine = None
    epsilon = None

    if use_opacus:
        privacy_engine = PrivacyEngine()
        model, optimizer, loader = privacy_engine.make_private(
            module=model,
            optimizer=optimizer,
            data_loader=loader,
            noise_multiplier=dp_config["noise_multiplier"],
            max_grad_norm=dp_config["max_grad_norm"],
        )

    for _ in range(epochs):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()

            if dp_config is not None and not use_opacus:
                clip_and_noise(
                    model,
                    max_grad_norm=dp_config["max_grad_norm"],
                    noise_multiplier=dp_config["noise_multiplier"],
                    device=device,
                )

            optimizer.step()

    if use_opacus and privacy_engine is not None:
        delta = dp_config.get("delta", 1e-5)
        epsilon = privacy_engine.get_epsilon(delta)

    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if attack == "sign_flip":
        for k in state.keys():
            state[k] = -state[k]

    return state, epsilon
