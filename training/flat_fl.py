from typing import Optional, Dict, Any

import numpy as np
import torch

from models.resnet_small import get_resnet18
from training.client_update import client_update
from utils.datasets import get_cifar10_loaders, partition_dataset
from utils.agg import fedavg, coordinate_median, trimmed_mean, krum
from utils.comms import model_bytes


def evaluate(model, testloader, device: str = "cpu") -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in testloader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            preds = out.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    return correct / total


def run_fedavg(
    rounds: int = 20,
    n_clients: int = 50,
    clients_per_round: int = 10,
    device: str = "cpu",
    dp_config: Optional[dict] = None,
    adversary_ratio: float = 0.0,
    compress: Optional[dict] = None,
    aggregator: str = "fedavg",
    agg_kwargs: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run flat FL (FedAvg or robust agg) and return metrics dict."""
    if agg_kwargs is None:
        agg_kwargs = {}

    trainset, testloader = get_cifar10_loaders()
    splits = partition_dataset(trainset, n_clients=n_clients, iid=False, shards_per_client=2)

    global_model = get_resnet18().to(device)

    total_bytes_client_edge = 0
    eps_history = []

    for r in range(rounds):
        selected = np.random.choice(n_clients, clients_per_round, replace=False)
        updates = []
        epsilons = []
        bytes_sent_this_round = 0

        for c in selected:
            is_adv = np.random.rand() < adversary_ratio
            attack = "sign_flip" if is_adv else None

            st, eps = client_update(
                global_model,
                splits[c],
                trainset,
                epochs=1,
                batch_size=64,
                device=device,
                dp_config=dp_config,
                attack=attack,
            )

            bytes_sent_this_round += model_bytes(st)
            updates.append(st)
            if eps is not None:
                epsilons.append(eps)

        if aggregator == "median":
            agg_state = coordinate_median(updates)
        elif aggregator == "trimmed_mean":
            trim_ratio = agg_kwargs.get("trim_ratio", 0.2)
            agg_state = trimmed_mean(updates, trim_ratio=trim_ratio)
        elif aggregator == "krum":
            f = agg_kwargs.get("f", 1)
            agg_state = krum(updates, f=f)
        else:
            agg_state = fedavg(updates)

        global_model.load_state_dict(agg_state)

        total_bytes_client_edge += bytes_sent_this_round
        round_eps = sum(epsilons) / len(epsilons) if epsilons else None
        eps_history.append(round_eps)

        test_acc_round = evaluate(global_model, testloader, device=device)
        print(
            f"[Flat] Round {r+1}/{rounds} bytes={bytes_sent_this_round:.1f}, "
            f"eps_round={round_eps}, test_acc={test_acc_round:.4f}"
        )

    test_acc = evaluate(global_model, testloader, device=device)

    metrics = {
        "test_acc": test_acc,
        "bytes_client_edge": total_bytes_client_edge,
        "bytes_edge_cloud": 0,
        "total_bytes": total_bytes_client_edge,
        "rounds_trained": rounds,
        "epsilon_per_round": eps_history,
        "epsilon_final": eps_history[-1] if eps_history and eps_history[-1] is not None else None,
    }

    import os

    os.makedirs("results", exist_ok=True)
    torch.save(global_model.state_dict(), "results/fedavg_resnet18_dp.pth")

    return metrics
