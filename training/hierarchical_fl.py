from typing import Optional, Dict, Any

import numpy as np
import torch

from models.resnet_small import get_resnet18
from training.client_update import client_update
from utils.datasets import get_cifar10_loaders, partition_dataset
from utils.agg import fedavg, coordinate_median, trimmed_mean, krum
from utils.comms import model_bytes
from utils.compress import quantize_tensor, dequantize_tensor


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


def run_hierarchical(
    rounds: int = 20,
    n_clients: int = 50,
    edges: int = 5,
    clients_per_edge: int = 10,
    clients_selected_per_edge: int = 3,
    dp_config: Optional[dict] = None,
    edge_agg: str = "fedavg",
    cloud_agg: str = "fedavg",
    compression: Optional[dict] = None,
    adversary_ratio: float = 0.0,
    device: str = "cpu",
    krum_f: int = 1,
) -> Dict[str, Any]:
    """Run hierarchical FL and return metrics dict."""
    trainset, testloader = get_cifar10_loaders()
    splits = partition_dataset(trainset, n_clients=n_clients, iid=False, shards_per_client=2)

    # Assign clients to edges
    edge_assign = {
        e: list(range(e * clients_per_edge, (e + 1) * clients_per_edge))
        for e in range(edges)
    }

    cloud_model = get_resnet18().to(device)

    total_bytes_client_edge = 0
    total_bytes_edge_cloud = 0
    eps_history = []

    for r in range(rounds):
        edge_states = {}
        bytes_client_edge_round = 0
        bytes_edge_cloud_round = 0
        epsilons_round = []

        for e in range(edges):
            clients_here = edge_assign[e]
            if len(clients_here) == 0:
                continue

            num_sel = min(clients_selected_per_edge, len(clients_here))
            selected_clients = np.random.choice(clients_here, num_sel, replace=False)

            client_updates = []

            for c in selected_clients:
                is_adv = np.random.rand() < adversary_ratio
                attack = "sign_flip" if is_adv else None

                st, eps = client_update(
                    cloud_model,
                    splits[c],
                    trainset,
                    epochs=1,
                    batch_size=64,
                    device=device,
                    dp_config=dp_config,
                    attack=attack,
                )
                if eps is not None:
                    epsilons_round.append(eps)

                # optional quantization compression client -> edge
                if compression is not None and compression.get("type") == "quant":
                    bits = compression.get("bits", 8)
                    bytes_this = 0
                    qstate = {}
                    for k, v in st.items():
                        (q, scale), b = quantize_tensor(v, bits=bits)
                        qstate[k] = (q, scale)
                        bytes_this += b
                    st = qstate
                    bytes_client_edge_round += bytes_this
                else:
                    bytes_client_edge_round += model_bytes(st)

                client_updates.append(st)

            # Dequantize before aggregation
            processed_updates = []
            for u in client_updates:
                first_val = list(u.values())[0]
                if isinstance(first_val, tuple):
                    dec = {k: dequantize_tensor(u[k]).cpu() for k in u.keys()}
                    processed_updates.append(dec)
                else:
                    processed_updates.append({k: v.clone() for k, v in u.items()})

            # Edge-level robust aggregation
            if edge_agg == "median":
                edge_state = coordinate_median(processed_updates)
            elif edge_agg == "trimmed_mean":
                edge_state = trimmed_mean(processed_updates, trim_ratio=0.2)
            elif edge_agg == "krum":
                edge_state = krum(processed_updates, f=krum_f)
            else:
                edge_state = fedavg(processed_updates)

            edge_states[e] = edge_state
            bytes_edge_cloud_round += model_bytes(edge_state)

        # Cloud-level aggregation
        edge_state_list = list(edge_states.values())
        if not edge_state_list:
            continue

        if cloud_agg == "krum":
            new_cloud = krum(edge_state_list, f=krum_f)
        elif cloud_agg == "trimmed_mean":
            new_cloud = trimmed_mean(edge_state_list, trim_ratio=0.1)
        else:
            new_cloud = fedavg(edge_state_list)

        cloud_model.load_state_dict(new_cloud)

        total_bytes_client_edge += bytes_client_edge_round
        total_bytes_edge_cloud += bytes_edge_cloud_round

        eps_round = sum(epsilons_round) / len(epsilons_round) if epsilons_round else None
        eps_history.append(eps_round)

        test_acc_round = evaluate(cloud_model, testloader, device=device)
        print(
            f"[Hier] Round {r+1}/{rounds} bytes_ce={bytes_client_edge_round:.1f}, "
            f"bytes_ec={bytes_edge_cloud_round:.1f}, eps_round={eps_round}, "
            f"test_acc={test_acc_round:.4f}"
        )

    test_acc = evaluate(cloud_model, testloader, device=device)

    metrics = {
        "test_acc": test_acc,
        "bytes_client_edge": total_bytes_client_edge,
        "bytes_edge_cloud": total_bytes_edge_cloud,
        "total_bytes": total_bytes_client_edge + total_bytes_edge_cloud,
        "rounds_trained": rounds,
        "epsilon_per_round": eps_history,
        "epsilon_final": eps_history[-1] if eps_history and eps_history[-1] is not None else None,
    }

    import os

    os.makedirs("results", exist_ok=True)
    torch.save(cloud_model.state_dict(), "results/hier_resnet18_dp.pth")

    return metrics
