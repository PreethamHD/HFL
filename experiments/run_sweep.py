import os
import itertools
from typing import Optional, Dict, Any

import pandas as pd
import torch

from training.flat_fl import run_fedavg
from training.hierarchical_fl import run_hierarchical


def main():
    os.makedirs("results", exist_ok=True)

    params = {
        "noise_multipliers": [None, 0.5, 1.0],  # None => no DP
        "adversary_ratios": [0.0, 0.2],
        "compressions": [None, {"type": "quant", "bits": 8}],
    }

    rows = []
    for mode in ["flat", "hierarchical"]:
        for nm, adv, comp in itertools.product(
            params["noise_multipliers"], params["adversary_ratios"], params["compressions"]
        ):
            if nm is None:
                dp_config: Optional[Dict[str, Any]] = None
            else:
                dp_config = {
                    "engine": "opacus",
                    "noise_multiplier": nm,
                    "max_grad_norm": 1.0,
                    "delta": 1e-5,
                }

            device = "cuda" if torch.cuda.is_available() else "cpu"

            if mode == "flat":
                metrics = run_fedavg(
                    rounds=10,
                    n_clients=50,
                    clients_per_round=10,
                    device=device,
                    dp_config=dp_config,
                    adversary_ratio=adv,
                    aggregator="fedavg",
                )
            else:
                metrics = run_hierarchical(
                    rounds=10,
                    n_clients=50,
                    edges=5,
                    clients_per_edge=10,
                    clients_selected_per_edge=3,
                    device=device,
                    dp_config=dp_config,
                    adversary_ratio=adv,
                    compression=comp,
                    edge_agg="trimmed_mean",
                    cloud_agg="fedavg",
                )

            row = {
                "mode": mode,
                "noise_multiplier": nm,
                "adv_ratio": adv,
                "comp": str(comp),
                "test_acc": metrics["test_acc"],
                "bytes_client_edge": metrics["bytes_client_edge"],
                "bytes_edge_cloud": metrics["bytes_edge_cloud"],
                "total_bytes": metrics["total_bytes"],
                "epsilon_final": metrics["epsilon_final"],
                "epsilon_per_round": str(metrics["epsilon_per_round"]),
            }
            rows.append(row)
            df = pd.DataFrame(rows)
            df.to_csv("results/experiments_summary.csv", index=False)
            print("Saved partial results with", len(rows), "rows")

    print("Sweep complete.")


if __name__ == "__main__":
    main()
