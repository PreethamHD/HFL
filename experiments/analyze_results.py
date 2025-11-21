import os
import ast

import matplotlib.pyplot as plt
import pandas as pd


def main():
    csv_path = "results/experiments_summary.csv"
    if not os.path.exists(csv_path):
        print("No results file found at", csv_path)
        return

    df = pd.read_csv(csv_path)

    # Accuracy vs total bytes scatter
    plt.figure()
    for mode in df["mode"].unique():
        sub = df[df["mode"] == mode]
        plt.scatter(sub["total_bytes"], sub["test_acc"], label=mode)
    plt.xscale("log")
    plt.xlabel("Total bytes transmitted (log scale)")
    plt.ylabel("Test accuracy")
    plt.legend()
    os.makedirs("results", exist_ok=True)
    plt.tight_layout()
    plt.savefig("results/acc_vs_bytes.png")
    plt.close()

    # 3D-like projection: epsilon vs bytes vs accuracy (2D scatter, color by epsilon)
    plt.figure()
    eps = df["epsilon_final"].fillna(0.0)
    sc = plt.scatter(df["total_bytes"], df["test_acc"], c=eps, cmap="viridis")
    plt.xscale("log")
    plt.xlabel("Total bytes transmitted (log scale)")
    plt.ylabel("Test accuracy")
    cb = plt.colorbar(sc)
    cb.set_label("epsilon_final")
    plt.tight_layout()
    plt.savefig("results/acc_vs_bytes_eps.png")
    plt.close()

    print("Saved plots to results/acc_vs_bytes.png and results/acc_vs_bytes_eps.png")


if __name__ == "__main__":
    main()
