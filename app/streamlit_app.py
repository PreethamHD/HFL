import ast
import os

import pandas as pd
import streamlit as st
import torch
from PIL import Image
from torchvision import transforms

from models.resnet_small import get_resnet18


st.set_page_config(layout="wide", page_title="Hierarchical FL on CIFAR-10")

st.title("Hierarchical Federated Learning - CIFAR-10 Experiments")

csv_path = "results/experiments_summary.csv"
if not os.path.exists(csv_path):
    st.warning("No experiments summary.csv found in results/. Run experiments/run_sweep.py first.")
    st.stop()

df = pd.read_csv(csv_path)

st.sidebar.header("Filters")
mode = st.sidebar.selectbox("Mode", options=df["mode"].unique())
adv_ratio = st.sidebar.selectbox("Adversary ratio", options=sorted(df["adv_ratio"].unique()))
comp_options = sorted(df["comp"].unique())
comp_choice = st.sidebar.selectbox("Compression", options=comp_options)

subset = df[
    (df["mode"] == mode)
    & (df["adv_ratio"] == adv_ratio)
    & (df["comp"] == comp_choice)
]

st.subheader("Filtered experiment runs")
st.dataframe(subset)

st.subheader("Accuracy vs Total Communication (filtered)")
if not subset.empty:
    st.caption("Each point is a run with a specific noise_multiplier.")
    st.scatter_chart(subset, x="total_bytes", y="test_acc")
else:
    st.info("No runs for the selected filter combination.")

st.subheader("Privacy loss (epsilon) per round")
if not subset.empty:
    nm_vals = [v for v in subset["noise_multiplier"].unique() if pd.notna(v)]
    if len(nm_vals) > 0:
        nm_choice = st.selectbox("Choose noise_multiplier for ε curve", options=nm_vals)
        chosen_row = subset[subset["noise_multiplier"] == nm_choice].iloc[0]
        eps_list_str = chosen_row.get("epsilon_per_round", "[]")
        try:
            eps_list = ast.literal_eval(eps_list_str)
        except Exception:
            eps_list = []
        if eps_list and eps_list[0] is not None:
            eps_df = pd.DataFrame(
                {"round": list(range(1, len(eps_list) + 1)), "epsilon": eps_list}
            )
            st.line_chart(eps_df, x="round", y="epsilon")
            if chosen_row["epsilon_final"] is not None:
                st.write(f"Final ε (from Opacus RDP accountant): **{chosen_row['epsilon_final']:.3f}**")
        else:
            st.info("No ε recorded for this run (either no DP or logging disabled).")
    else:
        st.info("DP not enabled for these runs (noise_multiplier is None).")
else:
    st.info("Select configurations that have DP enabled to see ε curves.")

st.subheader("Pre-generated plots")
if os.path.exists("results/acc_vs_bytes.png"):
    st.image("results/acc_vs_bytes.png", caption="Accuracy vs Bytes (all runs)", use_column_width=True)
if os.path.exists("results/acc_vs_bytes_eps.png"):
    st.image("results/acc_vs_bytes_eps.png", caption="Accuracy vs Bytes colored by epsilon", use_column_width=True)

st.subheader("Demo: Choose a trained model")
model_choice = st.selectbox(
    "Model checkpoint",
    options=[
        "results/central_resnet18.pth",
        "results/fedavg_resnet18_dp.pth",
        "results/hier_resnet18_dp.pth",
    ],
)

model = None
if st.button("Load model"):
    if not os.path.exists(model_choice):
        st.error(f"Checkpoint {model_choice} not found. Please train that model first.")
    else:
        model = get_resnet18()
        model.load_state_dict(torch.load(model_choice, map_location="cpu"))
        model.eval()
        st.success(f"Loaded model from {model_choice}")

uploaded = st.file_uploader("Upload a CIFAR-like image (32x32 or larger)")
if uploaded is not None:
    img = Image.open(uploaded).convert("RGB").resize((32, 32))
    st.image(img, caption="Uploaded image", use_column_width=False)
    if model is None:
        st.info("Load a model above to run inference.")
    else:
        preprocess = transforms.Compose([transforms.ToTensor()])
        inp = preprocess(img).unsqueeze(0)
        with torch.no_grad():
            out = model(inp)
            pred_idx = out.argmax(dim=1).item()
        st.write("Predicted class index:", pred_idx)

st.subheader("High-level Observations")
st.markdown(
    """- **Privacy (higher noise_multiplier ⇒ lower ε)**: increasing noise hurts accuracy but improves formal privacy.
- **Robust aggregators (median / trimmed mean / Krum)**: helps when some clients are adversarial, compared to plain FedAvg.
- **Communication (quantization)**: 8-bit quantization reduces bytes sent, with modest accuracy impact.
- **Hierarchical vs Flat FL**: hierarchical reduces edge-cloud traffic while still achieving competitive accuracy, especially when edges use robust aggregators.
"""
)
