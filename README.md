# Hierarchical Federated Learning on CIFAR-10

This project compares:

- Centralized training on CIFAR-10
- Flat Federated Learning (FedAvg and robust aggregators)
- Hierarchical Federated Learning (clients → edges → cloud)

It integrates:

- Differential Privacy via Opacus DP-SGD with RDP accounting
- Robust aggregation (Median, Trimmed Mean, Krum)
- Communication-efficiency via model-size-based byte counting and optional quantization
- End-to-end experiment logging and a Streamlit app to explore results and demo trained models.

## Setup

```bash
python -m venv venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Running

1. Train centralized baseline:

```bash
python training/central_training.py
```

2. Run a small sweep of FL experiments:

```bash
python experiments/run_sweep.py
```

3. Generate plots:

```bash
python experiments/analyze_results.py
```

4. Launch Streamlit app:

```bash
streamlit run app/streamlit_app.py
```
