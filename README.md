# ST-GAT: A Leakage-Free Spatio-Temporal Graph Attention Framework for Robust Network Intrusion Detection

Official experiment code, dataset subset, split indices, and multi-seed evaluation results for **ST-GAT**.

## Repository Structure

- `CIC 2018/CICIDS 2018.csv` — Curated 9-day CSE-CIC-IDS-2018 flow subset (`248,528` raw rows; `248,447` cleaned flows across 10 classes).
- `experiments/common.py` — Leakage-controlled preprocessing pipeline, overlap-free windowing ($S = T = 20$), train-only Random Forest feature selection ($D = 35$) + `MinMaxScaler`, intra-window $k$-NN graph construction ($k = 5$), `STGATNet`, `EMAPrototypes`, and paired statistical tests.
- `experiments/exp1_regime1_5seeds.py` — Regime 1 (`5` seeds: `42–46`): overlap-free stratified windows on benchmark CSV ordering across `ST-GAT`, `ST-GCN`, imbalance strategies (`GAT_SMOTE`, `GAT_MetricProto`, `GAT_BalancedSampler`), ablations, and classical baselines (`MLP_Window`, `RF_Window`, `MLP_Flow`, `RF_Flow`).
- `experiments/exp2_regime2_chronological.py` — Regime 2 (`5` seeds: `42–46`): strictly `Timestamp`-sorted chronological evaluation across `TS-Stratified (LastFlow)`, contiguous `Temporal-Block (gap=2)`, `AnyAttack` window labelling, `ST-GAT-Last`, and mixed-label window auditing.
- `experiments/exp3_sensitivity_and_audit.py` — PCA scaling check, `5`-seed Regime 2 `Temporal-Block` ablations, and `3`-seed $(T, k)$ sensitivity sweeps ($T \in \{10, 20, 40\}$, $k \in \{3, 5, 10\}$).
- `results/` — Saved JSON outputs (`exp1_regime1_5seeds.json`, `exp2_regime2_chronological.json`, `exp3_sensitivity_and_audit.json`) containing per-seed metrics, paired tests, and exact `train_idx` / `val_idx` / `test_idx` split indices.

## Setup & Reproduction

```bash
pip install -r requirements.txt
python experiments/exp1_regime1_5seeds.py
python experiments/exp2_regime2_chronological.py
python experiments/exp3_sensitivity_and_audit.py
```

All scripts automatically detect CUDA GPUs (`torch.cuda.is_available()`) and fall back to CPU execution.
