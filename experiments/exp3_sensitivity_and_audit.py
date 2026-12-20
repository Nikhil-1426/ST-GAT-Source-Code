"""Sensitivity analysis (T in {10, 20, 40}, k in {3, 5, 10}), Regime 2 Temporal-Block ablations, and PCA scaling check."""
import os
import json
import time
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

from common import (
    RESULTS_DIR,
    load_cicids2018,
    build_windows,
    prepare_split_features,
    build_knn_edges,
    STGATNet,
    train_and_eval_gnn,
    summarize_seeds,
)

SEEDS_SENS = [42, 43, 44]
SEEDS_ABL = [42, 43, 44, 45, 46]
MAX_EPOCHS = 60
PATIENCE = 15
OUT_PATH = os.path.join(RESULTS_DIR, "exp3_sensitivity_and_audit.json")


def make_temporal_block_split(y_win, n_classes, gap=2):
    tr, va, te = [], [], []
    for c in range(n_classes):
        idx_c = np.where(y_win == c)[0]
        n = len(idx_c)
        n_tr = int(0.70 * n)
        n_va = int(0.15 * n)
        tr.extend(idx_c[: max(1, n_tr - gap)])
        va.extend(idx_c[n_tr : max(n_tr + 1, n_tr + n_va - gap)])
        te.extend(idx_c[n_tr + n_va :])
    return np.sort(np.array(tr)), np.sort(np.array(va)), np.sort(np.array(te))


def run_tk_config(X_df, y_enc, class_names, seq_len, knn_k, sort_by_ts=False):
    n_classes = len(class_names)
    seq_starts, _, y_win = build_windows(len(X_df), y_enc, seq_len=seq_len, stride=seq_len, label_mode="last")
    indices = np.arange(len(seq_starts))
    recs = []
    for seed in SEEDS_SENS:
        tr_idx, te_idx = train_test_split(indices, test_size=0.15, stratify=y_win, random_state=seed)
        tr_idx, va_idx = train_test_split(tr_idx, test_size=0.15 / 0.85, stratify=y_win[tr_idx], random_state=seed)
        _, X_seq, _ = prepare_split_features(
            X_df, y_enc, seq_starts, y_win, tr_idx, seq_len=seq_len, n_features=35, seed=seed
        )
        Xt_all = torch.from_numpy(X_seq)
        edges_all = build_knn_edges(Xt_all, k=knn_k)
        m, yt, yp = train_and_eval_gnn(
            lambda: STGATNet(n_features=35, n_classes=n_classes, seq_len=seq_len, spatial_type="GAT"),
            Xt_all[tr_idx],
            edges_all[tr_idx],
            y_win[tr_idx],
            Xt_all,
            edges_all,
            y_win,
            va_idx,
            te_idx,
            n_classes=n_classes,
            seq_len=seq_len,
            n_features=35,
            lr=2e-3,
            max_epochs=MAX_EPOCHS,
            patience=PATIENCE,
            seed=seed,
        )
        m.update({"y_true": yt, "y_pred": yp})
        recs.append(m)
        print(
            f"  [ts={sort_by_ts} T={seq_len} k={knn_k} seed={seed}] Acc={m['acc']:.4f} MacroF1={m['f1_macro']:.4f} BalAcc={m['bal_acc']:.4f} ({m['train_time_s']:.1f}s)",
            flush=True,
        )
    return summarize_seeds(recs, n_classes, class_names)


def run_regime2_tb_ablations(X_ts, y_ts, class_names):
    n_classes = len(class_names)
    seq_starts, _, y_win = build_windows(len(X_ts), y_ts, seq_len=20, stride=20, label_mode="last")
    tr_idx, va_idx, te_idx = make_temporal_block_split(y_win, n_classes, gap=2)
    _, X_seq, _ = prepare_split_features(X_ts, y_ts, seq_starts, y_win, tr_idx, seq_len=20, n_features=35, seed=42)
    Xt_all = torch.from_numpy(X_seq)
    edges_all = build_knn_edges(Xt_all, k=5)

    abls = [
        ("Abl_NoRawConcat", dict(spatial_type="GAT", concat_raw=False)),
        ("Abl_NoAttn", dict(spatial_type="GAT", use_attn=False)),
        ("Abl_NoSpatial", dict(spatial_type="GAT", use_spatial=False)),
        ("Abl_NoLSTM", dict(spatial_type="GAT", use_lstm=False, use_attn=False)),
    ]
    out = {}
    for nm, kw in abls:
        recs = []
        for seed in SEEDS_ABL:
            m, yt, yp = train_and_eval_gnn(
                lambda kws=kw: STGATNet(n_features=35, n_classes=n_classes, seq_len=20, **kws),
                Xt_all[tr_idx],
                edges_all[tr_idx],
                y_win[tr_idx],
                Xt_all,
                edges_all,
                y_win,
                va_idx,
                te_idx,
                n_classes=n_classes,
                seq_len=20,
                n_features=35,
                lr=2e-3,
                max_epochs=MAX_EPOCHS,
                patience=PATIENCE,
                seed=seed,
            )
            m.update({"y_true": yt, "y_pred": yp})
            recs.append(m)
            print(f"  [R2-TB {nm} seed={seed}] Acc={m['acc']:.4f} MacroF1={m['f1_macro']:.4f} ({m['train_time_s']:.1f}s)", flush=True)
        out[nm] = summarize_seeds(recs, n_classes, class_names)
    return out


def main():
    t0 = time.perf_counter()
    X_orig, y_orig, le_orig = load_cicids2018(sort_by_timestamp=False)
    X_ts, y_ts, le_ts = load_cicids2018(sort_by_timestamp=True)
    class_names = le_orig.classes_.tolist()

    top15_var = X_orig.var().sort_values(ascending=False).head(15).index.tolist()
    pca_unscaled = PCA(n_components=2, random_state=42).fit(X_orig[top15_var].values)
    X_scaled_all = MinMaxScaler().fit_transform(X_orig[top15_var].values)
    pca_scaled = PCA(n_components=2, random_state=42).fit(X_scaled_all)
    pca_info = {
        "unscaled_top15_var_explained": [float(x) for x in pca_unscaled.explained_variance_ratio_],
        "unscaled_top15_var_sum": float(pca_unscaled.explained_variance_ratio_.sum()),
        "minmax_scaled_top15_var_explained": [float(x) for x in pca_scaled.explained_variance_ratio_],
        "minmax_scaled_top15_var_sum": float(pca_scaled.explained_variance_ratio_.sum()),
    }
    print("PCA variance explained:", pca_info, flush=True)

    print("\n=== Regime 2 Temporal-Block Ablations (5 seeds) ===", flush=True)
    r2_abl = run_regime2_tb_ablations(X_ts, y_ts, le_ts.classes_.tolist())

    configs = [(10, 5), (20, 5), (40, 5), (20, 3), (20, 10)]
    sens_r1, sens_ts = {}, {}
    for seq_len, knn_k in configs:
        key = f"T{seq_len}_k{knn_k}"
        print(f"\n--- Sensitivity Regime 1: {key} ---", flush=True)
        sens_r1[key] = run_tk_config(X_orig, y_orig, class_names, seq_len, knn_k, sort_by_ts=False)

    for seq_len, knn_k in configs:
        key = f"T{seq_len}_k{knn_k}"
        print(f"\n--- Sensitivity TS-Sorted: {key} ---", flush=True)
        sens_ts[key] = run_tk_config(X_ts, y_ts, le_ts.classes_.tolist(), seq_len, knn_k, sort_by_ts=True)

    out = {
        "pca_analysis": pca_info,
        "regime2_temporal_block_ablations": r2_abl,
        "sensitivity_regime1": sens_r1,
        "sensitivity_ts_sorted": sens_ts,
        "elapsed_s": float(time.perf_counter() - t0),
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSensitivity & R2 ablations complete in {out['elapsed_s']:.1f}s -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
