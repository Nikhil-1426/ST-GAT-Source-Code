"""Regime 2: Chronological Timestamp-Sorted Experiments (Stratified, Temporal-Block w/ Gap, Mixed-Label & Any-Attack)."""
import os
import json
import time
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

from common import (
    RESULTS_DIR,
    load_cicids2018,
    build_windows,
    prepare_split_features,
    build_knn_edges,
    STGATNet,
    train_and_eval_gnn,
    compute_all_metrics,
    summarize_seeds,
    paired_tests,
)

SEEDS = [42, 43, 44, 45, 46]
SEQ_LEN = 20
STRIDE = 20
KNN_K = 5
N_FEATURES = 35
MAX_EPOCHS = 60
PATIENCE = 15
OUT_PATH = os.path.join(RESULTS_DIR, "exp2_regime2_chronological.json")


def mixed_label_stats(y_enc, seq_len, class_names, benign_id):
    n_win = len(y_enc) // seq_len
    mat = y_enc[: n_win * seq_len].reshape(n_win, seq_len)
    last_lbl = mat[:, -1]
    mixed = np.array([len(set(row.tolist())) > 1 for row in mat])
    per_class = {}
    for c_id, c_name in enumerate(class_names):
        m = last_lbl == c_id
        n_c = int(m.sum())
        n_mix = int((m & mixed).sum())
        maj_match = sum(int(np.bincount(mat[i]).argmax()) == c_id for i in np.where(m)[0])
        per_class[c_name] = {
            "windows_last_flow": n_c,
            "mixed_windows": n_mix,
            "mixed_pct": round(100.0 * n_mix / max(n_c, 1), 2),
            "majority_equals_last": int(maj_match),
            "majority_match_pct": round(100.0 * maj_match / max(n_c, 1), 2),
        }
    return {
        "total_windows": int(n_win),
        "total_mixed": int(mixed.sum()),
        "total_mixed_pct": round(100.0 * float(mixed.mean()), 2),
        "per_class": per_class,
    }


def make_temporal_block_split(y_win, n_classes, gap=2):
    tr, va, te = [], [], []
    for c in range(n_classes):
        idx_c = np.where(y_win == c)[0]
        n = len(idx_c)
        n_tr = int(0.70 * n)
        n_va = int(0.15 * n)
        tr_end = max(1, n_tr - gap)
        va_start = n_tr
        va_end = max(va_start + 1, n_tr + n_va - gap)
        te_start = n_tr + n_va
        tr.extend(idx_c[:tr_end])
        va.extend(idx_c[va_start:va_end])
        te.extend(idx_c[te_start:])
    return np.sort(np.array(tr)), np.sort(np.array(va)), np.sort(np.array(te))


def run_protocol(tag, X_df, y_enc, seq_starts, last_idx, y_win, class_names, fixed_split=None, include_last_readout=True):
    n_classes = len(class_names)
    indices = np.arange(len(seq_starts))
    models = ["RF_Flow", "MLP_Flow", "RF_Window", "MLP_Window", "ST-GCN", "ST-GAT"]
    if include_last_readout:
        models.append("ST-GAT-Last")
    records = {m: [] for m in models}
    split_counts = None

    # Cache features & kNN if split is fixed (Temporal-Block)
    cached = {}
    for seed in SEEDS:
        print(f"\n--- {tag} | SEED {seed} ---", flush=True)
        if fixed_split is None:
            tr_idx, te_idx = train_test_split(indices, test_size=0.15, stratify=y_win, random_state=seed)
            tr_idx, va_idx = train_test_split(tr_idx, test_size=0.15 / 0.85, stratify=y_win[tr_idx], random_state=seed)
        else:
            tr_idx, va_idx, te_idx = fixed_split

        if split_counts is None:
            split_counts = {
                "train": int(len(tr_idx)),
                "val": int(len(va_idx)),
                "test": int(len(te_idx)),
                "train_per_class": dict(zip(class_names, np.bincount(y_win[tr_idx], minlength=n_classes).tolist())),
                "val_per_class": dict(zip(class_names, np.bincount(y_win[va_idx], minlength=n_classes).tolist())),
                "test_per_class": dict(zip(class_names, np.bincount(y_win[te_idx], minlength=n_classes).tolist())),
            }

        if fixed_split is not None and 42 in cached:
            X_sc, X_seq, Xt_all, edges_all = cached[42]
        else:
            X_sc, X_seq, _ = prepare_split_features(
                X_df, y_enc, seq_starts, y_win, tr_idx, seq_len=SEQ_LEN, n_features=N_FEATURES, seed=seed
            )
            Xt_all = torch.from_numpy(X_seq)
            edges_all = build_knn_edges(Xt_all, k=KNN_K)
            if fixed_split is not None:
                cached[42] = (X_sc, X_seq, Xt_all, edges_all)

        X_win_pool = np.concatenate([X_seq.mean(axis=1), X_seq.std(axis=1)], axis=1)
        X_flow_last = X_sc[last_idx]

        for nm, clf, Xtr, Xte in [
            ("RF_Flow", RandomForestClassifier(n_estimators=150, class_weight="balanced", random_state=seed, n_jobs=-1), X_flow_last[tr_idx], X_flow_last[te_idx]),
            ("MLP_Flow", MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=200, random_state=seed), X_flow_last[tr_idx], X_flow_last[te_idx]),
            ("RF_Window", RandomForestClassifier(n_estimators=150, class_weight="balanced", random_state=seed, n_jobs=-1), X_win_pool[tr_idx], X_win_pool[te_idx]),
            ("MLP_Window", MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=200, random_state=seed), X_win_pool[tr_idx], X_win_pool[te_idx]),
        ]:
            t_c = time.perf_counter()
            clf.fit(Xtr, y_win[tr_idx])
            tr_time = time.perf_counter() - t_c
            t_i = time.perf_counter()
            pred = clf.predict(Xte)
            inf_ms = 1000.0 * (time.perf_counter() - t_i) / len(te_idx)
            m = compute_all_metrics(y_win[te_idx], pred, n_classes)
            m.update({"train_time_s": tr_time, "inf_ms_per_window": inf_ms, "y_true": y_win[te_idx], "y_pred": pred})
            records[nm].append(m)
            print(f"  {nm:14s} | Acc={m['acc']:.4f} | MacroF1={m['f1_macro']:.4f}", flush=True)

        Xt_tr = Xt_all[tr_idx]
        edges_tr = edges_all[tr_idx]
        y_tr = y_win[tr_idx]

        deep_list = [
            ("ST-GCN", dict(spatial_type="GCN", readout="mean")),
            ("ST-GAT", dict(spatial_type="GAT", readout="mean")),
        ]
        if include_last_readout:
            deep_list.append(("ST-GAT-Last", dict(spatial_type="GAT", readout="last")))

        for nm, kw in deep_list:
            m, yt, yp = train_and_eval_gnn(
                lambda kws=kw: STGATNet(n_features=N_FEATURES, n_classes=n_classes, seq_len=SEQ_LEN, **kws),
                Xt_tr,
                edges_tr,
                y_tr,
                Xt_all,
                edges_all,
                y_win,
                va_idx,
                te_idx,
                n_classes=n_classes,
                seq_len=SEQ_LEN,
                n_features=N_FEATURES,
                lr=2e-3,
                max_epochs=MAX_EPOCHS,
                patience=PATIENCE,
                seed=seed,
            )
            m.update({"y_true": yt, "y_pred": yp})
            records[nm].append(m)
            print(
                f"  {nm:14s} | Acc={m['acc']:.4f} | MacroF1={m['f1_macro']:.4f} | BalAcc={m['bal_acc']:.4f} | ep={m['best_epoch']}/{m['epochs_ran']} | {m['train_time_s']:.1f}s",
                flush=True,
            )

    gat_f1s = [r["f1_macro"] for r in records["ST-GAT"]]
    stat_tests = {}
    for other in [m for m in models if m != "ST-GAT"]:
        stat_tests[f"ST-GAT_vs_{other}"] = paired_tests(gat_f1s, [r["f1_macro"] for r in records[other]])

    return {
        "protocol": tag,
        "split_counts": split_counts,
        "models": {k: summarize_seeds(v, n_classes, class_names) for k, v in records.items()},
        "paired_tests_macro_f1": stat_tests,
    }


def main():
    t0 = time.perf_counter()
    print("Loading CSE-CIC-IDS-2018 (Regime 2: Timestamp-sorted)...", flush=True)
    _, y_orig, le_orig = load_cicids2018(sort_by_timestamp=False)
    X_df, y_enc, le = load_cicids2018(sort_by_timestamp=True)
    class_names = le.classes_.tolist()
    n_classes = len(class_names)
    benign_id = int(np.where(le.classes_ == "Benign")[0][0])

    mixed_orig = mixed_label_stats(y_orig, SEQ_LEN, le_orig.classes_.tolist(), int(np.where(le_orig.classes_ == "Benign")[0][0]))
    mixed_ts = mixed_label_stats(y_enc, SEQ_LEN, class_names, benign_id)

    seq_starts, last_idx, y_win_last = build_windows(len(X_df), y_enc, SEQ_LEN, STRIDE, label_mode="last", benign_id=benign_id)
    _, _, y_win_any = build_windows(len(X_df), y_enc, SEQ_LEN, STRIDE, label_mode="any_attack", benign_id=benign_id)

    out = {
        "mixed_label_analysis": {
            "original_csv_order": mixed_orig,
            "timestamp_sorted_order": mixed_ts,
        },
        "protocols": {},
    }

    out["protocols"]["ts_stratified_lastflow"] = run_protocol(
        "TS-Sorted + Stratified + LastFlow (5 seeds)",
        X_df, y_enc, seq_starts, last_idx, y_win_last, class_names, fixed_split=None, include_last_readout=True
    )
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    tb_split = make_temporal_block_split(y_win_last, n_classes, gap=2)
    out["protocols"]["ts_temporal_block_lastflow"] = run_protocol(
        "TS-Sorted + TemporalBlock(gap=2) + LastFlow (5 seeds)",
        X_df, y_enc, seq_starts, last_idx, y_win_last, class_names, fixed_split=tb_split, include_last_readout=True
    )
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    out["protocols"]["ts_stratified_anyattack"] = run_protocol(
        "TS-Sorted + Stratified + AnyAttack (5 seeds)",
        X_df, y_enc, seq_starts, last_idx, y_win_any, class_names, fixed_split=None, include_last_readout=False
    )
    out["elapsed_s"] = float(time.perf_counter() - t0)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nRegime 2 complete in {out['elapsed_s']:.1f}s -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
