"""Regime 1: 5-seed evaluation on overlap-free windows (Section 3.1 clean features) with SMOTE & consistent ablations."""
import os
import json
import time
import numpy as np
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
    apply_window_smote,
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
OUT_PATH = os.path.join(RESULTS_DIR, "exp1_regime1_5seeds.json")


def main():
    t0 = time.perf_counter()
    print("Loading CSE-CIC-IDS-2018 (Regime 1: clean Section 3.1 features)...", flush=True)
    X_df, y_enc, le = load_cicids2018(sort_by_timestamp=False)
    n_classes = len(le.classes_)
    class_names = le.classes_.tolist()
    seq_starts, last_idx, y_win = build_windows(len(X_df), y_enc, SEQ_LEN, STRIDE, label_mode="last")
    indices = np.arange(len(seq_starts))

    model_names = [
        "ST-GAT",
        "ST-GCN",
        "GAT_BalancedSampler",
        "GAT_MetricProto",
        "GAT_SMOTE",
        "Abl_NoRawConcat",
        "Abl_NoAttn",
        "Abl_NoSpatial",
        "Abl_NoLSTM",
        "RF_Flow",
        "MLP_Flow",
        "RF_Window",
        "MLP_Window",
    ]
    records = {m: [] for m in model_names}
    split_records = {}

    for seed in SEEDS:
        print(f"\n==================== REGIME 1 | SEED {seed} ====================", flush=True)
        tr_idx, te_idx = train_test_split(indices, test_size=0.15, stratify=y_win, random_state=seed)
        tr_idx, va_idx = train_test_split(tr_idx, test_size=0.15 / 0.85, stratify=y_win[tr_idx], random_state=seed)
        if seed == 42:
            split_records["seed42"] = {
                "train_idx": tr_idx.tolist(),
                "val_idx": va_idx.tolist(),
                "test_idx": te_idx.tolist(),
                "train_counts": dict(zip(class_names, np.bincount(y_win[tr_idx], minlength=n_classes).tolist())),
                "val_counts": dict(zip(class_names, np.bincount(y_win[va_idx], minlength=n_classes).tolist())),
                "test_counts": dict(zip(class_names, np.bincount(y_win[te_idx], minlength=n_classes).tolist())),
            }

        X_sc, X_seq, top_feats = prepare_split_features(
            X_df, y_enc, seq_starts, y_win, tr_idx, seq_len=SEQ_LEN, n_features=N_FEATURES, seed=seed
        )
        X_win_pool = np.concatenate([X_seq.mean(axis=1), X_seq.std(axis=1)], axis=1)
        X_flow_last = X_sc[last_idx]

        # Classical baselines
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
            print(f"  {nm:20s} | Acc={m['acc']:.4f} | MacroF1={m['f1_macro']:.4f}", flush=True)

        # Graph construction
        Xt_all = torch.from_numpy(X_seq)
        edges_all = build_knn_edges(Xt_all, k=KNN_K)
        Xt_tr = Xt_all[tr_idx]
        edges_tr = edges_all[tr_idx]
        y_tr = y_win[tr_idx]

        # Train-only SMOTE windows (cap at 2000 per minority class to balance without 7.4x explosion)
        X_sm, y_sm = apply_window_smote(X_seq[tr_idx], y_tr, cap_per_class=2000, k=KNN_K, seed=seed)
        Xt_sm = torch.from_numpy(X_sm)
        edges_sm = build_knn_edges(Xt_sm, k=KNN_K)

        deep_configs = [
            ("ST-GAT", dict(spatial_type="GAT"), Xt_tr, edges_tr, y_tr, False, True, False),
            ("ST-GCN", dict(spatial_type="GCN"), Xt_tr, edges_tr, y_tr, False, True, False),
            ("GAT_BalancedSampler", dict(spatial_type="GAT"), Xt_tr, edges_tr, y_tr, True, True, False),
            ("GAT_MetricProto", dict(spatial_type="GAT", is_proto=True), Xt_tr, edges_tr, y_tr, True, False, True),
            ("GAT_SMOTE", dict(spatial_type="GAT"), Xt_sm, edges_sm, y_sm, False, True, False),
            ("Abl_NoRawConcat", dict(spatial_type="GAT", concat_raw=False), Xt_tr, edges_tr, y_tr, False, True, False),
            ("Abl_NoAttn", dict(spatial_type="GAT", use_attn=False), Xt_tr, edges_tr, y_tr, False, True, False),
            ("Abl_NoSpatial", dict(spatial_type="GAT", use_spatial=False), Xt_tr, edges_tr, y_tr, False, True, False),
            ("Abl_NoLSTM", dict(spatial_type="GAT", use_lstm=False, use_attn=False), Xt_tr, edges_tr, y_tr, False, True, False),
        ]

        for nm, kw, x_tr_cur, e_tr_cur, y_tr_cur, use_samp, use_cw, is_pr in deep_configs:
            m, yt, yp = train_and_eval_gnn(
                lambda kws=kw: STGATNet(n_features=N_FEATURES, n_classes=n_classes, seq_len=SEQ_LEN, **kws),
                x_tr_cur,
                e_tr_cur,
                y_tr_cur,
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
                use_weighted_sampler=use_samp,
                use_class_weights=use_cw,
                is_proto=is_pr,
            )
            m.update({"y_true": yt, "y_pred": yp})
            records[nm].append(m)
            print(
                f"  {nm:20s} | Acc={m['acc']:.4f} | MacroF1={m['f1_macro']:.4f} | BalAcc={m['bal_acc']:.4f} | ep={m['best_epoch']}/{m['epochs_ran']} | {m['train_time_s']:.1f}s",
                flush=True,
            )

        # Save incremental checkpoint after each seed
        partial = {
            "regime": "Regime 1: Label-grouped CSV order, Clean Section 3.1 Features, 5 Repeated Stratified Splits",
            "seeds_completed": SEEDS[: SEEDS.index(seed) + 1],
            "class_names": class_names,
            "splits": split_records,
            "models": {
                k: summarize_seeds(v, n_classes, class_names)
                for k, v in records.items()
                if len(v) > 0
            },
        }
        with open(OUT_PATH, "w", encoding="utf-8") as f:
            json.dump(partial, f, indent=2)

    # Final statistical tests against ST-GAT
    gat_f1s = [r["f1_macro"] for r in records["ST-GAT"]]
    stat_tests = {}
    for other in [m for m in model_names if m != "ST-GAT"]:
        other_f1s = [r["f1_macro"] for r in records[other]]
        stat_tests[f"ST-GAT_vs_{other}"] = paired_tests(gat_f1s, other_f1s)

    final_out = {
        "regime": "Regime 1: Label-grouped CSV order, Clean Section 3.1 Features, 5 Repeated Stratified Splits",
        "seeds": SEEDS,
        "elapsed_s": float(time.perf_counter() - t0),
        "class_names": class_names,
        "splits": split_records,
        "models": {k: summarize_seeds(v, n_classes, class_names) for k, v in records.items()},
        "paired_tests_macro_f1": stat_tests,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(final_out, f, indent=2)

    print("\n=== REGIME 1 FINAL SUMMARY (5 SEEDS) ===", flush=True)
    for k, v in sorted(final_out["models"].items(), key=lambda x: x[1]["f1_macro"]["mean"], reverse=True):
        print(
            f"  {k:20s} | Acc={v['acc']['mean']:.4f}±{v['acc']['std_sample']:.4f} | "
            f"MacroF1={v['f1_macro']['mean']:.4f}±{v['f1_macro']['std_sample']:.4f} "
            f"(95% CI ±{v['f1_macro']['ci95']:.4f})",
            flush=True,
        )
    print(f"Saved to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
