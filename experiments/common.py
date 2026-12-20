"""Shared data, graph, model, training, and statistical evaluation utilities for ST-GAT experiments."""
import os
import time
import copy
import random
import numpy as np
import pandas as pd
from scipy import stats
from imblearn.over_sampling import SMOTE, RandomOverSampler
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
    classification_report,
)
from sklearn.utils.class_weight import compute_class_weight

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch_geometric.nn import GCNConv, GATv2Conv

torch.set_num_threads(min(12, os.cpu_count() or 8))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(BASE_DIR, "CIC 2018", "CICIDS 2018.csv")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

DROP_CLASSES = [
    "SQL Injection",
    "Brute Force -Web",
    "Brute Force -XSS",
    "DDOS attack-LOIC-UDP",
]
DROP_COLS = [
    "Timestamp",
    "Dst Port",
    "Fwd PSH Flags",
    "Bwd PSH Flags",
    "Fwd URG Flags",
    "Bwd URG Flags",
    "Flow Byts/s",
    "Flow Pkts/s",
]


def load_cicids2018(sort_by_timestamp=False):
    """Load and clean CSE-CIC-IDS-2018 strictly matching Section 3.1."""
    df_raw = pd.read_csv(CSV_PATH, low_memory=False)
    df_raw = df_raw[df_raw["Label"] != "Label"]
    df_raw = df_raw[~df_raw["Label"].isin(DROP_CLASSES)].copy()

    df_raw["_ts"] = pd.to_datetime(df_raw["Timestamp"], dayfirst=True, errors="coerce")
    df_raw = df_raw.drop(columns=[c for c in DROP_COLS if c in df_raw.columns])

    for col in df_raw.columns:
        if col not in ("Label", "_ts"):
            df_raw[col] = pd.to_numeric(df_raw[col], errors="coerce")

    df_raw = df_raw.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    df_raw["Protocol"] = df_raw["Protocol"].astype(int).astype(str)
    df_raw = pd.get_dummies(df_raw, columns=["Protocol"], dtype=float)

    if sort_by_timestamp:
        df_raw = df_raw.sort_values("_ts", kind="mergesort").reset_index(drop=True)

    le = LabelEncoder()
    y_enc = le.fit_transform(df_raw["Label"])
    X_df = df_raw.drop(columns=["Label", "_ts"])
    return X_df, y_enc, le


def build_windows(X_len, y_enc, seq_len=20, stride=20, label_mode="last", benign_id=0):
    """Create disjoint window start indices and window-level labels."""
    seq_starts = list(range(0, X_len - seq_len + 1, stride))
    last_idx = np.array([s + seq_len - 1 for s in seq_starts], dtype=np.int64)
    if label_mode == "last":
        y_win = y_enc[last_idx].copy()
    elif label_mode == "any_attack":
        mat = y_enc[: len(seq_starts) * seq_len].reshape(len(seq_starts), seq_len)
        y_win = np.empty(len(seq_starts), dtype=np.int64)
        for i, row in enumerate(mat):
            atk = row[row != benign_id]
            if len(atk) == 0:
                y_win[i] = benign_id
            else:
                vals, cnts = np.unique(atk, return_counts=True)
                y_win[i] = vals[np.argmax(cnts)]
    else:
        raise ValueError(f"Unknown label_mode={label_mode}")
    return np.array(seq_starts, dtype=np.int64), last_idx, y_win


def prepare_split_features(X_df, y_enc, seq_starts, y_win, tr_idx, seq_len=20, n_features=35, seed=42):
    """Fit RF feature selector and MinMaxScaler strictly on training-window flows."""
    tr_flows = np.concatenate([np.arange(s, s + seq_len) for s in seq_starts[tr_idx]])
    rf_sel = RandomForestClassifier(n_estimators=50, random_state=seed, n_jobs=-1)
    rf_sel.fit(X_df.iloc[tr_flows].values, y_enc[tr_flows])
    top_feats = (
        pd.Series(rf_sel.feature_importances_, index=X_df.columns)
        .sort_values(ascending=False)
        .head(n_features)
        .index.tolist()
    )
    scaler = MinMaxScaler()
    scaler.fit(X_df.iloc[tr_flows][top_feats])
    X_sc = scaler.transform(X_df[top_feats]).astype(np.float32)
    X_seq = np.array([X_sc[s : s + seq_len] for s in seq_starts], dtype=np.float32)
    return X_sc, X_seq, top_feats


def build_knn_edges(X_seq_tensor, k=5):
    """Build intra-window directed k-NN edge indices using vectorized torch.cdist."""
    N, T, _ = X_seq_tensor.shape
    eff_k = min(k, T - 1)
    dists = torch.cdist(X_seq_tensor, X_seq_tensor)
    _, topk = torch.topk(dists, k=eff_k + 1, largest=False, dim=-1)
    dst = topk[:, :, 1:]
    src = torch.arange(T).view(1, T, 1).expand(N, T, eff_k)
    return torch.stack([src.reshape(N, -1), dst.reshape(N, -1)], dim=1)


def apply_window_smote(X_seq_train, y_train, cap_per_class=2000, k=5, seed=42):
    """Apply SMOTE strictly on training windows (flattened to 2D) and reconstruct (T, D) windows."""
    N, T, D = X_seq_train.shape
    X_flat = X_seq_train.reshape(N, T * D)
    counts = pd.Series(y_train).value_counts().sort_index()
    valid_k = max(1, min(k, int(counts.min()) - 1))
    if int(counts.min()) <= valid_k:
        pre = {int(c): max(int(counts[c]), valid_k + 1) for c in counts.index}
        X_flat, y_train = RandomOverSampler(sampling_strategy=pre, random_state=seed).fit_resample(X_flat, y_train)
        counts = pd.Series(y_train).value_counts().sort_index()
    target = min(int(counts.max()), cap_per_class)
    over = {int(c): target for c in counts.index if counts[c] < target}
    if over:
        sm = SMOTE(random_state=seed, k_neighbors=valid_k, sampling_strategy=over)
        X_flat, y_train = sm.fit_resample(X_flat, y_train)
    X_aug = X_flat.reshape(-1, T, D).astype(np.float32)
    return X_aug, y_train.astype(np.int64)


class SpatialBlock(nn.Module):
    def __init__(self, in_c, out_c, stype="GAT"):
        super().__init__()
        if stype == "GCN":
            self.conv = GCNConv(in_c, out_c)
        else:
            self.conv = GATv2Conv(in_c, out_c // 4, heads=4)
        self.bn = nn.BatchNorm1d(out_c)

    def forward(self, x, edge_index):
        return F.relu(self.bn(self.conv(x, edge_index)))


class STGATNet(nn.Module):
    def __init__(
        self,
        n_features=35,
        n_classes=10,
        seq_len=20,
        spatial_type="GAT",
        is_proto=False,
        use_spatial=True,
        use_lstm=True,
        use_attn=True,
        concat_raw=True,
        readout="mean",
    ):
        super().__init__()
        self.seq_len = seq_len
        self.n_features = n_features
        self.use_spatial = use_spatial
        self.use_lstm = use_lstm
        self.use_attn = use_attn
        self.concat_raw = concat_raw
        self.readout = readout

        if use_spatial:
            self.spatial = SpatialBlock(n_features, 32, stype=spatial_type)
        temporal_in = (32 + n_features) if (use_spatial and concat_raw) else (32 if use_spatial else n_features)

        if use_lstm:
            self.lstm = nn.LSTM(
                input_size=temporal_in,
                hidden_size=64,
                num_layers=2,
                batch_first=True,
                bidirectional=True,
                dropout=0.2,
            )
            hidden_dim = 128
        else:
            self.lstm = None
            hidden_dim = temporal_in

        if use_attn and use_lstm:
            self.attn = nn.MultiheadAttention(embed_dim=128, num_heads=4, batch_first=True, dropout=0.2)
        else:
            self.attn = None

        self.bn1 = nn.BatchNorm1d(hidden_dim)
        if not is_proto:
            self.fc = nn.Sequential(
                nn.Linear(hidden_dim, 64),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(64, n_classes),
            )
        else:
            self.fc = nn.Sequential(
                nn.Linear(hidden_dim, 64),
                nn.ReLU(),
                nn.Linear(64, 64),
            )

    def forward(self, bx, bedge, B):
        T = self.seq_len
        raw = bx.view(B, T, -1)
        parts = []
        if self.use_spatial:
            parts.append(self.spatial(bx, bedge).view(B, T, -1))
        if self.concat_raw or not self.use_spatial:
            parts.append(raw)
        combined = torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]

        if self.use_lstm:
            seq_out, _ = self.lstm(combined)
            if self.attn is not None:
                seq_out, _ = self.attn(seq_out, seq_out, seq_out)
            pooled = seq_out[:, -1, :] if self.readout == "last" else seq_out.mean(dim=1)
        else:
            pooled = combined[:, -1, :] if self.readout == "last" else combined.mean(dim=1)

        return self.fc(self.bn1(pooled))


class EMAPrototypes:
    def __init__(self, num_classes, embed_dim=64, momentum=0.9, device=DEVICE):
        self.centroids = torch.zeros(num_classes, embed_dim, device=device)
        self.momentum = momentum
        self.initialized = torch.zeros(num_classes, dtype=torch.bool, device=device)

    def update(self, embs, y):
        for lbl in y.unique():
            mean_vec = embs[y == lbl].mean(0).detach()
            if not self.initialized[lbl]:
                self.centroids[lbl] = mean_vec
                self.initialized[lbl] = True
            else:
                self.centroids[lbl] = self.momentum * self.centroids[lbl] + (1 - self.momentum) * mean_vec

    def get(self):
        return self.centroids


def _batch_tensors(Xt, edges, idx, T, D, device=DEVICE):
    cur_b = len(idx)
    bx = Xt[idx].reshape(cur_b * T, D).to(device, non_blocking=True)
    offsets = (torch.arange(cur_b) * T).view(cur_b, 1, 1)
    bedge = (edges[idx] + offsets).permute(1, 0, 2).reshape(2, -1).to(device, non_blocking=True)
    return bx, bedge, cur_b


def train_and_eval_gnn(
    model_fn,
    Xt_tr,
    edges_tr,
    y_tr,
    Xt_all,
    edges_all,
    y_all,
    va_idx,
    te_idx,
    n_classes,
    seq_len=20,
    n_features=35,
    lr=2e-3,
    weight_decay=1e-4,
    batch_size=256,
    max_epochs=60,
    patience=15,
    seed=42,
    use_weighted_sampler=False,
    use_class_weights=True,
    is_proto=False,
):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)

    model = model_fn().to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    if use_class_weights and not is_proto:
        cw = compute_class_weight("balanced", classes=np.unique(y_tr), y=y_tr)
        cw_arr = np.ones(n_classes, dtype=np.float32)
        for c, w in zip(np.unique(y_tr), cw):
            cw_arr[c] = w
        crit = nn.CrossEntropyLoss(weight=torch.tensor(cw_arr, device=DEVICE))
    else:
        crit = nn.CrossEntropyLoss()

    yt_tr = torch.tensor(y_tr, dtype=torch.long, device=DEVICE)
    tr_idx_local = np.arange(len(y_tr))
    if use_weighted_sampler:
        counts = np.bincount(y_tr, minlength=n_classes)
        cw_loc = np.where(counts > 0, 1.0 / counts, 0.0)
        sample_probs = cw_loc[y_tr]
        sample_probs = sample_probs / sample_probs.sum()
    else:
        sample_probs = None

    ema = EMAPrototypes(n_classes, 64, device=DEVICE) if is_proto else None
    best_vf1, best_state, best_ep, stale = -1.0, None, 0, 0
    rng = np.random.default_rng(seed)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_start = time.perf_counter()
    epochs_ran = 0
    for ep in range(1, max_epochs + 1):
        epochs_ran = ep
        model.train()
        if sample_probs is not None:
            perm = rng.choice(tr_idx_local, size=len(tr_idx_local), replace=True, p=sample_probs)
        else:
            perm = rng.permutation(tr_idx_local)

        for start in range(0, len(perm), batch_size):
            idx = perm[start : start + batch_size]
            bx, bedge, cur_b = _batch_tensors(Xt_tr, edges_tr, idx, seq_len, n_features, DEVICE)
            by = yt_tr[idx]
            opt.zero_grad()
            out = model(bx, bedge, cur_b)
            if is_proto:
                ema.update(out, by)
                dists = torch.cdist(out, ema.get())
                loss = F.cross_entropy(-dists, by)
            else:
                loss = crit(out, by)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            if is_proto:
                embs_tr = []
                for start in range(0, len(tr_idx_local), batch_size):
                    idx = tr_idx_local[start : start + batch_size]
                    bx, bedge, cur_b = _batch_tensors(Xt_tr, edges_tr, idx, seq_len, n_features, DEVICE)
                    embs_tr.append(model(bx, bedge, cur_b))
                embs_tr = torch.cat(embs_tr, dim=0)
                protos = torch.zeros(n_classes, embs_tr.size(1), device=DEVICE)
                for c in range(n_classes):
                    mask = yt_tr == c
                    if mask.any():
                        protos[c] = embs_tr[mask].mean(0)
            vp = []
            for start in range(0, len(va_idx), batch_size):
                idx = va_idx[start : start + batch_size]
                bx, bedge, cur_b = _batch_tensors(Xt_all, edges_all, idx, seq_len, n_features, DEVICE)
                out = model(bx, bedge, cur_b)
                if is_proto:
                    vp.append(torch.cdist(out, protos).argmin(dim=1).cpu())
                else:
                    vp.append(out.argmax(dim=1).cpu())
        vp_np = torch.cat(vp).numpy()
        vf1 = f1_score(y_all[va_idx], vp_np, average="macro", zero_division=0, labels=np.arange(n_classes))
        if vf1 > best_vf1:
            best_vf1, best_state, best_ep, stale = vf1, copy.deepcopy(model.state_dict()), ep, 0
        else:
            stale += 1
        if stale >= patience:
            break

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    train_time_s = time.perf_counter() - t_start
    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        if is_proto:
            embs_tr = []
            for start in range(0, len(tr_idx_local), batch_size):
                idx = tr_idx_local[start : start + batch_size]
                bx, bedge, cur_b = _batch_tensors(Xt_tr, edges_tr, idx, seq_len, n_features, DEVICE)
                embs_tr.append(model(bx, bedge, cur_b))
            embs_tr = torch.cat(embs_tr, dim=0)
            protos = torch.zeros(n_classes, embs_tr.size(1), device=DEVICE)
            for c in range(n_classes):
                mask = yt_tr == c
                if mask.any():
                    protos[c] = embs_tr[mask].mean(0)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_inf0 = time.perf_counter()
        tp = []
        for start in range(0, len(te_idx), batch_size):
            idx = te_idx[start : start + batch_size]
            bx, bedge, cur_b = _batch_tensors(Xt_all, edges_all, idx, seq_len, n_features, DEVICE)
            out = model(bx, bedge, cur_b)
            if is_proto:
                tp.append(torch.cdist(out, protos).argmin(dim=1).cpu())
            else:
                tp.append(out.argmax(dim=1).cpu())
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        inf_time_s = time.perf_counter() - t_inf0

    y_pred = torch.cat(tp).numpy()
    y_true = y_all[te_idx]
    metrics = compute_all_metrics(y_true, y_pred, n_classes)
    metrics.update({
        "best_epoch": int(best_ep),
        "epochs_ran": int(epochs_ran),
        "n_params": int(n_params),
        "train_time_s": float(train_time_s),
        "sec_per_epoch": float(train_time_s / max(epochs_ran, 1)),
        "inf_ms_per_window": float(1000.0 * inf_time_s / len(te_idx)),
    })
    return metrics, y_true, y_pred


def compute_all_metrics(y_true, y_pred, n_classes):
    labels = np.arange(n_classes)
    return {
        "acc": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0, labels=labels)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0, labels=labels)),
        "bal_acc": float(balanced_accuracy_score(y_true, y_pred)),
    }


def summarize_seeds(seed_records, n_classes, class_names):
    """Compute mean, std, 95% t-CI across seeds plus best-seed confusion matrix & report."""
    keys = ["acc", "f1_macro", "f1_weighted", "bal_acc"]
    summary = {"n_seeds": len(seed_records), "per_seed": []}
    for rec in seed_records:
        summary["per_seed"].append({k: rec[k] for k in rec if k not in ("y_true", "y_pred")})

    n = len(seed_records)
    t_crit = stats.t.ppf(0.975, df=n - 1) if n > 1 else 0.0
    for k in keys:
        vals = np.array([r[k] for r in seed_records], dtype=float)
        mean = float(vals.mean())
        std_sample = float(vals.std(ddof=1)) if n > 1 else 0.0
        std_pop = float(vals.std(ddof=0))
        ci95 = float(t_crit * std_sample / np.sqrt(n)) if n > 1 else 0.0
        summary[k] = {
            "mean": mean,
            "std_sample": std_sample,
            "std_pop": std_pop,
            "ci95": ci95,
            "values": vals.tolist(),
        }

    for extra in ("n_params", "train_time_s", "sec_per_epoch", "inf_ms_per_window", "best_epoch"):
        if extra in seed_records[0]:
            vals = [r[extra] for r in seed_records]
            summary[extra] = float(np.mean(vals))

    best_rec = max(seed_records, key=lambda r: r["f1_macro"])
    cm = confusion_matrix(best_rec["y_true"], best_rec["y_pred"], labels=np.arange(n_classes))
    rep = classification_report(
        best_rec["y_true"],
        best_rec["y_pred"],
        labels=np.arange(n_classes),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    summary["best_seed_cm"] = cm.tolist()
    summary["best_seed_report"] = rep
    return summary


def paired_tests(vals_a, vals_b):
    """Paired t-test and Wilcoxon signed-rank test (two-sided) across matched seeds."""
    a, b = np.asarray(vals_a, dtype=float), np.asarray(vals_b, dtype=float)
    diff = a - b
    t_stat, t_p = stats.ttest_rel(a, b) if len(a) > 1 and np.std(diff) > 0 else (0.0, 1.0)
    try:
        if np.all(diff == 0):
            w_stat, w_p = 0.0, 1.0
        else:
            w_stat, w_p = stats.wilcoxon(a, b)
    except Exception:
        w_stat, w_p = float("nan"), float("nan")
    return {
        "mean_diff": float(diff.mean()),
        "t_stat": float(t_stat),
        "t_pvalue": float(t_p),
        "wilcoxon_stat": float(w_stat),
        "wilcoxon_pvalue": float(w_p),
    }
