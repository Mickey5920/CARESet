"""Sparse Temporal-Memory Branch, Equal-Weight Fusion, Temperature Scaling, and Causal Crosswalk.

Implements Section III-E and III-F (Eq. 10, validation scalar temperature scaling,
and the zero-retraining causal ICD-9 to ICD-10 crosswalk bridge).
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression

from .data_protocol import FIRST_DISEASE_ID


def extract_causal_sparse_features(
    samples: Sequence[Mapping[str, Any]],
    *,
    num_labels: int,
    aux_vocab_sizes: Sequence[int],
    aux_scale_days: Sequence[Sequence[float]],
    modalities: Sequence[str] = ("medication", "procedure", "lab"),
    max_aux_events: int = 256,
) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Build matched causal sparse feature matrix X [N, D_sp] and binary target matrix Y [N, V_eval].

    Feature blocks (Section III-E):
      1. Latest-visit diagnosis indicators (V_eval)
      2. log(1 + count) decayed diagnosis counts at {7, 30, 365} days (3 * V_eval)
      3. Per modality: short-scale (a_{m,1}, 15th pct) & long-scale (a_{m,4}, 90th pct)
         decayed auxiliary code counts + 6 dense quality summaries
      4. Static covariates + log(1 + T) + latest log inter-visit gap
    """
    n = len(samples)
    v_eval = num_labels - FIRST_DISEASE_ID
    k_dx = samples[0]["decayed_dx_counts"].shape[0]
    static_dim = samples[0]["static"].shape[0]
    cov_denom = max(math.log1p(float(max_aux_events)), 1.0)

    col = 0
    off_prev = col
    col += v_eval
    off_dx = []
    for _ in range(k_dx):
        off_dx.append(col)
        col += v_eval
    off_short, off_long, off_sum = [], [], []
    for v_sz in aux_vocab_sizes:
        off_short.append(col)
        col += int(v_sz)
        off_long.append(col)
        col += int(v_sz)
        off_sum.append(col)
        col += 6
    off_static = col
    total_dim = col + static_dim + 2

    rows_i: list[int] = []
    cols_i: list[int] = []
    vals_f: list[float] = []
    y_mat = np.zeros((n, v_eval), dtype=np.uint8)

    for r, s in enumerate(samples):
        y_mat[r] = (s["target"][FIRST_DISEASE_ID:] > 0.5).astype(np.uint8)

        # 1. Latest-visit indicators
        prev = s["previous_indicator"][FIRST_DISEASE_ID:]
        for j in np.flatnonzero(prev > 0.5):
            rows_i.append(r)
            cols_i.append(off_prev + int(j))
            vals_f.append(1.0)

        # 2. Multiscale decayed diagnosis counts
        dec_dx = s["decayed_dx_counts"][:, FIRST_DISEASE_ID:]
        for k_i in range(k_dx):
            nz = np.flatnonzero(dec_dx[k_i] > 0.0)
            base = off_dx[k_i]
            for j in nz:
                rows_i.append(r)
                cols_i.append(base + int(j))
                vals_f.append(math.log1p(float(dec_dx[k_i, j])))

        # 3. Auxiliary short (a_{m,1}) and long (a_{m,4}) decayed counts + 6 quality summaries
        for m_i, mod in enumerate(modalities):
            sl = s["aux"][mod]
            cnt = len(sl["code"])
            if cnt == 0:
                continue
            ages = np.maximum(sl["ages"].astype(np.float64), 0.0)
            s_short = max(float(aux_scale_days[m_i][0]), 1.0e-6)
            s_long = max(float(aux_scale_days[m_i][-1]), 1.0e-6)
            w_s = np.exp(-ages / s_short)
            w_l = np.exp(-ages / s_long)
            short_acc: dict[int, float] = {}
            long_acc: dict[int, float] = {}
            v_sz = int(aux_vocab_sizes[m_i])
            for e_i in range(cnt):
                cid = int(sl["code"][e_i])
                if 0 < cid < v_sz:
                    short_acc[cid] = short_acc.get(cid, 0.0) + float(w_s[e_i])
                    long_acc[cid] = long_acc.get(cid, 0.0) + float(w_l[e_i])
            for cid, wv in short_acc.items():
                rows_i.append(r)
                cols_i.append(off_short[m_i] + cid)
                vals_f.append(math.log1p(wv))
            for cid, wv in long_acc.items():
                rows_i.append(r)
                cols_i.append(off_long[m_i] + cid)
                vals_f.append(math.log1p(wv))

            vm = sl["value_mask"] > 0.5
            obs_frac = float(np.mean(vm))
            mean_val = float(np.clip(np.mean(sl["value"][vm]), -5.0, 5.0)) if np.any(vm) else 0.0
            abn_frac = float(np.mean(sl["abnormal"] > 0.5))
            recency = float(math.exp(-float(np.min(ages)) / s_short))
            cov = float(math.log1p(float(cnt)) / cov_denom)
            for f_i, f_val in enumerate((1.0, cov, recency, obs_frac, mean_val, abn_frac)):
                if f_val != 0.0 and math.isfinite(f_val):
                    rows_i.append(r)
                    cols_i.append(off_sum[m_i] + f_i)
                    vals_f.append(f_val)

        # 4. Static covariates + log(1 + T) + latest log-gap
        for s_i, sv in enumerate(s["static"]):
            fv = float(sv)
            if fv != 0.0 and math.isfinite(fv):
                rows_i.append(r)
                cols_i.append(off_static + s_i)
                vals_f.append(fv)
        rows_i.append(r)
        cols_i.append(off_static + static_dim)
        vals_f.append(math.log1p(float(len(s["hist_sets"]))))
        last_gap = float(s["hist_gaps_log"][-1]) if s["hist_gaps_log"] else 0.0
        if last_gap != 0.0:
            rows_i.append(r)
            cols_i.append(off_static + static_dim + 1)
            vals_f.append(last_gap)

    x_mat = sparse.csr_matrix(
        (np.asarray(vals_f, dtype=np.float32), (np.asarray(rows_i, dtype=np.int32), np.asarray(cols_i, dtype=np.int32))),
        shape=(n, total_dim),
        dtype=np.float32,
    )
    return x_mat, y_mat


class SparseTemporalMemoryBranch:
    """Independent One-vs-Rest L2-regularized logistic memory branch (C = 0.1)."""

    def __init__(self, c_reg: float = 0.1, max_iter: int = 300) -> None:
        self.c_reg = float(c_reg)
        self.max_iter = int(max_iter)
        self.models_: list[LogisticRegression | float] = []

    def fit(self, x_train: sparse.csr_matrix, y_train: np.ndarray, sample_weight: np.ndarray | None = None) -> "SparseTemporalMemoryBranch":
        self.models_ = []
        n_codes = y_train.shape[1]
        for j in range(n_codes):
            yj = y_train[:, j]
            n_pos = int(yj.sum())
            if n_pos == 0:
                self.models_.append(-10.0)
            elif n_pos == yj.size:
                self.models_.append(10.0)
            else:
                clf = LogisticRegression(C=self.c_reg, solver="lbfgs", max_iter=self.max_iter)
                clf.fit(x_train, yj, sample_weight=sample_weight)
                self.models_.append(clf)
        return self

    def predict_logits(self, x_mat: sparse.csr_matrix) -> np.ndarray:
        n = x_mat.shape[0]
        v_eval = len(self.models_)
        out = np.empty((n, v_eval), dtype=np.float32)
        for j, m in enumerate(self.models_):
            if isinstance(m, float):
                out[:, j] = m
            else:
                out[:, j] = m.decision_function(x_mat).astype(np.float32)
        return out


def fuse_equal_weight_logits(z_neural_eval: np.ndarray, z_sparse_eval: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Parameter-free equal-weight logit fusion (Eq. 10; fixed alpha = 0.5)."""
    return (float(alpha) * np.asarray(z_neural_eval, dtype=np.float32) + (1.0 - float(alpha)) * np.asarray(z_sparse_eval, dtype=np.float32))


def _panel_bce(logits: np.ndarray, targets: np.ndarray, temp: float) -> float:
    s = np.asarray(logits, dtype=np.float64) / float(temp)
    loss = np.maximum(s, 0.0) - s * np.asarray(targets, dtype=np.float64) + np.log1p(np.exp(-np.abs(s)))
    return float(np.mean(loss))


def fit_validation_temperature(
    val_logits: np.ndarray,
    val_targets: np.ndarray,
    *,
    min_temp: float = 0.05,
    max_temp: float = 10.0,
    max_iter: int = 40,
) -> float:
    """Fit a single positive scalar temperature T_val on validation panel cells via golden-section search."""
    lo, hi = math.log(min_temp), math.log(max_temp)
    grid = np.linspace(lo, hi, 25)
    vals = [_panel_bce(val_logits, val_targets, math.exp(float(g))) for g in grid]
    bi = int(np.argmin(vals))
    a, b = float(grid[max(bi - 1, 0)]), float(grid[min(bi + 1, len(grid) - 1)])
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    c, d = b - phi * (b - a), a + phi * (b - a)
    fc, fd = _panel_bce(val_logits, val_targets, math.exp(c)), _panel_bce(val_logits, val_targets, math.exp(d))
    for _ in range(max_iter):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = _panel_bce(val_logits, val_targets, math.exp(c))
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = _panel_bce(val_logits, val_targets, math.exp(d))
        if abs(b - a) < 1.0e-6:
            break
    return float(math.exp(0.5 * (a + b)))


def apply_temperature_scaling(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Apply validation-fitted scalar temperature T_val -> calibrated probabilities sigma(z / T_val)."""
    scaled = np.clip(np.asarray(logits, dtype=np.float64) / float(temperature), -30.0, 30.0)
    return (1.0 / (1.0 + np.exp(-scaled))).astype(np.float32)


def apply_causal_icd_crosswalk(
    z_neural_eval: np.ndarray,
    prev_has_icd9_mask: np.ndarray,
    crosswalk_pairs: Sequence[tuple[int, int]],
    lambda_cw: float = 0.05,
) -> np.ndarray:
    """Zero-retraining causal ICD-9 to ICD-10 logit smoothing bridge (Section III-F).

    Triggered solely when S_T contains ICD-9 codes: transfers positive above-median neural
    ICD-9 logits max-aggregated onto mapped ICD-10 destination targets with scalar weight lambda_cw.
    """
    out = np.asarray(z_neural_eval, dtype=np.float32).copy()
    mask = np.asarray(prev_has_icd9_mask, dtype=bool)
    if lambda_cw <= 0.0 or not crosswalk_pairs or not np.any(mask):
        return out
    src_idx = np.asarray([p[0] for p in crosswalk_pairs], dtype=np.int64)
    dst_idx = np.asarray([p[1] for p in crosswalk_pairs], dtype=np.int64)
    sub = out[mask]
    row_med = np.median(sub, axis=1, keepdims=True)
    pos_ev = np.maximum(sub[:, src_idx] - row_med, 0.0)
    delta = np.zeros_like(sub)
    for k in range(src_idx.size):
        d = int(dst_idx[k])
        delta[:, d] = np.maximum(delta[:, d], pos_ev[:, k])
    out[mask] = sub + np.float32(lambda_cw) * delta
    return out
