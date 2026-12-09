"""Calibration, Clustered Statistical Inference, Chapter DCA, and Router Faithfulness Audits.

Implements Section IV-A3, IV-F, and IV-G:
  - Exact all-cell 10-bin ECE and logistic calibration slope/intercept
  - Paired cluster bootstrap 95% CIs and null-imposed Rademacher wild cluster-t p-values
  - Step-down Holm-Bonferroni multiple-testing adjustment
  - Validation-recalibrated Noisy-OR chapter binary Decision Curve Analysis (DCA)
  - Progressive 13-source deletion faithfulness audit (top-first vs. random vs. bottom-first)
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from scipy.optimize import minimize

try:
    import torch
except Exception:  # pragma: no cover - allows non-PyTorch calibration/DCA/cluster usage
    torch = None  # type: ignore[assignment]

from .data_protocol import CARESetBatch, FIRST_DISEASE_ID


def compute_calibration_bins(probs: np.ndarray, targets: np.ndarray, num_bins: int = 10) -> dict[str, float]:
    """Exact all-cell equal-width Expected Calibration Error (ECE) and Brier score."""
    p = np.clip(np.asarray(probs, dtype=np.float64).reshape(-1), 0.0, 1.0)
    y = np.asarray(targets, dtype=np.float64).reshape(-1)
    edges = np.linspace(0.0, 1.0, int(num_bins) + 1)
    bins = np.clip(np.digitize(p, edges[1:-1], right=False), 0, int(num_bins) - 1)
    ece = 0.0
    total = float(p.size)
    for b in range(int(num_bins)):
        m = bins == b
        cnt = int(m.sum())
        if cnt > 0:
            ece += (cnt / total) * abs(float(p[m].mean()) - float(y[m].mean()))
    return {"ece": float(ece), "brier": float(np.mean((p - y) ** 2))}


def fit_logistic_calibration(logits: np.ndarray, targets: np.ndarray) -> dict[str, float]:
    """Fit logistic calibration intercept and slope: logit(P(Y=1)) = intercept + slope * z."""
    z = np.clip(np.asarray(logits, dtype=np.float64).reshape(-1), -25.0, 25.0)
    y = np.asarray(targets, dtype=np.float64).reshape(-1)

    def obj_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        a, b = float(params[0]), float(params[1])
        u = np.clip(a + b * z, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-u))
        nll = float(np.mean(np.maximum(u, 0.0) - u * y + np.log1p(np.exp(-np.abs(u)))))
        diff = p - y
        grad = np.array([float(np.mean(diff)), float(np.mean(diff * z))], dtype=np.float64)
        return nll, grad

    res = minimize(obj_grad, np.array([0.0, 1.0]), jac=True, method="BFGS")
    return {"intercept": float(res.x[0]), "slope": float(res.x[1])}


def holm_bonferroni_adjust(p_values: Sequence[float]) -> list[float]:
    """Step-down Holm-Bonferroni adjusted p-values in original contrast order."""
    m = len(p_values)
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda kv: kv[1])
    adj = [1.0] * m
    running = 0.0
    for rank, (orig_idx, pv) in enumerate(indexed):
        running = max(running, min(1.0, pv * float(m - rank)))
        adj[orig_idx] = running
    return adj


def paired_cluster_inference(
    model_a_seeds: Sequence[np.ndarray],
    model_b_seeds: Sequence[np.ndarray],
    cluster_ids: np.ndarray,
    *,
    aggregation: str = "transition_weighted",
    num_replicates: int = 9999,
    seed: int = 2027,
) -> dict[str, Any]:
    """Paired cluster bootstrap 95% CI and Rademacher wild cluster-t two-sided p-value.

    Averages paired per-transition differences across seeds prior to cluster resampling.
    Supports ``transition_weighted`` (MIMIC-IV patient clusters) and ``equal_hospital`` (eICU-CRD).
    """
    diffs = np.mean([np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64) for a, b in zip(model_a_seeds, model_b_seeds)], axis=0)
    _, c_idx = np.unique(np.asarray(cluster_ids), return_inverse=True)
    G = int(c_idx.max()) + 1
    c_sums = np.bincount(c_idx, weights=diffs, minlength=G)
    c_cnts = np.bincount(c_idx, minlength=G).astype(np.float64)

    if aggregation == "equal_hospital":
        c_means = c_sums / np.maximum(c_cnts, 1.0)
        theta_obs = float(np.mean(c_means))
        c_scores = c_means - theta_obs
    else:
        tot_n = float(c_cnts.sum())
        theta_obs = float(c_sums.sum() / tot_n)
        c_scores = (c_sums - theta_obs * c_cnts) / (tot_n / float(G))

    rng = np.random.default_rng(seed)
    # Cluster bootstrap 95% CI
    draw_idx = rng.integers(0, G, size=(num_replicates, G))
    if aggregation == "equal_hospital":
        boot_vals = np.mean(c_means[draw_idx], axis=1)
    else:
        boot_vals = c_sums[draw_idx].sum(axis=1) / np.maximum(c_cnts[draw_idx].sum(axis=1), 1.0)
    ci_lo, ci_hi = [float(x) for x in np.quantile(boot_vals, [0.025, 0.975])]

    # Null-imposed Rademacher wild cluster-t p-value (CR1 small-sample correction)
    se_obs = math.sqrt((G / max(G - 1, 1)) * float(np.sum(c_scores**2)) / (G**2))
    t_obs = abs(theta_obs / max(se_obs, 1.0e-12))
    rademacher = rng.choice([-1.0, 1.0], size=(num_replicates, G))
    w_scores = rademacher * c_scores[None, :]
    w_mean = np.mean(w_scores, axis=1)
    w_centered = w_scores - w_mean[:, None]
    w_se = np.sqrt((G / max(G - 1, 1)) * np.sum(w_centered**2, axis=1) / (G**2))
    t_wild = np.abs(w_mean / np.maximum(w_se, 1.0e-12))
    p_val = float((1 + int(np.sum(t_wild >= t_obs))) / (num_replicates + 1))

    return {
        "delta_mean": theta_obs,
        "ci95": [ci_lo, ci_hi],
        "wild_cluster_t_p": p_val,
        "num_clusters": G,
    }


def recalibrated_chapter_dca(
    val_probs: np.ndarray,
    val_targets: np.ndarray,
    test_probs: np.ndarray,
    test_targets: np.ndarray,
    chapter_cols: Sequence[int],
    threshold: float = 0.20,
) -> dict[str, float]:
    """Validation-recalibrated Noisy-OR chapter DCA at threshold p_t (Section IV-F, Fig. 6b)."""
    cols = np.asarray(chapter_cols, dtype=np.int64)
    p_val_raw = np.clip(1.0 - np.prod(1.0 - np.clip(val_probs[:, cols], 0.0, 1.0 - 1.0e-6), axis=1), 1.0e-6, 1.0 - 1.0e-6)
    p_tst_raw = np.clip(1.0 - np.prod(1.0 - np.clip(test_probs[:, cols], 0.0, 1.0 - 1.0e-6), axis=1), 1.0e-6, 1.0 - 1.0e-6)
    y_val_ch = (val_targets[:, cols].sum(axis=1) > 0).astype(np.float64)
    y_tst_ch = (test_targets[:, cols].sum(axis=1) > 0).astype(np.float64)

    z_val = np.log(p_val_raw / (1.0 - p_val_raw))
    z_tst = np.log(p_tst_raw / (1.0 - p_tst_raw))
    cal = fit_logistic_calibration(z_val, y_val_ch)
    z_cal = np.clip(cal["intercept"] + cal["slope"] * z_tst, -25.0, 25.0)
    p_cal = 1.0 / (1.0 + np.exp(-z_cal))

    pred_pos = p_cal >= float(threshold)
    n = float(y_tst_ch.size)
    tp = float(np.sum(pred_pos & (y_tst_ch > 0.5)))
    fp = float(np.sum(pred_pos & (y_tst_ch <= 0.5)))
    odds = float(threshold) / (1.0 - float(threshold))
    nb = (tp / n) - (fp / n) * odds
    prev = float(np.mean(y_tst_ch))
    treat_all = prev - (1.0 - prev) * odds
    return {"net_benefit": float(nb), "treat_all": float(treat_all), "prevalence": prev}


def progressive_source_deletion_audit(
    model: Any,
    batch: CARESetBatch,
    seed: int = 42,
) -> dict[str, list[float]]:
    """Progressive 13-source deletion faithfulness audit (Section IV-G, Fig. 7a-b).

    Compares positive routed residual collapse when masking sources from highest to lowest
    learned candidate router weight (top_first) vs. random vs. bottom_first.
    """
    if torch is None:
        raise RuntimeError("PyTorch is required for progressive_source_deletion_audit")
    model.eval()
    with torch.no_grad():
        _, _, base_aux = model.forward_with_aux(batch)
        weights = base_aux["candidate_router_weights"]  # [B, V, S]
        num_src = weights.size(-1)
        pos_mask = batch.target_multi_hot.clone()
        pos_mask[:, :FIRST_DISEASE_ID] = 0.0
        pos_denom = pos_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        src_imp = (weights * pos_mask.unsqueeze(-1)).sum(dim=1) / pos_denom  # [B, S]

        bsz = src_imp.size(0)
        top_order = torch.argsort(src_imp, dim=-1, descending=True)
        bot_order = torch.argsort(src_imp, dim=-1, descending=False)
        gen = torch.Generator(device=src_imp.device).manual_seed(seed)
        rand_order = torch.argsort(torch.rand((bsz, num_src), generator=gen, device=src_imp.device), dim=-1)

        curves: dict[str, list[float]] = {}
        for name, order in (("top_first", top_order), ("random", rand_order), ("bottom_first", bot_order)):
            vals = []
            for k in range(num_src + 1):
                keep = torch.ones((bsz, num_src), dtype=torch.bool, device=src_imp.device)
                if k > 0:
                    keep.scatter_(1, order[:, :k], False)
                _, _, aux_k = model.forward_with_aux(batch, force_source_mask=keep)
                res = aux_k["multimodal_residual"]
                pos_res = (res.clamp_min(0.0) * pos_mask).sum() / pos_mask.sum().clamp_min(1.0)
                vals.append(float(pos_res.item()))
            curves[name] = vals
    return curves
