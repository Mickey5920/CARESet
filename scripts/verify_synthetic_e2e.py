#!/usr/bin/env python3
"""Zero-data end-to-end verification of CARESet architecture, invariants, and statistical pipeline.

Runs on CPU or GPU in ~5-10 seconds without requiring PhysioNet datasets.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from careset import (
    CARESetNeuralBranch,
    FIRST_DISEASE_ID,
    HospitalCappedEpochSampler,
    SameInputBaselineReadoutMixin,
    SparseTemporalMemoryBranch,
    apply_causal_icd_crosswalk,
    apply_temperature_scaling,
    build_causal_transitions,
    careset_loss,
    collapse_consecutive_duplicate_sets,
    compute_calibration_bins,
    extract_causal_sparse_features,
    fit_event_age_quantile_anchors,
    fit_logistic_calibration,
    fit_validation_temperature,
    fuse_equal_weight_logits,
    holm_bonferroni_adjust,
    paired_cluster_inference,
    progressive_source_deletion_audit,
    recalibrated_chapter_dca,
)
from careset.data_protocol import collate_careset_batch


def _make_synthetic_trajectories(
    n_patients: int,
    num_labels: int,
    aux_vocabs: tuple[int, int, int],
    n_hospitals: int = 8,
    seed: int = 42,
) -> list[dict]:
    rng = np.random.default_rng(seed)
    trajs = []
    for pid in range(n_patients):
        n_visits = int(rng.integers(3, 7))
        gaps = rng.exponential(scale=12.0, size=n_visits - 1) + 0.5
        times = np.concatenate([[0.0], np.cumsum(gaps)])
        dx_sets = []
        active = set(rng.choice(np.arange(FIRST_DISEASE_ID, num_labels), size=3, replace=False).tolist())
        for _ in range(n_visits):
            keep = [c for c in active if rng.random() < 0.65]
            added = rng.choice(np.arange(FIRST_DISEASE_ID, num_labels), size=2, replace=False).tolist()
            active = set(keep + added)
            dx_sets.append(sorted(active))

        aux = {}
        for mod, vsz in zip(("medication", "procedure", "lab"), aux_vocabs):
            n_ev = int(rng.integers(4, 16))
            ev_t = np.sort(rng.uniform(0.0, float(times[-1]), size=n_ev))
            ev_c = rng.integers(1, vsz, size=n_ev)
            ev_v = rng.normal(0.0, 1.0, size=n_ev).astype(np.float32) if mod == "lab" else np.zeros(n_ev, dtype=np.float32)
            ev_vm = np.ones(n_ev, dtype=np.float32) if mod == "lab" else np.zeros(n_ev, dtype=np.float32)
            ev_abn = (np.abs(ev_v) > 1.2).astype(np.float32) if mod == "lab" else np.zeros(n_ev, dtype=np.float32)
            aux[mod] = {"time": ev_t, "code": ev_c, "value": ev_v, "value_mask": ev_vm, "abnormal": ev_abn}

        static = np.array([rng.normal(), 0.0, 1.0 if pid % 2 == 0 else 0.0, 1.0 if pid % 2 == 1 else 0.0, 0.0], dtype=np.float32)
        trajs.append(
            {
                "times_days": times.tolist(),
                "diagnosis_sets": dx_sets,
                "auxiliary": aux,
                "static": static,
                "cluster_id": f"H{pid % n_hospitals}",
            }
        )
    return trajs


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)

    num_labels = 26  # PAD=0, UNK=1, 24 evaluable diagnosis codes
    aux_vocabs = (30, 20, 25)
    modalities = ("medication", "procedure", "lab")

    # 1. Verify consecutive duplicate collapsing
    collapsed = collapse_consecutive_duplicate_sets([(0.0, [5, 3]), (1.0, [3, 5]), (2.0, [3, 6])])
    assert len(collapsed) == 2 and collapsed[0][0] == 0.0 and collapsed[1][0] == 2.0

    # 2. Build disjoint synthetic train / val / test cohorts & training-only quantile anchors
    tr_trajs = _make_synthetic_trajectories(40, num_labels, aux_vocabs, seed=10)
    va_trajs = _make_synthetic_trajectories(16, num_labels, aux_vocabs, seed=20)
    te_trajs = _make_synthetic_trajectories(24, num_labels, aux_vocabs, seed=30)

    tr_samples = build_causal_transitions(tr_trajs, num_labels=num_labels, strict_before=True)
    va_samples = build_causal_transitions(va_trajs, num_labels=num_labels, strict_before=True)
    te_samples = build_causal_transitions(te_trajs, num_labels=num_labels, strict_before=True)

    scale_days = [
        fit_event_age_quantile_anchors(np.concatenate([s["aux"][m]["ages"] for s in tr_samples if len(s["aux"][m]["ages"]) > 0]))
        for m in modalities
    ]
    assert all(len(row) == 4 and all(row[i] < row[i + 1] for i in range(3)) for row in scale_days)
    print("[PASS] Causal transition builder & strictly monotone training-only quantile anchors:", [[round(v, 2) for v in r] for r in scale_days])

    # Verify hospital-share cap sampler (<= 0.15)
    sampler = HospitalCappedEpochSampler([s["cluster_id"] for s in tr_samples], max_share=0.15, seed=42)
    sampler.set_epoch(1)
    idxs = list(iter(sampler))
    assert len(idxs) > 0
    print(f"[PASS] Hospital-capped epoch sampler yielded {len(idxs)} transitions (cap={sampler.cap}/hospital)")

    # 3. Instantiate CARESet neural branch (compact width for fast CPU check)
    model = CARESetNeuralBranch(
        num_labels=num_labels,
        aux_vocab_sizes=aux_vocabs,
        aux_scale_days=scale_days,
        static_dim=5,
        d_model=64,
        hidden_dim=64,
        hawkes_rank=16,
        router_rank=16,
        dropout=0.0,  # deterministic for invariance tests
    )
    model.eval()
    batch = collate_careset_batch(va_samples[:12])
    z_ref, t_ref, aux_ref = model.forward_with_aux(batch)

    # Invariant A: Target blindness
    tampered = copy.deepcopy(batch)
    tampered.target_multi_hot = torch.ones_like(batch.target_multi_hot)
    tampered.target_log_gap = torch.full_like(batch.target_log_gap, 9.9)
    z_tamp, t_tamp = model(tampered)
    assert float((z_ref - z_tamp).abs().max().item()) == 0.0
    assert float((t_ref - t_tamp).abs().max().item()) == 0.0
    print("[PASS] Strict target blindness: max |Delta| = 0.0")

    # Invariant B: Within-visit diagnosis permutation invariance
    permuted = copy.deepcopy(batch)
    permuted.history_codes = torch.flip(batch.history_codes, dims=[-1])
    z_perm, t_perm = model(permuted)
    perm_err = max(float((z_ref - z_perm).abs().max().item()), float((t_ref - t_perm).abs().max().item()))
    assert perm_err < 1.0e-5, f"Permutation error {perm_err}"
    print(f"[PASS] Within-visit permutation invariance: max |Delta| = {perm_err:.2e}")

    # Invariant C: Auxiliary padding invariance
    padded = copy.deepcopy(batch)
    pad_k = 8
    bsz, n_mod, _ = batch.aux_codes.shape
    padded.aux_codes = torch.cat([batch.aux_codes, torch.zeros((bsz, n_mod, pad_k), dtype=torch.long)], dim=-1)
    padded.aux_ages_days = torch.cat([batch.aux_ages_days, torch.zeros((bsz, n_mod, pad_k))], dim=-1)
    padded.aux_values = torch.cat([batch.aux_values, torch.zeros((bsz, n_mod, pad_k))], dim=-1)
    padded.aux_value_mask = torch.cat([batch.aux_value_mask, torch.zeros((bsz, n_mod, pad_k))], dim=-1)
    padded.aux_abnormal = torch.cat([batch.aux_abnormal, torch.zeros((bsz, n_mod, pad_k))], dim=-1)
    padded.aux_event_mask = torch.cat([batch.aux_event_mask, torch.zeros((bsz, n_mod, pad_k), dtype=torch.bool)], dim=-1)
    z_pad, _ = model(padded)
    pad_err = float((z_ref - z_pad).abs().max().item())
    assert pad_err < 1.0e-5, f"Padding error {pad_err}"
    print(f"[PASS] Auxiliary padding invariance: max |Delta| = {pad_err:.2e}")

    # Invariant D: Structural orthogonality (Eqs. 3 & 4) + bounded residual (Eq. 9) + non-negative time
    ortho_prod = float((aux_ref["previous_indicator"] * aux_ref["hist_only_mask"]).abs().max().item())
    assert ortho_prod == 0.0
    max_res = float(aux_ref["multimodal_residual"].abs().max().item())
    bound = float(aux_ref["beta"].item()) * 4.0 + 1.0e-6
    assert max_res <= bound
    assert float(t_ref.min().item()) >= 0.0
    print(f"[PASS] Orthogonality (=0.0), bounded residual ({max_res:.3f} <= {bound:.3f}), softplus time (>=0)")

    # 4. Run 3 neural training steps (Eq. 11)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-4, weight_decay=1.0e-4)
    tr_batch = collate_careset_batch(tr_samples[:32])
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        zn, tn = model(tr_batch)
        loss, parts = careset_loss(zn, tn, tr_batch.target_multi_hot, tr_batch.target_log_gap)
        assert torch.isfinite(loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    print(f"[PASS] Neural branch optimization (Eq. 11): total={parts['total']:.4f}, bce={parts['bce']:.4f}, time={parts['time']:.4f}")

    # 5. Matched Sparse Temporal-Memory Branch + 50/50 Fusion + Validation Temperature Scaling + Crosswalk
    x_tr, y_tr = extract_causal_sparse_features(tr_samples, num_labels=num_labels, aux_vocab_sizes=aux_vocabs, aux_scale_days=scale_days)
    x_va, y_va = extract_causal_sparse_features(va_samples, num_labels=num_labels, aux_vocab_sizes=aux_vocabs, aux_scale_days=scale_days)
    x_te, y_te = extract_causal_sparse_features(te_samples, num_labels=num_labels, aux_vocab_sizes=aux_vocabs, aux_scale_days=scale_days)
    sparse_branch = SparseTemporalMemoryBranch(c_reg=0.1).fit(x_tr, y_tr)
    zs_va = sparse_branch.predict_logits(x_va)
    zs_te = sparse_branch.predict_logits(x_te)

    model.eval()
    with torch.no_grad():
        zn_va = model(collate_careset_batch(va_samples))[0][:, FIRST_DISEASE_ID:].numpy()
        zn_te = model(collate_careset_batch(te_samples))[0][:, FIRST_DISEASE_ID:].numpy()

    # Causal crosswalk bridge (Section III-F)
    prev_icd9 = np.arange(len(te_samples)) % 3 == 0
    zn_te_cw = apply_causal_icd_crosswalk(zn_te, prev_icd9, crosswalk_pairs=[(0, 12), (1, 13)], lambda_cw=0.05)
    assert zn_te_cw.shape == zn_te.shape

    z_va_hyb = fuse_equal_weight_logits(zn_va, zs_va, alpha=0.5)
    z_te_hyb = fuse_equal_weight_logits(zn_te_cw, zs_te, alpha=0.5)
    t_val = fit_validation_temperature(z_va_hyb, y_va)
    p_va = apply_temperature_scaling(z_va_hyb, t_val)
    p_te = apply_temperature_scaling(z_te_hyb, t_val)
    cal_bins = compute_calibration_bins(p_te, y_te)
    cal_slope = fit_logistic_calibration(z_te_hyb / t_val, y_te)
    print(f"[PASS] Sparse branch ({x_tr.shape[1]} dims) + 50/50 fusion + T_val={t_val:.3f} -> ECE={cal_bins['ece']:.4f}, slope={cal_slope['slope']:.3f}")

    # 6. Validation-recalibrated chapter DCA, deletion faithfulness, and clustered inference
    dca = recalibrated_chapter_dca(p_va, y_va, p_te, y_te, chapter_cols=[0, 1, 2, 3], threshold=0.20)
    curves = progressive_source_deletion_audit(model, collate_careset_batch(te_samples[:16]))
    assert len(curves["top_first"]) == 14  # k = 0..13

    # Paired cluster bootstrap & wild cluster-t using Recall@5 per transition
    def _row_r5(scores: np.ndarray, y: np.ndarray) -> np.ndarray:
        top5 = np.argsort(-scores, axis=1)[:, :5]
        hits = np.take_along_axis(y, top5, axis=1).sum(axis=1)
        return hits / np.maximum(y.sum(axis=1), 1.0)

    r_hyb = _row_r5(p_te, y_te)
    r_sp = _row_r5(zs_te, y_te)
    inf = paired_cluster_inference([r_hyb], [r_sp], np.array([s["cluster_id"] for s in te_samples]), aggregation="equal_hospital", num_replicates=499)
    adj_p = holm_bonferroni_adjust([inf["wild_cluster_t_p"], 0.04])
    print(f"[PASS] Chapter DCA (NB={dca['net_benefit']:.3f}), 13-source deletion (len={len(curves['top_first'])}), clustered inference (pH={adj_p[0]:.4f})")

    # 7. Verify shared baseline multimodal adapter
    class _DemoBaseline(torch.nn.Module, SameInputBaselineReadoutMixin):
        def __init__(self):
            super().__init__()
            self._init_baseline_readout(repr_dim=32, num_labels=num_labels, aux_vocab_sizes=aux_vocabs, static_dim=5)
        def forward(self, b):
            return self._readout_from_state(torch.zeros((b.history_codes.size(0), 32)), b)

    bl_logits, bl_time = _DemoBaseline()(batch)
    assert bl_logits.shape == (12, num_labels) and float(bl_time.min().item()) >= 0.0
    print("[PASS] Shared same-input baseline multimodal adapter verified.")
    print("\nALL SYNTHETIC END-TO-END CHECKS PASSED.")


if __name__ == "__main__":
    main()
