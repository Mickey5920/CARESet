"""Causal Data Protocol, Event-Age Quantile Anchors, and Hospital-Capped Sampler.

Implements Section III-A and IV-A1:
  - Exact-minute eICU grouping (strict t_e < t_T) and discharge-to-discharge MIMIC-IV (t_e <= t_T)
  - Consecutive identical diagnosis-set collapsing (keeping first occurrence)
  - Training-only event-age quantile anchor fitting at {0.15, 0.40, 0.70, 0.90} with 1.05x floor
  - Optional index discharge diagnosis withholding (Fig. 4c stress test)
  - Per-epoch hospital share capping (<= 0.15 on eICU-CRD)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

try:
    import torch
    from torch.utils.data import Sampler
except Exception:  # pragma: no cover - allows non-PyTorch sparse/eval usage
    torch = None  # type: ignore[assignment]
    Sampler = object  # type: ignore[assignment,misc]

PAD_ID = 0
UNK_ID = 1
FIRST_DISEASE_ID = 2

DEFAULT_QUANTILE_LEVELS = (0.15, 0.40, 0.70, 0.90)
DEFAULT_HAWKES_SCALES_DAYS = (7.0, 30.0, 365.0)


@dataclass
class CARESetBatch:
    """Strictly causal mini-batch consumed identically by CARESet and all baselines."""

    history_codes: torch.Tensor         # [B, L, S_max] int64
    history_gaps_log: torch.Tensor      # [B, L] float32
    history_mask: torch.Tensor          # [B, L] bool
    history_lengths: torch.Tensor       # [B] int64
    previous_indicator: torch.Tensor    # [B, V] float32 (1 for j in S_T, 0 elsewhere)
    decayed_dx_counts: torch.Tensor     # [B, K_dx, V] float32 (Eq. 2 raw decayed counts)
    aux_codes: torch.Tensor             # [B, M, E] int64
    aux_ages_days: torch.Tensor         # [B, M, E] float32
    aux_values: torch.Tensor            # [B, M, E] float32
    aux_value_mask: torch.Tensor        # [B, M, E] float32
    aux_abnormal: torch.Tensor          # [B, M, E] float32
    aux_event_mask: torch.Tensor        # [B, M, E] bool
    static_features: torch.Tensor       # [B, D_stat] float32
    target_multi_hot: torch.Tensor      # [B, V] float32 (never read by forward!)
    target_log_gap: torch.Tensor        # [B] float32 (never read by forward!)


def collapse_consecutive_duplicate_sets(
    visits: Sequence[tuple[float, Sequence[int]]],
) -> list[tuple[float, list[int]]]:
    """Collapse consecutive encounters with identical diagnosis sets, keeping the first."""
    out: list[tuple[float, list[int]]] = []
    prev_set: tuple[int, ...] | None = None
    for t_day, codes in sorted(visits, key=lambda x: float(x[0])):
        uniq = tuple(sorted(set(int(c) for c in codes)))
        if not uniq:
            continue
        if prev_set is not None and uniq == prev_set:
            continue
        out.append((float(t_day), list(uniq)))
        prev_set = uniq
    return out


def fit_event_age_quantile_anchors(
    ages_days: Sequence[float] | np.ndarray,
    *,
    quantiles: Sequence[float] = DEFAULT_QUANTILE_LEVELS,
    min_monotone_ratio: float = 1.05,
    positive_floor: float = 1.0 / 24.0,
) -> list[float]:
    """Fit frozen per-modality temporal anchors strictly on training-set event ages (Section III-D)."""
    arr = np.asarray(ages_days, dtype=np.float64)
    finite = arr[np.isfinite(arr) & (arr >= 0.0)]
    if finite.size == 0:
        anchors = np.array([0.25, 1.0, 7.0, 30.0], dtype=np.float64)[: len(quantiles)]
    else:
        anchors = np.quantile(np.maximum(finite, positive_floor), list(quantiles)).astype(np.float64)
    for idx in range(1, len(anchors)):
        anchors[idx] = max(anchors[idx], anchors[idx - 1] * float(min_monotone_ratio))
    return [float(x) for x in anchors]


def build_causal_transitions(
    trajectories: Sequence[Mapping[str, Any]],
    *,
    num_labels: int,
    modalities: Sequence[str] = ("medication", "procedure", "lab"),
    hawkes_scales_days: Sequence[float] = DEFAULT_HAWKES_SCALES_DAYS,
    max_history_len: int = 64,
    max_aux_events: int = 256,
    strict_before: bool = False,
    withhold_index_dx: bool = False,
) -> list[dict[str, Any]]:
    """Convert raw patient trajectories into strictly causal conditional next-encounter samples.

    Each trajectory must contain:
      - ``times_days``: non-decreasing encounter timestamps (days)
      - ``diagnosis_sets``: list of evaluable code IDs (>= FIRST_DISEASE_ID) per encounter
      - ``auxiliary``: mapping modality -> dict(time, code, value, value_mask, abnormal)
      - ``static``: length-5 static covariate vector
      - ``cluster_id``: hospital_id (eICU-CRD) or patient_id (MIMIC-IV)
    """
    samples: list[dict[str, Any]] = []
    for traj in trajectories:
        times = [float(t) for t in traj["times_days"]]
        dx_sets = [list(s) for s in traj["diagnosis_sets"]]
        if len(times) < 2:
            continue  # Terminal stays/admissions without a subsequent qualifying encounter excluded
        aux_map = traj.get("auxiliary", {})
        static_vec = np.asarray(traj["static"], dtype=np.float32)

        for t_idx in range(1, len(times)):
            start = max(0, t_idx - int(max_history_len))
            cutoff = times[t_idx - 1]
            hist_end = (t_idx - 1) if withhold_index_dx else t_idx
            hist_sets = dx_sets[start:hist_end]
            hist_times = times[start:hist_end]

            # Build visit-level gaps within retained history
            hist_gaps = []
            for k in range(len(hist_times)):
                g = 0.0 if k == 0 else max(hist_times[k] - hist_times[k - 1], 0.0)
                hist_gaps.append(math.log1p(g))

            # Latest-visit indicator (empty when index discharge diagnoses are withheld)
            prev_ind = np.zeros(num_labels, dtype=np.float32)
            if not withhold_index_dx:
                for c in dx_sets[t_idx - 1]:
                    if FIRST_DISEASE_ID <= int(c) < num_labels:
                        prev_ind[int(c)] = 1.0

            # Raw multiscale decayed diagnosis counts (Eq. 2)
            dec_dx = np.zeros((len(hawkes_scales_days), num_labels), dtype=np.float32)
            for h_t, h_s in zip(hist_times, hist_sets):
                lag = max(cutoff - h_t, 0.0)
                for k_i, sc in enumerate(hawkes_scales_days):
                    w = math.exp(-lag / float(sc))
                    for c in h_s:
                        if FIRST_DISEASE_ID <= int(c) < num_labels:
                            dec_dx[k_i, int(c)] += w

            # Causal auxiliary window per modality
            aux_slices: dict[str, dict[str, np.ndarray]] = {}
            for mod in modalities:
                payload = aux_map.get(mod)
                if not payload or len(payload["time"]) == 0:
                    aux_slices[mod] = {
                        "ages": np.zeros(0, dtype=np.float32),
                        "code": np.zeros(0, dtype=np.int64),
                        "value": np.zeros(0, dtype=np.float32),
                        "value_mask": np.zeros(0, dtype=np.float32),
                        "abnormal": np.zeros(0, dtype=np.float32),
                    }
                    continue
                e_t = np.asarray(payload["time"], dtype=np.float64)
                if strict_before:
                    end = int(np.searchsorted(e_t, cutoff - 1.0e-9, side="left"))
                else:
                    end = int(np.searchsorted(e_t, cutoff + 1.0e-9, side="right"))
                st = max(0, end - int(max_aux_events))
                ages = np.maximum(cutoff - e_t[st:end], 0.0).astype(np.float32)
                aux_slices[mod] = {
                    "ages": ages,
                    "code": np.asarray(payload["code"], dtype=np.int64)[st:end],
                    "value": np.asarray(payload["value"], dtype=np.float32)[st:end],
                    "value_mask": np.asarray(payload["value_mask"], dtype=np.float32)[st:end],
                    "abnormal": np.asarray(payload["abnormal"], dtype=np.float32)[st:end],
                }

            tgt = np.zeros(num_labels, dtype=np.float32)
            for c in dx_sets[t_idx]:
                if FIRST_DISEASE_ID <= int(c) < num_labels:
                    tgt[int(c)] = 1.0
            gap_days = max(times[t_idx] - cutoff, 0.0)

            samples.append(
                {
                    "hist_sets": hist_sets,
                    "hist_gaps_log": hist_gaps,
                    "previous_indicator": prev_ind,
                    "decayed_dx_counts": dec_dx,
                    "aux": aux_slices,
                    "static": static_vec,
                    "target": tgt,
                    "target_log_gap": math.log1p(gap_days),
                    "cluster_id": traj["cluster_id"],
                }
            )
    return samples


def collate_careset_batch(
    samples: Sequence[Mapping[str, Any]],
    *,
    modalities: Sequence[str] = ("medication", "procedure", "lab"),
) -> CARESetBatch:
    """Pad variable-length visit histories and auxiliary streams into a CARESetBatch."""
    bsz = len(samples)
    max_len = max(max(len(s["hist_sets"]), 1) for s in samples)
    max_set = max(max((len(v) for v in s["hist_sets"]), default=1) for s in samples)
    max_ev = max(max((len(s["aux"][m]["code"]) for m in modalities), default=1) for s in samples)
    max_ev = max(max_ev, 1)

    num_labels = samples[0]["target"].shape[0]
    k_dx = samples[0]["decayed_dx_counts"].shape[0]
    static_dim = samples[0]["static"].shape[0]

    h_codes = torch.zeros((bsz, max_len, max_set), dtype=torch.long)
    h_gaps = torch.zeros((bsz, max_len), dtype=torch.float32)
    h_mask = torch.zeros((bsz, max_len), dtype=torch.bool)
    h_lens = torch.zeros(bsz, dtype=torch.long)
    prev_ind = torch.zeros((bsz, num_labels), dtype=torch.float32)
    dec_dx = torch.zeros((bsz, k_dx, num_labels), dtype=torch.float32)

    a_codes = torch.zeros((bsz, len(modalities), max_ev), dtype=torch.long)
    a_ages = torch.zeros((bsz, len(modalities), max_ev), dtype=torch.float32)
    a_vals = torch.zeros((bsz, len(modalities), max_ev), dtype=torch.float32)
    a_vmask = torch.zeros((bsz, len(modalities), max_ev), dtype=torch.float32)
    a_abn = torch.zeros((bsz, len(modalities), max_ev), dtype=torch.float32)
    a_emask = torch.zeros((bsz, len(modalities), max_ev), dtype=torch.bool)
    static_t = torch.zeros((bsz, static_dim), dtype=torch.float32)
    target_t = torch.zeros((bsz, num_labels), dtype=torch.float32)
    tgap_t = torch.zeros(bsz, dtype=torch.float32)

    for i, s in enumerate(samples):
        L = len(s["hist_sets"])
        h_lens[i] = max(L, 1)
        for t_i, codes in enumerate(s["hist_sets"]):
            h_mask[i, t_i] = True
            h_gaps[i, t_i] = float(s["hist_gaps_log"][t_i])
            if codes:
                h_codes[i, t_i, : len(codes)] = torch.tensor(codes, dtype=torch.long)
        prev_ind[i] = torch.from_numpy(s["previous_indicator"])
        dec_dx[i] = torch.from_numpy(s["decayed_dx_counts"])
        for m_i, mod in enumerate(modalities):
            sl = s["aux"][mod]
            n_e = len(sl["code"])
            if n_e > 0:
                a_codes[i, m_i, :n_e] = torch.from_numpy(sl["code"])
                a_ages[i, m_i, :n_e] = torch.from_numpy(sl["ages"])
                a_vals[i, m_i, :n_e] = torch.from_numpy(sl["value"])
                a_vmask[i, m_i, :n_e] = torch.from_numpy(sl["value_mask"])
                a_abn[i, m_i, :n_e] = torch.from_numpy(sl["abnormal"])
                a_emask[i, m_i, :n_e] = True
        static_t[i] = torch.from_numpy(s["static"])
        target_t[i] = torch.from_numpy(s["target"])
        tgap_t[i] = float(s["target_log_gap"])

    return CARESetBatch(
        history_codes=h_codes,
        history_gaps_log=h_gaps,
        history_mask=h_mask,
        history_lengths=h_lens,
        previous_indicator=prev_ind,
        decayed_dx_counts=dec_dx,
        aux_codes=a_codes,
        aux_ages_days=a_ages,
        aux_values=a_vals,
        aux_value_mask=a_vmask,
        aux_abnormal=a_abn,
        aux_event_mask=a_emask,
        static_features=static_t,
        target_multi_hot=target_t,
        target_log_gap=tgap_t,
    )


class HospitalCappedEpochSampler(Sampler):
    """Per-epoch sampler capping any single hospital's transition share (<= 0.15 on eICU-CRD)."""

    def __init__(self, cluster_ids: Sequence[Any], max_share: float = 0.15, seed: int = 42) -> None:
        self.cluster_ids = list(cluster_ids)
        self.max_share = float(max_share)
        self.seed = int(seed)
        self.epoch = 0

        by_cluster: dict[Any, list[int]] = {}
        for idx, cid in enumerate(self.cluster_ids):
            by_cluster.setdefault(cid, []).append(idx)
        self.by_cluster = by_cluster
        self.cap = max(1, int(math.floor(self.max_share * len(self.cluster_ids))))

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        selected: list[int] = []
        for idxs in self.by_cluster.values():
            if len(idxs) > self.cap:
                chosen = rng.choice(idxs, size=self.cap, replace=False).tolist()
            else:
                chosen = list(idxs)
            selected.extend(chosen)
        rng.shuffle(selected)
        return iter(selected)

    def __len__(self) -> int:
        return sum(min(len(idxs), self.cap) for idxs in self.by_cluster.values())
