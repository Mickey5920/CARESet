"""Shared Same-Input Multimodal Adapter for Published Comparators (Section IV-A2).

All nine published longitudinal EHR and continuous-time point-process baselines keep their
native diagnosis encoders and receive the exact same causal medication, procedure, laboratory,
and static inputs through ``SharedAuxiliaryContext`` (one mean summary per modality + shared
projection to backbone hidden width, with no candidate-specific routing or CARESet evidence bank).
"""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn
from torch.nn import functional as F

from .data_protocol import CARESetBatch, FIRST_DISEASE_ID


class SharedAuxiliaryContext(nn.Module):
    """Mean-pooled per-modality auxiliary encoder shared across matched baselines."""

    def __init__(
        self,
        aux_vocab_sizes: Sequence[int],
        static_dim: int,
        output_dim: int,
        event_dim: int = 32,
    ) -> None:
        super().__init__()
        self.aux_vocab_sizes = tuple(int(v) for v in aux_vocab_sizes)
        self.code_embeddings = nn.ModuleList(
            nn.Embedding(size, event_dim, padding_idx=0) for size in self.aux_vocab_sizes
        )
        self.numeric_projections = nn.ModuleList(
            nn.Sequential(nn.Linear(4, event_dim), nn.GELU()) for _ in self.aux_vocab_sizes
        )
        self.event_norms = nn.ModuleList(nn.LayerNorm(event_dim) for _ in self.aux_vocab_sizes)
        in_width = len(self.aux_vocab_sizes) * (event_dim + 1) + int(static_dim)
        self.projection = nn.Sequential(
            nn.Linear(in_width, int(output_dim)),
            nn.GELU(),
            nn.LayerNorm(int(output_dim)),
        )

    def forward(self, batch: CARESetBatch) -> torch.Tensor:
        summaries = []
        for m in range(len(self.aux_vocab_sizes)):
            valid = batch.aux_event_mask[:, m].bool()
            codes = torch.where(valid, batch.aux_codes[:, m], torch.zeros_like(batch.aux_codes[:, m]))
            obs = batch.aux_value_mask[:, m].to(batch.aux_values.dtype)
            vals = torch.nan_to_num(batch.aux_values[:, m], nan=0.0) * obs
            ages_log = torch.log1p(batch.aux_ages_days[:, m].clamp_min(0.0))
            abn = batch.aux_abnormal[:, m]
            num = torch.stack([ages_log, vals, obs, abn], dim=-1)
            emb = self.event_norms[m](self.code_embeddings[m](codes) + self.numeric_projections[m](num))
            w = valid.to(emb.dtype).unsqueeze(-1)
            pooled = (emb * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)
            avail = valid.any(dim=1, keepdim=True).to(emb.dtype)
            summaries.append(torch.cat([pooled, avail], dim=-1))
        static_safe = torch.nan_to_num(batch.static_features, nan=0.0)
        return self.projection(torch.cat([*summaries, static_safe], dim=-1))


class SameInputBaselineReadoutMixin:
    """Shared multimodal fusion, masked multi-label diagnosis head, and softplus time head."""

    def _init_baseline_readout(
        self,
        *,
        repr_dim: int,
        num_labels: int,
        aux_vocab_sizes: Sequence[int],
        static_dim: int,
        dropout: float = 0.2,
    ) -> None:
        self.num_labels = int(num_labels)
        self.auxiliary_context = SharedAuxiliaryContext(aux_vocab_sizes, static_dim, repr_dim)
        self.shared_fusion = nn.Sequential(
            nn.Linear(2 * repr_dim, repr_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(repr_dim),
        )
        self.label_head = nn.Linear(repr_dim, self.num_labels)
        self.time_head = nn.Sequential(
            nn.Linear(repr_dim, max(repr_dim // 2, 16)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(max(repr_dim // 2, 16), 1),
        )

    def _readout_from_state(self, diagnosis_state: torch.Tensor, batch: CARESetBatch) -> tuple[torch.Tensor, torch.Tensor]:
        aux = self.auxiliary_context(batch).to(diagnosis_state.dtype)
        fused = self.shared_fusion(torch.cat([diagnosis_state, aux], dim=-1))
        logits_raw = self.label_head(fused)
        pad_val = logits_raw.new_full((logits_raw.size(0), FIRST_DISEASE_ID), -20.0)
        logits = torch.cat([pad_val, logits_raw[:, FIRST_DISEASE_ID:]], dim=-1)
        pred_log_gap = F.softplus(self.time_head(fused).squeeze(-1))
        return logits, pred_log_gap
