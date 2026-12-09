"""CARESet Neural Branch: Role-Decoupled Set-Aware Anchor & 13-Source Candidate Router.

Implements Section III-C, III-D, and III-F (Eqs. 1-9, 11) in pure PyTorch with no
custom CUDA kernel compilation required.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from .data_protocol import CARESetBatch, FIRST_DISEASE_ID, PAD_ID


class SetEncoder(nn.Module):
    """Permutation-invariant within-visit diagnosis set encoder (Eq. 1)."""

    def __init__(self, num_labels: int, d_model: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.embedding = nn.Embedding(num_labels, d_model, padding_idx=PAD_ID)
        self.time_proj = nn.Sequential(
            nn.Linear(1, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, codes: torch.Tensor, gaps_log: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(codes)
        code_mask = codes.ne(PAD_ID).unsqueeze(-1)
        denom = code_mask.sum(dim=2).clamp_min(1)
        set_repr = (embedded * code_mask.to(embedded.dtype)).sum(dim=2) / denom.to(embedded.dtype)
        time_repr = self.time_proj(gaps_log.unsqueeze(-1))
        return self.norm(set_repr + time_repr)


class SelectiveStateSpaceBlock(nn.Module):
    """Causal pure-PyTorch selective state-space scan block (kernel width 3)."""

    def __init__(
        self,
        d_model: int,
        hidden_dim: int,
        dropout: float = 0.2,
        kernel_size: int = 3,
    ) -> None:
        super().__init__()
        kernel = max(int(kernel_size), 1)
        self.norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, 2 * hidden_dim)
        self.depthwise_conv = nn.Conv1d(
            hidden_dim,
            hidden_dim,
            kernel_size=kernel,
            padding=kernel - 1,
            groups=hidden_dim,
        )
        self.decay_proj = nn.Linear(hidden_dim, hidden_dim)
        self.drive_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        residual = values
        x = self.norm(values)
        gate_raw, drive_raw = self.in_proj(x).chunk(2, dim=-1)
        gate = torch.sigmoid(gate_raw)
        drive_raw = F.silu(drive_raw)
        conv = self.depthwise_conv(drive_raw.transpose(1, 2))[..., : values.size(1)].transpose(1, 2)
        decay = torch.sigmoid(self.decay_proj(conv))
        drive = torch.tanh(self.drive_proj(conv))

        state = values.new_zeros(values.size(0), drive.size(-1))
        outputs: list[torch.Tensor] = []
        for step in range(values.size(1)):
            candidate = decay[:, step, :] * state + (1.0 - decay[:, step, :]) * drive[:, step, :]
            active = mask[:, step].unsqueeze(-1)
            state = torch.where(active, candidate, state)
            outputs.append(state)
        scanned = torch.stack(outputs, dim=1) * gate
        return residual + self.dropout(self.out_proj(scanned))


class ThirteenSourceCandidateRouter(nn.Module):
    """13-source quantile-anchored evidence bank and dual shared/candidate routing (Eqs. 6-9).

    Supports exact Table III ablations via ``ablation_mode``:
      - ``"none"``: complete CARESet dual shared + candidate-specific routing
      - ``"shared_only"``: w/o Direct-Residual Pathway (composition = [1, 0])
      - ``"candidate_agnostic"``: w/o Candidate-Specific Router (broadcast mean router score)
    """

    def __init__(
        self,
        *,
        num_labels: int,
        d_model: int,
        hidden_dim: int,
        dropout: float,
        vocab_sizes: Sequence[int],
        scale_days: Sequence[Sequence[float]],
        static_dim: int,
        rank: int = 32,
        modality_dropout: float = 0.05,
        residual_bound: float = 4.0,
        coverage_max_events: int = 256,
        ablation_mode: str = "none",
    ) -> None:
        super().__init__()
        if ablation_mode not in {"none", "shared_only", "candidate_agnostic"}:
            raise ValueError(f"Unsupported router ablation_mode: {ablation_mode}")
        self.num_labels = int(num_labels)
        self.d_model = int(d_model)
        self.rank = int(rank)
        self.num_modalities = len(vocab_sizes)
        self.num_scales = len(scale_days[0])
        self.static_dim = int(static_dim)
        self.modality_dropout = float(modality_dropout)
        self.residual_bound = float(residual_bound)
        self.coverage_max_events = int(coverage_max_events)
        self.ablation_mode = str(ablation_mode)
        self.num_event_sources = self.num_modalities * self.num_scales
        self.num_sources = self.num_event_sources + (1 if self.static_dim > 0 else 0)

        anchors = torch.tensor(scale_days, dtype=torch.float32)
        if not torch.isfinite(anchors).all() or bool((anchors <= 0.0).any()):
            raise ValueError("Scale anchors must be finite and strictly positive")
        self.register_buffer("scale_anchors_days", anchors)

        self.event_embeddings = nn.ModuleList(
            [nn.Embedding(int(size), d_model, padding_idx=0) for size in vocab_sizes]
        )
        self.value_projections = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(3, d_model), nn.GELU(), nn.Dropout(dropout))
                for _ in vocab_sizes
            ]
        )
        self.event_norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in vocab_sizes])
        self.modality_embedding = nn.Parameter(torch.empty(self.num_modalities, d_model))
        self.scale_embedding = nn.Parameter(torch.empty(self.num_modalities, self.num_scales, d_model))

        if self.static_dim > 0:
            self.static_encoder: nn.Module | None = nn.Sequential(
                nn.LayerNorm(self.static_dim),
                nn.Linear(self.static_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, d_model),
                nn.LayerNorm(d_model),
            )
            self.static_source_embedding = nn.Parameter(torch.empty(d_model))
        else:
            self.static_encoder = None
            self.register_parameter("static_source_embedding", None)

        source_feat_dim = d_model + 3
        self.shared_context = nn.Sequential(
            nn.LayerNorm(2 * d_model),
            nn.Linear(2 * d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, rank),
        )
        self.shared_source_key = nn.Linear(source_feat_dim, rank)
        self.shared_source_bias = nn.Parameter(torch.zeros(self.num_sources))
        self.shared_readout = nn.Linear(d_model, rank, bias=False)
        self.shared_label_query = nn.Parameter(torch.empty(num_labels, rank))

        self.direct_source_key = nn.Linear(d_model, rank, bias=False)
        self.direct_label_query = nn.Parameter(torch.empty(num_labels, rank))
        self.direct_label_bias = nn.Parameter(torch.zeros(num_labels, self.num_sources))

        self.router_source_key = nn.Linear(source_feat_dim, rank)
        self.router_label_query = nn.Parameter(torch.empty(num_labels, rank))
        self.router_candidate_bias = nn.Parameter(torch.zeros(num_labels, self.num_sources))
        self.router_temperature_log = nn.Parameter(torch.tensor(0.0))

        self.composition_gate = nn.Sequential(
            nn.LayerNorm(3 * d_model),
            nn.Linear(3 * d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )
        self.time_context_projection = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model, bias=False),
        )
        self.output_strength_logit = nn.Parameter(torch.tensor(-1.1))
        self.dropout = nn.Dropout(dropout)

        nn.init.xavier_uniform_(self.modality_embedding)
        nn.init.xavier_uniform_(self.scale_embedding)
        if self.static_source_embedding is not None:
            nn.init.normal_(self.static_source_embedding, std=d_model**-0.5)
        for q in (self.shared_label_query, self.direct_label_query, self.router_label_query):
            nn.init.normal_(q, std=rank**-0.5)
        nn.init.xavier_uniform_(self.time_context_projection[-1].weight, gain=0.1)
        nn.init.normal_(self.direct_label_bias, std=0.005)
        nn.init.normal_(self.router_candidate_bias, std=0.005)

    @staticmethod
    def _masked_softmax(logits: torch.Tensor, mask: torch.Tensor, dim: int) -> torch.Tensor:
        mask_bool = mask.to(dtype=torch.bool)
        masked = logits.masked_fill(~mask_bool, -1.0e4)
        weights = torch.softmax(masked, dim=dim) * mask_bool.to(logits.dtype)
        return weights / weights.sum(dim=dim, keepdim=True).clamp_min(1.0e-8)

    def _pool_event_sources(
        self,
        codes: torch.Tensor,
        ages_days: torch.Tensor,
        values: torch.Tensor,
        value_mask: torch.Tensor,
        abnormal: torch.Tensor,
        event_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        scales = self.scale_anchors_days.to(device=ages_days.device, dtype=ages_days.dtype)
        normalizer = max(float(math.log1p(max(self.coverage_max_events, 1))), 1.0)
        pooled_list, quality_list, avail_list = [], [], []

        for m in range(self.num_modalities):
            mask = event_mask[:, m].to(dtype=torch.bool)
            available = mask.any(dim=-1)
            avail_list.append(available)
            numeric = torch.stack(
                [
                    values[:, m] * value_mask[:, m].to(values.dtype),
                    value_mask[:, m].to(values.dtype),
                    abnormal[:, m],
                ],
                dim=-1,
            )
            emb = self.event_norms[m](self.event_embeddings[m](codes[:, m]) + self.value_projections[m](numeric))
            emb = self.dropout(emb)
            age = ages_days[:, m].clamp_min(0.0)
            scale = scales[m].view(1, self.num_scales, 1)
            decay = torch.exp(-age.unsqueeze(1) / scale) * mask.unsqueeze(1).to(age.dtype)
            decayed_mass = decay.sum(dim=-1, keepdim=True)
            pooled = torch.einsum("bke,bed->bkd", decay / decayed_mass.clamp_min(1.0e-8), emb)
            # Mass-aware exponential pooling (Eq. 6)
            mass_scale = 1.0 + torch.log1p(decayed_mass) / normalizer
            pooled = pooled * mass_scale.to(pooled.dtype)
            pooled = pooled + self.modality_embedding[m].view(1, 1, -1) + self.scale_embedding[m].unsqueeze(0)
            pooled = pooled * available.view(-1, 1, 1).to(pooled.dtype)

            count = mask.sum(dim=-1).to(dtype=age.dtype)
            recency = age.masked_fill(~mask, float("inf")).amin(dim=-1)
            recency = torch.where(available, recency, torch.zeros_like(recency))
            coverage = torch.log1p(count) / normalizer
            recency_support = torch.exp(-recency.unsqueeze(-1) / scales[m].view(1, -1))
            quality = torch.stack(
                [
                    available.to(age.dtype).unsqueeze(-1).expand(-1, self.num_scales),
                    coverage.unsqueeze(-1).expand(-1, self.num_scales),
                    recency_support,
                ],
                dim=-1,
            )
            pooled_list.append(pooled)
            quality_list.append(quality)

        return (
            torch.stack(pooled_list, dim=1),
            torch.stack(quality_list, dim=1),
            torch.stack(avail_list, dim=1),
        )

    def forward(
        self,
        *,
        diagnosis_context: torch.Tensor,
        aux_codes: torch.Tensor,
        aux_ages_days: torch.Tensor,
        aux_values: torch.Tensor,
        aux_value_mask: torch.Tensor,
        aux_abnormal: torch.Tensor,
        aux_event_mask: torch.Tensor,
        static_features: torch.Tensor | None,
        force_source_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        pooled, quality, original_avail = self._pool_event_sources(
            aux_codes, aux_ages_days, aux_values, aux_value_mask, aux_abnormal, aux_event_mask
        )
        bsz = diagnosis_context.size(0)
        if self.training and self.modality_dropout > 0.0:
            keep = torch.rand(bsz, self.num_modalities, device=diagnosis_context.device).ge(self.modality_dropout)
        else:
            keep = torch.ones(bsz, self.num_modalities, device=diagnosis_context.device, dtype=torch.bool)
        active_avail = original_avail & keep
        pooled = pooled * active_avail.unsqueeze(-1).unsqueeze(-1).to(pooled.dtype)
        quality = quality.clone()
        quality[..., 0] = active_avail.unsqueeze(-1).to(quality.dtype)

        source_states = pooled.reshape(bsz, self.num_event_sources, self.d_model)
        source_quality = quality.reshape(bsz, self.num_event_sources, 3)
        source_avail = active_avail.unsqueeze(-1).expand(-1, -1, self.num_scales).reshape(bsz, self.num_event_sources)

        static_context = torch.zeros_like(diagnosis_context)
        if self.static_encoder is not None and static_features is not None:
            static_avail = torch.isfinite(static_features).all(dim=-1)
            safe_static = torch.nan_to_num(static_features, nan=0.0, posinf=0.0, neginf=0.0)
            static_context = self.static_encoder(safe_static)
            static_state = (static_context + self.static_source_embedding.view(1, -1)) * static_avail.unsqueeze(-1).to(static_context.dtype)
            static_quality = static_avail.to(source_quality.dtype).unsqueeze(-1).expand(-1, 3)
            source_states = torch.cat([source_states, static_state.unsqueeze(1)], dim=1)
            source_quality = torch.cat([source_quality, static_quality.unsqueeze(1)], dim=1)
            source_avail = torch.cat([source_avail, static_avail.unsqueeze(1)], dim=1)

        if force_source_mask is not None:
            # Used for progressive 13-source deletion faithfulness audits (Fig. 7a-b)
            keep_src = force_source_mask.to(device=source_avail.device, dtype=torch.bool)
            source_avail = source_avail & keep_src
            source_states = source_states * source_avail.unsqueeze(-1).to(source_states.dtype)
            source_quality = source_quality * source_avail.unsqueeze(-1).to(source_quality.dtype)

        source_features = torch.cat([source_states, source_quality], dim=-1)

        # Shared-context pathway
        shared_q = self.shared_context(torch.cat([diagnosis_context, static_context], dim=-1))
        shared_k = self.shared_source_key(source_features)
        shared_scores = torch.einsum("br,bsr->bs", shared_q, shared_k) / math.sqrt(self.rank) + self.shared_source_bias.unsqueeze(0)
        shared_w = self._masked_softmax(shared_scores, source_avail, dim=1)
        shared_repr = torch.einsum("bs,bsd->bd", shared_w, source_states)
        shared_logits = torch.einsum("br,vr->bv", self.shared_readout(shared_repr), self.shared_label_query) / math.sqrt(self.rank)

        # Candidate-specific pathway (role-free queries, Eqs. 7-8)
        direct_k = self.direct_source_key(source_states)
        direct_scores = torch.einsum("bsr,vr->bvs", direct_k, self.direct_label_query) / math.sqrt(self.rank) + self.direct_label_bias.unsqueeze(0)
        router_k = self.router_source_key(source_features)
        router_scores = torch.einsum("bsr,vr->bvs", router_k, self.router_label_query) / math.sqrt(self.rank) + self.router_candidate_bias.unsqueeze(0)
        tau_route = torch.exp(self.router_temperature_log.clamp(-2.0, 2.0))

        if self.ablation_mode == "candidate_agnostic":
            mean_scores = router_scores[:, FIRST_DISEASE_ID:, :].mean(dim=1, keepdim=True)
            router_w = self._masked_softmax(mean_scores / tau_route, source_avail.unsqueeze(1), dim=-1).expand(-1, self.num_labels, -1)
        else:
            cand_mask = source_avail.unsqueeze(1).expand(-1, self.num_labels, -1)
            router_w = self._masked_softmax(router_scores / tau_route, cand_mask, dim=-1)
        direct_logits = (router_w * direct_scores).sum(dim=-1)

        # Patient-level simplex composition gate gamma_T
        gamma = torch.softmax(self.composition_gate(torch.cat([diagnosis_context, shared_repr, static_context], dim=-1)), dim=-1)
        if self.ablation_mode == "shared_only":
            gamma = torch.zeros_like(gamma)
            gamma[:, 0] = 1.0
        z_route = gamma[:, 0:1] * shared_logits + gamma[:, 1:2] * direct_logits

        # Centered bounded residual (Eq. 9; out-of-place for clean autograd)
        eval_route = z_route[:, FIRST_DISEASE_ID:]
        centered_eval = eval_route - eval_route.mean(dim=-1, keepdim=True)
        centered = torch.cat([torch.zeros_like(z_route[:, :FIRST_DISEASE_ID]), centered_eval], dim=-1)
        beta = torch.sigmoid(self.output_strength_logit)
        residual = beta * self.residual_bound * torch.tanh(centered / self.residual_bound)
        no_aux = ~source_avail.any(dim=-1)
        residual = residual.masked_fill(no_aux.unsqueeze(-1), 0.0)
        time_ctx = self.time_context_projection(shared_repr).masked_fill(no_aux.unsqueeze(-1), 0.0)

        return residual, {
            "multimodal_residual": residual,
            "shared_weights": shared_w,
            "candidate_router_weights": router_w,
            "composition_gamma": gamma,
            "source_available": source_avail,
            "time_context": time_ctx,
            "beta": beta,
        }


class CARESetNeuralBranch(nn.Module):
    """Complete CARESet Neural Branch (Section III-C & III-D)."""

    def __init__(
        self,
        *,
        num_labels: int,
        aux_vocab_sizes: Sequence[int],
        aux_scale_days: Sequence[Sequence[float]],
        static_dim: int = 5,
        d_model: int = 256,
        hidden_dim: int = 256,
        num_ssm_layers: int = 2,
        ssm_kernel_size: int = 3,
        hawkes_rank: int = 64,
        hawkes_scales_days: Sequence[float] = (7.0, 30.0, 365.0),
        router_rank: int = 32,
        dropout: float = 0.2,
        modality_dropout: float = 0.05,
        residual_bound: float = 4.0,
        use_multimodal: bool = True,
        router_ablation_mode: str = "none",
        use_historical_recurrence: bool = True,
    ) -> None:
        super().__init__()
        self.num_labels = int(num_labels)
        self.d_model = int(d_model)
        self.hawkes_rank = int(hawkes_rank)
        self.num_dx_scales = len(hawkes_scales_days)
        self.use_historical_recurrence = bool(use_historical_recurrence)

        self.set_encoder = SetEncoder(num_labels, d_model, dropout)
        self.ssm_layers = nn.ModuleList(
            [SelectiveStateSpaceBlock(d_model, hidden_dim, dropout, ssm_kernel_size) for _ in range(num_ssm_layers)]
        )
        self.seq_label_head = nn.Linear(d_model, num_labels)

        # Low-rank multiscale Hawkes excitation (Eq. 2)
        self.source_factor = nn.Parameter(torch.empty(self.num_dx_scales, num_labels, hawkes_rank))
        self.target_factor = nn.Parameter(torch.empty(self.num_dx_scales, num_labels, hawkes_rank))
        self.hawkes_hidden_proj = nn.Linear(self.num_dx_scales * hawkes_rank, d_model)
        self.hawkes_disease_embedding = nn.Parameter(torch.empty(num_labels, d_model))
        self.hawkes_context_norm = nn.LayerNorm(d_model)
        self.hawkes_logit_scale = nn.Parameter(torch.tensor(0.0))

        # Orthogonal historical-only diagonal recurrence (Eq. 4, zero-initialized)
        self.hist_diag_weight = nn.Parameter(torch.zeros(self.num_dx_scales, num_labels))

        # Latest-visit recency context c_T^{rec} and active persistence (Eq. 3)
        self.copy_context_embedding = nn.Parameter(torch.empty(num_labels, d_model))
        self.copy_size_proj = nn.Linear(2, d_model)
        self.copy_context_norm = nn.LayerNorm(d_model)
        self.copy_log_scale = nn.Parameter(torch.tensor(0.0))
        self.copy_label_bias = nn.Parameter(torch.zeros(num_labels))
        self.copy_calibration = nn.Linear(d_model, num_labels)

        # Anchor controller & fusion
        ctrl_dim = 3 * d_model + 3
        self.fusion_gate = nn.Sequential(nn.Linear(ctrl_dim, d_model), nn.Sigmoid())
        self.fusion_norm = nn.LayerNorm(d_model)
        self.scale_gate = nn.Linear(ctrl_dim, self.num_dx_scales)
        self.bias = nn.Parameter(torch.zeros(num_labels))
        self.dropout = nn.Dropout(dropout)

        # Optional 13-source candidate-adaptive router (Section III-D)
        if use_multimodal:
            self.router: ThirteenSourceCandidateRouter | None = ThirteenSourceCandidateRouter(
                num_labels=num_labels,
                d_model=d_model,
                hidden_dim=hidden_dim,
                dropout=dropout,
                vocab_sizes=aux_vocab_sizes,
                scale_days=aux_scale_days,
                static_dim=static_dim,
                rank=router_rank,
                modality_dropout=modality_dropout,
                residual_bound=residual_bound,
                ablation_mode=router_ablation_mode,
            )
        else:
            self.router = None

        # Non-negative softplus arrival-time head
        self.time_head = nn.Sequential(
            nn.Linear(4 * d_model + 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

        nn.init.normal_(self.source_factor, std=hawkes_rank**-0.5)
        nn.init.normal_(self.target_factor, std=hawkes_rank**-0.5)
        nn.init.normal_(self.hawkes_disease_embedding, std=d_model**-0.5)
        nn.init.normal_(self.copy_context_embedding, std=d_model**-0.5)

    @staticmethod
    def _compact_gap_features(batch: CARESetBatch) -> torch.Tensor:
        bsz = batch.history_gaps_log.size(0)
        row = torch.arange(bsz, device=batch.history_gaps_log.device)
        last_idx = (batch.history_lengths.long() - 1).clamp_min(0)
        last_gap_log = batch.history_gaps_log[row, last_idx]
        last_gap_days = torch.expm1(last_gap_log.clamp_min(0.0))
        prev_size = batch.previous_indicator[:, FIRST_DISEASE_ID:].sum(dim=1)
        return torch.stack(
            [last_gap_log, torch.log1p(prev_size), torch.exp(-last_gap_days / 30.0)],
            dim=-1,
        )

    def forward_with_aux(
        self,
        batch: CARESetBatch,
        *,
        force_source_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        # 1. Permutation-invariant visit encoder + causal 2-layer SSM -> h_T
        e_seq = self.set_encoder(batch.history_codes, batch.history_gaps_log)
        states = e_seq
        for layer in self.ssm_layers:
            states = layer(states, batch.history_mask)
        bsz = states.size(0)
        row = torch.arange(bsz, device=states.device)
        last_idx = (batch.history_lengths.long() - 1).clamp_min(0)
        h_t = states[row, last_idx]
        l_seq = self.seq_label_head(h_t)

        # 2. Low-rank multiscale Hawkes excitation (Eq. 2) + orthogonal historical recurrence (Eq. 4)
        counts = torch.log1p(batch.decayed_dx_counts.clamp_min(0.0))  # [B, K_dx, V]
        source = F.softplus(self.source_factor) / math.sqrt(self.hawkes_rank)
        u_t = torch.einsum("bkv,kvr->bkr", counts, source)
        eta = torch.einsum("bkr,kvr->bkv", u_t, self.target_factor) / math.sqrt(self.hawkes_rank)

        hidden_repr = self.hawkes_hidden_proj(u_t.flatten(start_dim=1))
        pad_neg = eta.new_full((bsz, self.num_dx_scales, FIRST_DISEASE_ID), -1.0e4)
        ctx_logits = torch.cat([pad_neg, eta[:, :, FIRST_DISEASE_ID:]], dim=-1)
        trig_w = torch.softmax(ctx_logits, dim=-1)
        dx_ctx = torch.einsum("bkv,vd->bkd", trig_w, self.hawkes_disease_embedding).mean(dim=1)
        a_t = self.dropout(self.hawkes_context_norm(hidden_repr + dx_ctx))

        hist_only_mask = (1.0 - batch.previous_indicator.clamp(0.0, 1.0)).to(counts.dtype)
        if self.use_historical_recurrence:
            l_hist_raw = counts * hist_only_mask.unsqueeze(1) * self.hist_diag_weight.unsqueeze(0)
            l_hist = torch.cat([torch.zeros_like(l_hist_raw[:, :, :FIRST_DISEASE_ID]), l_hist_raw[:, :, FIRST_DISEASE_ID:]], dim=-1)
        else:
            l_hist = torch.zeros_like(eta)
        scale_terms = eta + l_hist

        # 3. Latest-visit recency context c_T^{rec} and controller o_T
        x_gap = self._compact_gap_features(batch)
        prev = batch.previous_indicator
        denom = prev[:, FIRST_DISEASE_ID:].sum(dim=1, keepdim=True).clamp_min(1.0)
        c_rec = self.copy_context_norm((prev @ self.copy_context_embedding) / denom + self.copy_size_proj(x_gap[:, :2]))

        o_t = torch.cat([h_t, a_t, c_rec, x_gap], dim=-1)
        g_t = self.fusion_gate(o_t)
        f_t = self.fusion_norm(g_t * h_t + (1.0 - g_t) * a_t + c_rec)
        pi_t = torch.softmax(self.scale_gate(o_t), dim=-1)
        alpha_h = F.softplus(self.hawkes_logit_scale)

        # Active persistence (Eq. 3, strictly orthogonal to Eq. 4)
        l_pers = prev * (F.softplus(self.copy_log_scale) + self.copy_label_bias.unsqueeze(0) + self.copy_calibration(f_t))

        # Anchor logit (Eq. 5; out-of-place PAD/UNK masking for clean autograd)
        hawkes_mix = torch.einsum("bk,bkv->bv", pi_t, scale_terms)
        z_base_raw = self.bias.unsqueeze(0) + self.seq_label_head(f_t) + l_seq + alpha_h * hawkes_mix + l_pers
        pad_mask_val = z_base_raw.new_full((bsz, FIRST_DISEASE_ID), -20.0)
        z_base = torch.cat([pad_mask_val, z_base_raw[:, FIRST_DISEASE_ID:]], dim=-1)

        # 4. 13-source candidate-adaptive multimodal routing (Eqs. 6-9)
        aux: dict[str, torch.Tensor] = {
            "base_logits": z_base,
            "persistence_logits": l_pers,
            "historical_recurrence_logits": l_hist,
            "previous_indicator": prev,
            "hist_only_mask": hist_only_mask,
        }
        time_fused = f_t
        z_n = z_base
        if self.router is not None:
            dz_mm, r_aux = self.router(
                diagnosis_context=f_t,
                aux_codes=batch.aux_codes,
                aux_ages_days=batch.aux_ages_days,
                aux_values=batch.aux_values,
                aux_value_mask=batch.aux_value_mask,
                aux_abnormal=batch.aux_abnormal,
                aux_event_mask=batch.aux_event_mask,
                static_features=batch.static_features,
                force_source_mask=force_source_mask,
            )
            z_n_raw = z_base + dz_mm.to(dtype=z_base.dtype)
            z_n = torch.cat([pad_mask_val, z_n_raw[:, FIRST_DISEASE_ID:]], dim=-1)
            time_fused = f_t + r_aux["time_context"].to(dtype=f_t.dtype)
            aux.update(r_aux)

        time_in = torch.cat([time_fused, h_t, a_t, c_rec, x_gap], dim=-1)
        pred_log_gap = F.softplus(self.time_head(time_in).squeeze(-1))
        aux["neural_logits"] = z_n
        aux["predicted_log_gap"] = pred_log_gap
        return z_n, pred_log_gap, aux

    def forward(self, batch: CARESetBatch) -> tuple[torch.Tensor, torch.Tensor]:
        z_n, pred_log_gap, _ = self.forward_with_aux(batch)
        return z_n, pred_log_gap


def careset_loss(
    neural_logits: torch.Tensor,
    pred_log_gap: torch.Tensor,
    target_multi_hot: torch.Tensor,
    target_log_gap: torch.Tensor,
    time_loss_weight: float = 0.1,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Unweighted multi-label BCE + 0.1 * Smooth-L1 arrival-time loss (Eq. 11)."""
    eval_logits = neural_logits[:, FIRST_DISEASE_ID:]
    eval_targets = target_multi_hot[:, FIRST_DISEASE_ID:].to(dtype=eval_logits.dtype)
    bce = F.binary_cross_entropy_with_logits(eval_logits, eval_targets)
    time_loss = F.smooth_l1_loss(pred_log_gap, target_log_gap.to(dtype=pred_log_gap.dtype))
    total = bce + float(time_loss_weight) * time_loss
    return total, {"total": float(total.item()), "bce": float(bce.item()), "time": float(time_loss.item())}
