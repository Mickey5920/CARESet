"""CARESet: Calibrated Adaptive Routing of Evidence for Longitudinal Diagnosis-Set Forecasting."""

from .data_protocol import (
    CARESetBatch,
    FIRST_DISEASE_ID,
    PAD_ID,
    UNK_ID,
    HospitalCappedEpochSampler,
    build_causal_transitions,
    collapse_consecutive_duplicate_sets,
    fit_event_age_quantile_anchors,
)
from .evaluation import (
    compute_calibration_bins,
    fit_logistic_calibration,
    holm_bonferroni_adjust,
    paired_cluster_inference,
    progressive_source_deletion_audit,
    recalibrated_chapter_dca,
)
from .sparse_memory import (
    SparseTemporalMemoryBranch,
    apply_causal_icd_crosswalk,
    apply_temperature_scaling,
    extract_causal_sparse_features,
    fit_validation_temperature,
    fuse_equal_weight_logits,
)

try:
    from .baselines_adapter import SameInputBaselineReadoutMixin, SharedAuxiliaryContext
    from .model import (
        CARESetNeuralBranch,
        SelectiveStateSpaceBlock,
        SetEncoder,
        ThirteenSourceCandidateRouter,
        careset_loss,
    )
except Exception:  # pragma: no cover - PyTorch modules require torch installed
    pass

__all__ = [
    "PAD_ID",
    "UNK_ID",
    "FIRST_DISEASE_ID",
    "CARESetBatch",
    "SetEncoder",
    "SelectiveStateSpaceBlock",
    "ThirteenSourceCandidateRouter",
    "CARESetNeuralBranch",
    "careset_loss",
    "extract_causal_sparse_features",
    "SparseTemporalMemoryBranch",
    "fuse_equal_weight_logits",
    "fit_validation_temperature",
    "apply_temperature_scaling",
    "apply_causal_icd_crosswalk",
    "fit_event_age_quantile_anchors",
    "collapse_consecutive_duplicate_sets",
    "build_causal_transitions",
    "HospitalCappedEpochSampler",
    "SharedAuxiliaryContext",
    "SameInputBaselineReadoutMixin",
    "compute_calibration_bins",
    "fit_logistic_calibration",
    "holm_bonferroni_adjust",
    "paired_cluster_inference",
    "recalibrated_chapter_dca",
    "progressive_source_deletion_audit",
]
