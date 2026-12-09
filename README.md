# CARESet

**CARESet: Calibrated Adaptive Routing of Evidence for Longitudinal Diagnosis-Set Forecasting**

*Xiangmin Luo, Da Huang, Ningyi Zhang, Jie Gao, Yue Sun\*, and Tao Tan\**  
Intelligent Medical Computing Laboratory, Faculty of Applied Sciences, Macao Polytechnic University, Macao 999078, China.  
(\*Corresponding authors: Tao Tan, `taotanjs@gmail.com`; Yue Sun, `yuesun@mpu.edu.mo`)

---

This repository provides the self-contained reference implementation, frozen protocol configuration, baseline multimodal adapters, calibration/DCA/clustered-inference evaluation toolkit, and zero-data synthetic end-to-end verification suite for our *IEEE Transactions on Biomedical Engineering* submission.

## 1. Repository Layout & Manuscript Mapping

| File | Manuscript Section | Contents |
|---|---|---|
| `configs/careset_tbme_protocol.json` | §§III–IV | Frozen architecture, quantile levels `[0.15, 0.40, 0.70, 0.90]`, Hawkes scales `[7, 30, 365]` d, optimizer, early stopping, sparse `C=0.1`, fusion, and crosswalk settings |
| `careset/model.py` | §§III-C, III-D, III-F | Permutation-invariant `SetEncoder` (Eq. 1), causal 2-layer `SelectiveStateSpaceBlock`, low-rank multiscale Hawkes excitation (Eq. 2), active persistence (Eq. 3), orthogonal historical recurrence (Eq. 4), 13-source mass-aware evidence bank (Eq. 6), shared/candidate-specific router (Eqs. 7–8), centered bounded residual (Eq. 9), softplus arrival-time head, and training objective (Eq. 11) |
| `careset/sparse_memory.py` | §§III-E, III-F | Matched causal sparse feature extractor (reusing frozen `a_{m,1}` and `a_{m,4}` quantile anchors), One-vs-Rest `L2`-logistic branch (`C=0.1`), parameter-free 50/50 logit fusion (Eq. 10), validation scalar temperature scaling (`T_val`), and zero-retraining causal ICD-9→10 crosswalk bridge (`lambda_cw=0.05`) |
| `careset/data_protocol.py` | §§III-A, IV-A | Exact-minute eICU update grouping (`t_e < t_T`), discharge-to-discharge MIMIC-IV windows (`t_e <= t_T`), consecutive duplicate-set collapsing, training-only event-age quantile fitting (`1.05x` monotone floor), index-discharge-code withholding, and 15% hospital-capped epoch sampler |
| `careset/baselines_adapter.py` | §IV-A2 | Shared mean-pooled `SharedAuxiliaryContext` and `SameInputBaselineReadoutMixin` feeding identical causal multimodal inputs to published sequence, graph, and point-process comparators |
| `careset/evaluation.py` | §§IV-A3, IV-F, IV-G | Exact all-cell logistic slope/intercept and 10-bin ECE, paired cluster bootstrap 95% CIs, Rademacher wild cluster-*t* *p*-values, step-down Holm-Bonferroni adjustment, validation-recalibrated Noisy-OR chapter DCA, and progressive 13-source deletion faithfulness |
| `scripts/verify_synthetic_e2e.py` | All | Zero-data end-to-end verification script testing forward/backward passes, all structural invariants, sparse fusion, temperature scaling, crosswalk transfer, chapter DCA, and clustered inference (~5–10 s on CPU) |

## 2. Environment Setup

```bash
pip install -r requirements.txt
```

Tested with Python 3.10–3.11 and PyTorch 2.x. The Mamba-style selective state-space encoder is implemented in pure PyTorch without custom CUDA kernel compilation, so all modules run identically on CPU or GPU.

## 3. Quick End-to-End Verification (No Clinical Data Required)

```bash
python scripts/verify_synthetic_e2e.py
```

This script generates synthetic irregular multi-visit longitudinal EHR trajectories (3 auxiliary modalities × 4 quantile scales + 5 static covariates) and checks:
1. **Strict target blindness**: perturbing target diagnosis labels and arrival times produces `max |Delta| = 0.0` in neural outputs.
2. **Within-visit permutation invariance**: shuffling diagnosis codes inside every visit yields `max |Delta| < 1e-5`.
3. **Auxiliary padding invariance**: appending zero-masked auxiliary event slots yields `max |Delta| < 1e-5`.
4. **Structural orthogonality**: active persistence (Eq. 3) and historical diagonal recurrence (Eq. 4) have strictly disjoint support (`previous * historical_mask == 0`).
5. **Bounded multimodal residual**: `max |Delta z^mm| <= beta * B_max` (`B_max = 4.0`).
6. **End-to-end dual-branch pipeline**: neural training step (Eq. 11), sparse multi-scale `L2`-logistic branch (`C=0.1`), fixed 50/50 fusion (Eq. 10), validation temperature scaling (`T_val`), causal ICD-9→10 crosswalk (`lambda_cw=0.05`), validation-recalibrated Noisy-OR chapter DCA, progressive 13-source deletion faithfulness, and clustered bootstrap / wild cluster-*t* inference.

## 4. Clinical Data Access

No PhysioNet clinical records are included in this repository. Both eICU-CRD (v2.0) and MIMIC-IV (v3.1) are accessible to credentialed researchers via PhysioNet under standard data use agreements:
- eICU Collaborative Research Database: https://physionet.org/content/eicu-crd/
- MIMIC-IV: https://physionet.org/content/mimiciv/

Once raw tables are obtained under credentialed access, sequences are built following `careset/data_protocol.py` and `configs/careset_tbme_protocol.json` strictly on training-only vocabularies, scalers, and quantile anchors prior to training both branches across three random seeds.

## 5. License

Released under the [MIT License](LICENSE).
