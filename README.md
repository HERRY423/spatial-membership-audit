# `spatial-membership-audit` (v4.1.0)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![Protocol v4.0 Freeze](https://img.shields.io/badge/protocol--v4.0.0-preserved-1E8449.svg)](protocol/protocol_v4_default.json)

**Classifier-stability matching, pre-analytic diagnostic auditing, reference-bank calibration, and cluster-robust inference for spatial colocalization across imaging spatial transcriptomics platforms.**

`spatial-membership-audit` provides open-source standardization and auditing tools across imaging spatial transcriptomics (iST) instruments (10x Xenium, NanoString CosMx, Vizgen MERSCOPE, MERFISH+), gene panels, upstream resegmentation (`Proseg`), downstream spatial statistics (`Squidpy`, `spicyR`, `CRAWDAD`, `PANORAMIC`), and frozen cell-type classifiers (`SingleR`, `InSituType`, `CellTypist`). Historical frozen protocols `DEFAULT_PROTOCOL_V3` and `DEFAULT_PROTOCOL_V4` are preserved unmodified for exact historical replay.

---

## Key Capabilities in v4.1.0

| Module / Regime | Purpose | Primary Entry Points | Key Properties |
|---|---|---|---|
| **Resolved Non-Concordance Matching** | Cross-platform & cross-panel RNA agreement | `split_half_nonconcordance`, `build_split_half_curve`, `match_split_half_coverage` (`disagreement_metric="resolved_nonconcordance"`, `auto_onesided_on_clamp=True`) | Separates paired unresolved draws from resolved lineage agreement via $\tilde{\psi}(q) = 1 - \mathbb{P}(L_A = L_B > 0 \mid T > 0) = \mathbb{P}(D) + \mathbb{P}(M)$, ensuring $\tilde{\psi}(q) \to 1$ as $q \downarrow 0$ for finite positive counts (while noting that interior non-monotonicity can occur for specific classifiers before PAVA smoothing); auto-switches to one-sided `q0=1.0` on lower-bound clamping. |
| **Pre-Analytic Auditing & Common-$q$ Diagnostics** | Outcome-free diagnostics before scoring spatial endpoints | `compute_residual_disagreement`, `expected_half_empty_fraction`, `audit_colocalization_warnings`, `recommend_matching_strategy`, `select_assay_pair_arm` | Reports post-depth-matching $\Delta\tilde{\psi}$, both historical depth-matched (`direction_reversed`) and equal-retention (`direction_reversed_common_q`, default `q=0.75`) stability ordering flags, sparsity/dropout warnings, and the opt-in retrospective assay-pair candidate (`select_assay_pair_arm`) with explicit `report_both` abstention outside scope. |
| **Distribution-Free Matched-Reference Calibration** | Finite-reference error control under measurement mismatch | `wilks_tolerance_tail_count`, `wilks_tolerance_cutoffs`, `evaluate_matched_reference` | Computes both inclusive plus-one empirical two-sided p-values and Wilks order-statistic strict-tail cutoffs accounting for finite null reference-bank uncertainty (e.g., $k=6$ for $m=399$ ensuring $\ge 97.5\%$ confidence per bank that conditional null rejection is $\le 5\%$ under i.i.d. matched nulls). |
| **Fidelity-Preserving & Single-Specimen Arms** | Preserving biological contrast & orthogonal protein correspondence | `standardize_colocalization_anndata(..., mode="mitm")` and `mode="stability_weighted"` | Geometric-mean $1/\sqrt{d}$ empirical-Bayes MITM with low-depth guardrail (`mode="mitm"`); unthinned stability weighting `w_i = 1 - f_i` with closed-form $O(M)$ permutation moments (`mode="stability_weighted"`). |
| **Finite-Sample & Cluster-Robust Inference** | Fixed-graph randomization and patient/donor-block inference | `summarize_dua_draws`, `joint_perm_pairs_from_draws`, `cluster_sign_flip_test`, `holm_adjust`, `wild_cluster_bootstrap_interaction` | Zero-inclusive conditional ratio (Prop. 1), synchronized joint-permutation p-values (Prop. 2), exact/MC cluster sign-flip CIs, Holm FWER adjustment, and null-imposed Rademacher wild cluster bootstrap heterogeneity tests. |

Core runtime dependencies are strictly **NumPy** and **SciPy**; optional extras (`[io]`, `[scverse]`, `[validation]`) add `AnnData`/`Squidpy` and cohort analysis tooling.

---

## Quickstart

```python
from spatial_membership_audit import (
    DEFAULT_PROTOCOL_V4,
    audit_colocalization_warnings,
    build_split_half_curve,
    cluster_sign_flip_test,
    compute_residual_disagreement,
    evaluate_matched_reference,
    match_split_half_coverage,
    recommend_matching_strategy,
    select_assay_pair_arm,
    split_half_nonconcordance,
    standardize_colocalization_anndata,
    wilks_tolerance_cutoffs,
)

# 1. Decompose split-half non-concordance on native-positive cells
dec = split_half_nonconcordance(half1_labels, half2_labels, classifiable_mask=native_pos_mask)

# 2. Pre-analytic audit including equal-retention (common_q=0.75) ordering
resid = compute_residual_disagreement(
    curve_a, curve_b, q_depth_a, q_depth_b, medpos_a=s_a, medpos_b=s_b, common_q=0.75
)
warn = audit_colocalization_warnings(depth_ratio=min(s_a, s_b) / max(s_a, s_b), snr_proxy_fold=snr_fold)
rec = recommend_matching_strategy(
    endpoint="cross_assay_agreement",
    delta_psi_pp=resid.delta_psi_pp,
    direction_reversed=resid.direction_reversed,
    direction_reversed_common_q=resid.direction_reversed_common_q,
    use_common_q_flag=True,
    warnings=warn,
)

# 3. Opt-in retrospective assay-pair candidate (abstains with 'report_both' outside studied kits)
cand = select_assay_pair_arm("xenium_mt_377", "xenium_prime_5k", qc="pass")

# 4. Wilks finite-reference tolerance cutoffs for matched-null calibration
cal = evaluate_matched_reference(observed_contrasts, matched_null_bank, target_alpha=0.05, bank_error=0.025)

# 5. End-to-end scverse / AnnData standardization
res = standardize_colocalization_anndata(adata_a, adata_b, classifier_fn=my_classifier, mode="split_half")
```

### Running the Test Suite

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest tests -q
```

---

## Protocol Freeze History

- **v3.0.0 Pre-Fetch Freeze (`v3.0.0-protocol-freeze-20261125`):** Frozen prior to opening `Wang 2025 nTMA` (`protocol/protocol_v3_default.json`). Retained unmodified as historical baseline.
- **v4.0.0 Pre-Fetch Freeze (`protocol/protocol_v4_default.json`, `protocol/v4_protocol_freeze_receipt.json`):** Frozen prior to retrieving the external cohorts (`Duchini 2026` Xenium + COMET, `Eapen 2026` `M131T/M131N/M397T` Xenium + IMC, and `Cervilla 2026` *Genome Biology* 6-cancer Xenium/CosMx/XeniumMT/Xenium5K serial sections). Retained unmodified for historical replay.
- **v4.1.0 Manuscript Alignment Release:** Integrates equal-retention (`common_q=0.75`) stability ordering diagnostics, the opt-in `select_assay_pair_arm` candidate, and distribution-free Wilks tolerance-interval calibration (`reference_calibration.py`), aligns all docstrings and documentation with Proposition 3 (finite-count sparse limit and monotonicity counterexample) and the Cervilla C1/C2 empirical findings, and removes machine-specific paths from tests and tutorials.
