"""Pre-analytic quality warnings, diagnostic strategy selection, and assay-pair candidate (v4.1).

Implements the outcome-free pre-analytic audit workflow:
  - Expected half-empty probability ``2*(1 - q/2)^D - (1 - q)^D`` over positive-count cells.
  - Joint severe-depth + SNR-asymmetry warning (preventing standalone negative-control fold
    asymmetry from blocking moderate-depth cross-platform comparisons).
  - Transparent operational recommendations separating within-specimen biological mapping,
    moderate-gap fidelity-preserving MITM, and cross-assay RNA agreement endpoints.
  - Opt-in retrospective assay-pair candidate (``select_assay_pair_arm``) restricted to the
    three studied tumor serial-section kit combinations, with explicit ``report_both``
    abstention outside scope pending independent external validation.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np


_VALID_ENDPOINTS = ("within_specimen", "cross_assay_fidelity", "cross_assay_agreement")

_ASSAY_PAIR_TARGET = "serial_tumor_rna_neighborhood_mae"
_STUDIED_ASSAY_PAIR_RULES: dict[frozenset[str], str] = {
    frozenset(("xenium_mt_377", "cosmx_universal_1k")): "split_2s",
    frozenset(("xenium_prime_5k", "cosmx_6k")): "split_2s",
    frozenset(("xenium_mt_377", "xenium_prime_5k")): "depth",
}


@dataclass(frozen=True)
class AssayPairCandidateResult:
    """Pre-outcome recommendation from the opt-in retrospective assay-pair candidate."""

    assay_a: str
    assay_b: str
    target: str
    qc: str
    candidate_arm: str
    reason: str
    report_both_arms: bool = True
    retrospective_only: bool = True


def select_assay_pair_arm(
    assay_a: str,
    assay_b: str,
    *,
    target: str = _ASSAY_PAIR_TARGET,
    qc: str = "pass",
) -> AssayPairCandidateResult:
    """Select an opt-in primary arm for the three studied serial-tumor assay kit pairs.

    This candidate rule was derived retrospectively after inspecting the Cervilla
    C1/C2 and archived SPATCH serial-section comparisons and awaits independent
    external-source validation. It abstains (``candidate_arm='report_both'``) for
    unstudied assay pairs, other endpoints/targets, or failed/unknown pre-outcome QC.
    Both fixed arms (depth matching and two-sided split-half) should always be
    reported alongside the candidate choice.
    """
    a_norm = str(assay_a).strip().lower()
    b_norm = str(assay_b).strip().lower()
    t_norm = str(target).strip().lower()
    qc_norm = str(qc).strip().lower()
    if qc_norm not in ("pass", "fail", "unknown"):
        raise ValueError("qc must be one of 'pass', 'fail', 'unknown'")
    if qc_norm != "pass":
        return AssayPairCandidateResult(
            assay_a=a_norm,
            assay_b=b_norm,
            target=t_norm,
            qc=qc_norm,
            candidate_arm="report_both",
            reason="pre_outcome_qc_failed_or_unknown",
        )
    if t_norm != _ASSAY_PAIR_TARGET:
        return AssayPairCandidateResult(
            assay_a=a_norm,
            assay_b=b_norm,
            target=t_norm,
            qc=qc_norm,
            candidate_arm="report_both",
            reason="endpoint_or_design_out_of_scope",
        )
    pair = frozenset((a_norm, b_norm))
    if pair not in _STUDIED_ASSAY_PAIR_RULES:
        return AssayPairCandidateResult(
            assay_a=a_norm,
            assay_b=b_norm,
            target=t_norm,
            qc=qc_norm,
            candidate_arm="report_both",
            reason="assay_pair_out_of_scope",
        )
    return AssayPairCandidateResult(
        assay_a=a_norm,
        assay_b=b_norm,
        target=t_norm,
        qc=qc_norm,
        candidate_arm=_STUDIED_ASSAY_PAIR_RULES[pair],
        reason="retrospective_assay_pair_candidate",
    )


@dataclass(frozen=True)
class QualityWarningReport:
    """Outcome-free pre-analytic diagnostic warning summary."""

    depth_ratio: float
    snr_proxy_fold: float | None
    max_half_empty_fraction: float | None
    max_dropout_rate: float | None
    severe_depth_imbalance: bool
    elevated_snr_asymmetry: bool
    joint_depth_and_snr_warning: bool
    dropout_warning: bool
    curve_inversion_warning: bool
    depth_rate_outside_grid: bool
    boundary_clamped: bool
    any_blocking_warning: bool
    active_warnings: tuple[str, ...]
    note: str


@dataclass(frozen=True)
class MatchingRecommendation:
    """Operational recommendation from the v4.0 pre-analytic decision workflow."""

    endpoint: str
    action: str
    primary_method: str
    secondary_method: str | None
    delta_psi_pp: float | None
    direction_reversed: bool
    warnings: QualityWarningReport | None
    rationale: str


def expected_half_empty_fraction(cell_totals, q: float) -> float:
    """Exact expected fraction of positive-count cells with at least one empty count half.

    Under disjoint multinomial splitting with total retention ``q`` (``q/2`` per half),
    a cell with ``D > 0`` observed shared-panel transcripts has at least one empty half
    with exact probability ``2 * (1 - q/2)^D - (1 - q)^D``.
    """
    qf = float(q)
    if not math.isfinite(qf) or not 0.0 < qf <= 1.0:
        raise ValueError("retention probability q must lie in (0, 1]")
    tot = np.asarray(cell_totals, dtype=np.float64).ravel()
    pos = tot[np.isfinite(tot) & (tot > 0.0)]
    if pos.size == 0:
        return math.nan
    p_empty = 2.0 * np.power(1.0 - 0.5 * qf, pos) - np.power(1.0 - qf, pos)
    return float(np.clip(p_empty, 0.0, 1.0).mean())


def audit_colocalization_warnings(
    *,
    depth_ratio: float,
    snr_proxy_fold: float | None = None,
    max_half_empty_fraction: float | None = None,
    max_dropout_rate: float | None = None,
    curve_inverted: bool = False,
    depth_rate_outside_grid: bool = False,
    boundary_clamped: bool = False,
    depth_ratio_threshold: float = 0.15,
    snr_proxy_threshold: float = 3.0,
    dropout_threshold: float = 0.50,
) -> QualityWarningReport:
    """Evaluate pre-analytic quality warnings before inspecting spatial outcomes.

    Key design invariant (v4.0):
      Elevated negative-control SNR asymmetry (``snr_proxy_fold >= 3.0``) at *moderate*
      depth (``depth_ratio > 0.15``) is the exact operating regime where classifier-aware
      split-half matching outperforms simple depth matching; it is therefore recorded as
      informational ``elevated_snr_asymmetry`` and only becomes a blocking failure warning
      jointly with severe depth imbalance (``depth_ratio <= 0.15``).
    """
    dr = float(depth_ratio)
    if not math.isfinite(dr) or dr <= 0.0:
        raise ValueError("depth_ratio must be a positive finite number")
    if dr > 1.0:
        dr = 1.0 / dr

    snr_val = None if (snr_proxy_fold is None or not math.isfinite(float(snr_proxy_fold))) else float(snr_proxy_fold)
    if snr_val is not None and snr_val < 1.0 and snr_val > 0.0:
        snr_val = 1.0 / snr_val

    he_val = None if (max_half_empty_fraction is None or not math.isfinite(float(max_half_empty_fraction))) else float(max_half_empty_fraction)
    do_val = None if (max_dropout_rate is None or not math.isfinite(float(max_dropout_rate))) else float(max_dropout_rate)

    severe_depth = bool(dr <= float(depth_ratio_threshold))
    elevated_snr = bool(snr_val is not None and snr_val >= float(snr_proxy_threshold))
    joint_warn = bool(severe_depth and elevated_snr)

    eff_dropout = max(
        v for v in (he_val, do_val) if v is not None
    ) if (he_val is not None or do_val is not None) else None
    dropout_warn = bool(eff_dropout is not None and eff_dropout >= float(dropout_threshold))

    active: list[str] = []
    if joint_warn:
        active.append("joint_severe_depth_and_snr")
    elif severe_depth:
        active.append("severe_depth_imbalance")
    if dropout_warn:
        active.append("high_half_dropout")
    if bool(curve_inverted):
        active.append("raw_curve_inversion")
    if bool(depth_rate_outside_grid):
        active.append("depth_rate_outside_grid")
    if bool(boundary_clamped):
        active.append("split_half_boundary_clamped")

    # Blocking warnings halt automatic selection and require support review.
    # Standalone boundary clamping routes to one-sided fallback first before blocking.
    any_blocking = bool(
        joint_warn
        or severe_depth
        or dropout_warn
        or bool(curve_inverted)
        or bool(depth_rate_outside_grid)
    )

    note = (
        f"depth_ratio={dr:.3f}, snr_fold={snr_val if snr_val is not None else 'NA'}, "
        f"max_dropout={eff_dropout if eff_dropout is not None else 'NA'}, "
        f"blocking={any_blocking}, active={active}."
    )
    return QualityWarningReport(
        depth_ratio=dr,
        snr_proxy_fold=snr_val,
        max_half_empty_fraction=he_val,
        max_dropout_rate=do_val,
        severe_depth_imbalance=severe_depth,
        elevated_snr_asymmetry=elevated_snr,
        joint_depth_and_snr_warning=joint_warn,
        dropout_warning=dropout_warn,
        curve_inversion_warning=bool(curve_inverted),
        depth_rate_outside_grid=bool(depth_rate_outside_grid),
        boundary_clamped=bool(boundary_clamped),
        any_blocking_warning=any_blocking,
        active_warnings=tuple(active),
        note=note,
    )


def recommend_matching_strategy(
    *,
    endpoint: str = "cross_assay_agreement",
    delta_psi_pp: float | None = None,
    direction_reversed: bool = False,
    direction_reversed_common_q: bool | None = None,
    use_common_q_flag: bool = False,
    warnings: QualityWarningReport | None = None,
    onesided_unclamped: bool = False,
    delta_psi_threshold_pp: float = 5.0,
) -> MatchingRecommendation:
    """Execute the pre-analytic diagnostic workflow for spatial colocalization.

    By default (``use_common_q_flag=False``), reproduces the frozen v4.0 rule
    using ``direction_reversed`` (evaluated at unequal depth-matched retentions)
    and ``delta_psi_pp >= delta_psi_threshold_pp``. Setting
    ``use_common_q_flag=True`` substitutes ``direction_reversed_common_q``
    (evaluated at equal retention ``q = 0.75``) to avoid unequal-retention
    ordering reversals observed in same-platform panel comparisons. For studied
    serial-section tumor kit pairs, see ``select_assay_pair_arm`` for the
    exploratory assay-pair candidate.
    """
    if endpoint not in _VALID_ENDPOINTS:
        raise ValueError(f"endpoint must be one of {_VALID_ENDPOINTS}")

    if endpoint == "within_specimen":
        return MatchingRecommendation(
            endpoint=endpoint,
            action="retain_native_and_stability_weight",
            primary_method="native_rna",
            secondary_method="stability_weighted_w1",
            delta_psi_pp=delta_psi_pp,
            direction_reversed=False,
            warnings=warnings,
            rationale=(
                "Within-specimen architecture and protein correspondence should anchor on native RNA, "
                "using unthinned stability weighting (w_i = 1 - f_i) to downweight capture-unstable boundary cells."
            ),
        )

    if endpoint == "cross_assay_fidelity":
        if warnings is not None and warnings.any_blocking_warning:
            return MatchingRecommendation(
                endpoint=endpoint,
                action="review_diagnostic_support",
                primary_method="depth_only_2s",
                secondary_method="mitm_with_guardrail",
                delta_psi_pp=delta_psi_pp,
                direction_reversed=bool(direction_reversed),
                warnings=warnings,
                rationale=(
                    "Blocking sparsity or severe depth-SNR warning active; upward MITM extrapolation "
                    "is unsafe and falls back to rarefaction with explicit diagnostic review."
                ),
            )
        return MatchingRecommendation(
            endpoint=endpoint,
            action="use_mitm_with_guardrail",
            primary_method="mitm_geom_eb_guardrail",
            secondary_method="split_half_2s",
            delta_psi_pp=delta_psi_pp,
            direction_reversed=bool(direction_reversed),
            warnings=warnings,
            rationale=(
                "Moderate depth gap without severe sparsity: geometric-mean MITM balances cross-assay "
                "comparability while preserving deep-side contrast and orthogonal protein fidelity."
            ),
        )

    # endpoint == "cross_assay_agreement"
    if warnings is not None and warnings.any_blocking_warning:
        return MatchingRecommendation(
            endpoint=endpoint,
            action="review_diagnostic_support",
            primary_method="inspect_both_arms",
            secondary_method="depth_only_2s",
            delta_psi_pp=delta_psi_pp,
            direction_reversed=bool(direction_reversed),
            warnings=warnings,
            rationale=(
                f"Blocking pre-analytic warning(s) fired ({', '.join(warnings.active_warnings)}); "
                "inspect resolved non-concordance curves, dropout rates, and evaluable coverage before choosing an arm."
            ),
        )

    if warnings is not None and warnings.boundary_clamped:
        if onesided_unclamped:
            return MatchingRecommendation(
                endpoint=endpoint,
                action="switch_to_onesided_split_half",
                primary_method="split_half_1s",
                secondary_method="depth_only_2s",
                delta_psi_pp=delta_psi_pp,
                direction_reversed=bool(direction_reversed),
                warnings=warnings,
                rationale=(
                    "Two-sided split-half (q0=0.75) clamped at the grid floor; one-sided anchoring (q0=1.00) "
                    "avoids premature clamping while preserving deep-side power."
                ),
            )
        return MatchingRecommendation(
            endpoint=endpoint,
            action="review_diagnostic_support",
            primary_method="inspect_both_arms",
            secondary_method="split_half_1s",
            delta_psi_pp=delta_psi_pp,
            direction_reversed=bool(direction_reversed),
            warnings=warnings,
            rationale=(
                "Split-half matching clamped at the lower grid boundary; evaluate one-sided split-half "
                "and depth-only arms jointly on common evaluable units."
            ),
        )

    active_dir_flag = (
        bool(direction_reversed_common_q)
        if (use_common_q_flag and direction_reversed_common_q is not None)
        else bool(direction_reversed)
    )
    if active_dir_flag:
        flag_basis = "common-retention (q=0.75)" if (use_common_q_flag and direction_reversed_common_q is not None) else "depth-matched"
        return MatchingRecommendation(
            endpoint=endpoint,
            action="prefer_split_half_direction_reversed",
            primary_method="split_half_2s",
            secondary_method="depth_only_2s",
            delta_psi_pp=delta_psi_pp,
            direction_reversed=True,
            warnings=warnings,
            rationale=(
                f"Stability ordering flag triggered under {flag_basis} comparison: the assay with higher "
                "median transcript count exhibits higher split-half resolved non-concordance. "
                "Report both arms and inspect common-retention ordering alongside assay-kit pairing."
            ),
        )

    if delta_psi_pp is not None and math.isfinite(float(delta_psi_pp)) and float(delta_psi_pp) >= float(delta_psi_threshold_pp):
        return MatchingRecommendation(
            endpoint=endpoint,
            action="compare_both_prefer_split_half",
            primary_method="split_half_2s",
            secondary_method="depth_only_2s",
            delta_psi_pp=float(delta_psi_pp),
            direction_reversed=False,
            warnings=warnings,
            rationale=(
                f"Substantial residual non-concordance gap (delta_psi={float(delta_psi_pp):.2f} pp >= "
                f"{float(delta_psi_threshold_pp):.1f} pp) after depth matching; estimate both arms on common units "
                "and prefer split-half when RNA gain is stable with acceptable coverage and signal retention."
            ),
        )

    return MatchingRecommendation(
        endpoint=endpoint,
        action="use_depth_only_prespecified",
        primary_method="depth_only_2s",
        secondary_method="split_half_2s",
        delta_psi_pp=delta_psi_pp,
        direction_reversed=False,
        warnings=warnings,
        rationale=(
            "Small residual classifier non-concordance after depth matching; depth-only matching is "
            "the prespecified low-variance comparator."
        ),
    )
