"""Distribution-free matched-reference calibration and Wilks tolerance bounds (v4.1).

Implements finite-reference calibration for between-group spatial colocalization
contrasts under technical measurement mismatch:

  - ``wilks_tolerance_tail_count``: exact largest symmetric strict-tail order
    statistic ``k`` such that the conditional null rejection probability given a
    single realized null reference bank of size ``m`` satisfies
    ``Q_{1 - bank_error}(Beta(2k, m + 1 - 2k)) <= target_alpha`` (Wilks, 1941).
  - ``wilks_tolerance_cutoffs``: computes the strict lower/upper order-statistic
    thresholds ``S_(k)`` and ``S_(m + 1 - k)`` from a realized null reference bank.
  - ``evaluate_matched_reference``: scores observed group contrasts against an
    independent matched null reference bank using both ordinary plus-one empirical
    two-sided p-values and strict-tail Wilks confidence-bounded cutoffs.

Scope note:
  The finite-sample guarantees require that the reference scores and evaluated
  null scores are independent and identically distributed under the target
  measurement and analysis procedure. Reference misspecification (for example,
  substituting a Poisson reference bank for overdispersed Negative Binomial data)
  lies outside these assumptions.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
from scipy.stats import beta as beta_dist


@dataclass(frozen=True)
class WilksToleranceCutoff:
    """Two-sided distribution-free order-statistic tolerance boundary."""

    m_ref: int
    k_tail: int
    target_alpha: float
    bank_error: float
    marginal_size: float
    upper_conditional_size: float
    lower_cutoff: float
    upper_cutoff: float
    feasible: bool
    note: str


@dataclass(frozen=True)
class MatchedReferenceResult:
    """Comparison of ordinary empirical ranks and Wilks tolerance bounds."""

    m_ref: int
    n_obs: int
    p_lower: np.ndarray
    p_upper: np.ndarray
    p_two_sided: np.ndarray
    reject_rank_two_sided: np.ndarray
    reject_wilks_lower: np.ndarray
    reject_wilks_upper: np.ndarray
    reject_wilks_two_sided: np.ndarray
    cutoff: WilksToleranceCutoff


def wilks_tolerance_tail_count(
    m_ref: int,
    *,
    target_alpha: float = 0.05,
    bank_error: float = 0.025,
) -> int:
    """Return the largest symmetric strict-tail rank ``k`` meeting Wilks's bound.

    For continuous i.i.d. reference scores ``S_1, ..., S_m`` and a future i.i.d.
    null score ``S`` from the same distribution, the conditional rejection rate
    of the strict rule ``S < S_(k)`` or ``S > S_(m + 1 - k)`` follows
    ``Beta(2k, m + 1 - 2k)``. Choosing ``k`` such that the ``(1 - bank_error)``
    quantile does not exceed ``target_alpha`` ensures at least ``1 - bank_error``
    confidence (over the reference draw) that the conditional null rejection
    probability is at most ``target_alpha``. Ties are handled conservatively by
    strict inequality. Returns ``0`` (never reject) when no positive ``k`` qualifies.
    """
    if isinstance(m_ref, bool) or not isinstance(m_ref, (int, np.integer)) or int(m_ref) < 1:
        raise ValueError("m_ref must be a positive integer")
    m = int(m_ref)
    alpha = float(target_alpha)
    delta = float(bank_error)
    if not (math.isfinite(alpha) and 0.0 < alpha < 1.0):
        raise ValueError("target_alpha must lie strictly in (0, 1)")
    if not (math.isfinite(delta) and 0.0 < delta < 1.0):
        raise ValueError("bank_error must lie strictly in (0, 1)")

    ks = np.arange(1, (m + 1) // 2 + 1, dtype=np.int64)
    ks = ks[2 * ks < m + 1]
    if ks.size == 0:
        return 0
    quantiles = beta_dist.ppf(1.0 - delta, 2 * ks, m + 1 - 2 * ks)
    feasible = ks[quantiles <= alpha]
    return int(feasible[-1]) if feasible.size > 0 else 0


def wilks_tolerance_cutoffs(
    reference_scores: Sequence[float],
    *,
    target_alpha: float = 0.05,
    bank_error: float = 0.025,
) -> WilksToleranceCutoff:
    """Compute strict two-sided Wilks order-statistic cutoffs for a null bank."""
    ref = np.asarray(reference_scores, dtype=np.float64).ravel()
    if ref.size < 1 or not np.isfinite(ref).all():
        raise ValueError("reference_scores must be a nonempty sequence of finite numbers")
    m = int(ref.size)
    k = wilks_tolerance_tail_count(m, target_alpha=target_alpha, bank_error=bank_error)
    if k == 0:
        return WilksToleranceCutoff(
            m_ref=m,
            k_tail=0,
            target_alpha=float(target_alpha),
            bank_error=float(bank_error),
            marginal_size=0.0,
            upper_conditional_size=0.0,
            lower_cutoff=-math.inf,
            upper_cutoff=math.inf,
            feasible=False,
            note=(
                f"No symmetric strict-tail cutoff qualifies for m={m} at "
                f"target_alpha={target_alpha:.4g}, bank_error={bank_error:.4g}; rule never rejects."
            ),
        )
    ordered = np.sort(ref)
    lo = float(ordered[k - 1])
    hi = float(ordered[m - k])
    marginal = float(2 * k) / float(m + 1)
    upper_cond = float(beta_dist.ppf(1.0 - float(bank_error), 2 * k, m + 1 - 2 * k))
    return WilksToleranceCutoff(
        m_ref=m,
        k_tail=k,
        target_alpha=float(target_alpha),
        bank_error=float(bank_error),
        marginal_size=marginal,
        upper_conditional_size=upper_cond,
        lower_cutoff=lo,
        upper_cutoff=hi,
        feasible=True,
        note=(
            f"Wilks strict-tail cutoff m={m}, k={k} per tail: marginal size {marginal:.4f}, "
            f"{100.0 * (1.0 - float(bank_error)):.2f}% upper conditional size {upper_cond:.5f}, "
            f"strict cutoffs (< {lo:.6g} or > {hi:.6g})."
        ),
    )


def evaluate_matched_reference(
    observed_scores: Sequence[float],
    reference_scores: Sequence[float],
    *,
    target_alpha: float = 0.05,
    bank_error: float = 0.025,
) -> MatchedReferenceResult:
    """Evaluate observed contrasts against an independent matched null reference bank.

    Returns both:
      1. Ordinary inclusive plus-one empirical two-sided p-values
         ``p = min(1, 2 * min(p_L, p_U))`` with ``p_L = (1 + #{S_j <= S}) / (m + 1)``
         and ``p_U = (1 + #{S_j >= S}) / (m + 1)``.
      2. Strict-tail Wilks confidence-bounded rejections ``S < S_(k)`` or
         ``S > S_(m + 1 - k)`` accounting for finite-reference bank uncertainty.
    """
    obs = np.asarray(observed_scores, dtype=np.float64).ravel()
    ref = np.asarray(reference_scores, dtype=np.float64).ravel()
    if obs.size < 1 or not np.isfinite(obs).all():
        raise ValueError("observed_scores must be a nonempty sequence of finite numbers")
    if ref.size < 1 or not np.isfinite(ref).all():
        raise ValueError("reference_scores must be a nonempty sequence of finite numbers")

    m = int(ref.size)
    sorted_ref = np.sort(ref)
    # Count <= obs and >= obs in O((m + n) log m)
    le_counts = np.searchsorted(sorted_ref, obs, side="right")
    ge_counts = m - np.searchsorted(sorted_ref, obs, side="left")
    p_lower = (1.0 + le_counts) / float(m + 1)
    p_upper = (1.0 + ge_counts) / float(m + 1)
    p_two = np.minimum(1.0, 2.0 * np.minimum(p_lower, p_upper))
    reject_rank = p_two <= float(target_alpha)

    cutoff = wilks_tolerance_cutoffs(ref, target_alpha=target_alpha, bank_error=bank_error)
    if cutoff.feasible:
        rej_lo = obs < cutoff.lower_cutoff
        rej_hi = obs > cutoff.upper_cutoff
    else:
        rej_lo = np.zeros(obs.size, dtype=bool)
        rej_hi = np.zeros(obs.size, dtype=bool)

    return MatchedReferenceResult(
        m_ref=m,
        n_obs=int(obs.size),
        p_lower=p_lower,
        p_upper=p_upper,
        p_two_sided=p_two,
        reject_rank_two_sided=reject_rank,
        reject_wilks_lower=rej_lo,
        reject_wilks_upper=rej_hi,
        reject_wilks_two_sided=rej_lo | rej_hi,
        cutoff=cutoff,
    )
