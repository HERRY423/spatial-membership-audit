"""Conditional label instability and Poisson split-half coverage matching.

Cross-panel and cross-platform runs can suffer zero inflation where empty
(UNRESOLVED) cells cannot flip across thinned draws, biasing unconditional flip
rates downward. All coverage matching in this module conditions strictly on
classifiable cells while reporting ``unresolved_frac`` explicitly.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


_VALID_PAIRINGS = ("both", "onesided")


@dataclass(frozen=True)
class ConditionalInstability:
    n_cells: int
    n_draws: int
    n_classifiable: int
    unresolved_frac: float
    cond_flip_rate: float
    cond_pair_disagreement: float
    uncond_flip_rate: float
    uncond_pair_disagreement: float
    effective_stability: float
    per_cell_flip: np.ndarray
    per_cell_pair_dis: np.ndarray
    note: str


@dataclass(frozen=True)
class SplitHalfDecomposition:
    """Exact decomposition of split-half non-concordance into dropout and lineage ambiguity.

    On cells with positive native shared-panel counts (``classifiable_mask``):
      - ``dropout_rate`` ``delta(q) = P(at least one half is UNRESOLVED)``
      - ``resolved_disagreement`` ``psi_res(q) = P(Z_1 != Z_2 | both resolved)``
      - ``nonconcordance`` ``psi_tilde(q) = 1 - P(Z_1 == Z_2 != UNRESOLVED)``
        ``= delta(q) + (1 - delta(q)) * psi_res(q)``
      - ``raw_disagreement`` ``psi_raw(q) = P(Z_1 != Z_2)`` (legacy v3.0 metric
        that counts ``UNRESOLVED == UNRESOLVED`` as agreement)
    """

    nonconcordance: float
    dropout_rate: float
    resolved_disagreement: float
    raw_disagreement: float
    both_unresolved_rate: float
    unresolved_frac: float
    n_classifiable: int


@dataclass(frozen=True)
class SplitHalfCurve:
    q_vals: np.ndarray
    psi_vals: np.ndarray
    raw_psi_vals: np.ndarray
    unresolved_frac: float
    monotone_enforced: bool
    metric: str = "raw_disagreement"
    dropout_vals: np.ndarray | None = None
    resolved_disagreement_vals: np.ndarray | None = None
    curve_inverted: bool = False


@dataclass(frozen=True)
class CoverageMatchResult:
    q_a: float
    q_b: float
    target_psi: float
    psi_a_at_ref: float
    psi_b_at_ref: float
    effective_ratio: float
    noisier_side: str
    pairing: str
    q0: float
    unresolved_frac_a: float
    unresolved_frac_b: float
    clamped: bool
    note: str
    metric: str = "raw_disagreement"
    fallback_to_onesided: bool = False


@dataclass(frozen=True)
class ResidualDisagreementResult:
    """Pre-outcome residual classifier non-concordance after depth matching and at common q."""

    delta_psi_pp: float
    signed_psi_a_minus_b_pp: float
    psi_a_at_depth: float
    psi_b_at_depth: float
    q_depth_a: float
    q_depth_b: float
    in_grid_a: bool
    in_grid_b: bool
    dropout_a_at_depth: float
    dropout_b_at_depth: float
    direction_reversed: bool
    exceeds_threshold: bool
    threshold_pp: float
    metric: str
    note: str
    common_q: float = 0.75
    psi_a_at_common_q: float = math.nan
    psi_b_at_common_q: float = math.nan
    signed_psi_a_minus_b_common_q_pp: float = math.nan
    direction_reversed_common_q: bool = False


def _readonly(arr: np.ndarray) -> np.ndarray:
    out = np.array(arr, copy=True)
    out.setflags(write=False)
    return out


def _resolve_classifiable_mask(n_cells: int, base_labels=None, *, classifiable_mask=None, unresolved_label=None) -> np.ndarray:
    if classifiable_mask is not None:
        mask = np.asarray(classifiable_mask, dtype=bool)
        if mask.shape != (n_cells,):
            raise ValueError(f"classifiable_mask must have shape ({n_cells},)")
    else:
        mask = np.ones(n_cells, dtype=bool)
    if base_labels is not None and unresolved_label is not None:
        mask = mask & (np.asarray(base_labels) != unresolved_label)
    return mask


def conditional_instability_metrics(
    base_labels,
    draw_labels,
    *,
    classifiable_mask=None,
    unresolved_label=None,
) -> ConditionalInstability:
    """Measure label flip rate and unbiased pairwise disagreement across draws.

    Conditioning on ``classifiable_mask`` and excluding ``unresolved_label``
    prevents zero-count cells (which trivially remain UNRESOLVED) from
    diluting cross-run instability estimates.
    """
    base = np.asarray(base_labels)
    draws = np.asarray(draw_labels)
    if base.ndim != 1 or base.shape[0] < 1:
        raise ValueError("base_labels must be a nonempty 1D array")
    n_cells = base.shape[0]
    if draws.ndim != 2 or draws.shape[0] < 1 or draws.shape[1] != n_cells:
        raise ValueError(f"draw_labels must have shape (B, {n_cells}) with B >= 1")
    b_draws = draws.shape[0]

    mask = _resolve_classifiable_mask(
        n_cells, base, classifiable_mask=classifiable_mask, unresolved_label=unresolved_label
    )
    n_classifiable = int(mask.sum())
    unresolved_frac = float(1.0 - n_classifiable / n_cells)

    stacked = np.vstack([base[None, :], draws])
    _, inv = np.unique(stacked, return_inverse=True)
    inv = inv.reshape(b_draws + 1, n_cells)
    base_codes = inv[0]
    draw_codes = inv[1:]
    n_codes = int(inv.max()) + 1

    per_cell_flip = (draw_codes != base_codes[None, :]).mean(axis=0, dtype=np.float64)
    if b_draws >= 2:
        cmat = np.zeros((n_codes, n_cells), dtype=np.int64)
        for code in range(n_codes):
            cmat[code] = (draw_codes == code).sum(axis=0)
        same_pairs = np.sum(cmat * (cmat - 1), axis=0, dtype=np.float64)
        per_cell_pair_dis = 1.0 - same_pairs / float(b_draws * (b_draws - 1))
    else:
        per_cell_pair_dis = np.full(n_cells, np.nan, dtype=np.float64)

    uncond_flip = float(per_cell_flip.mean())
    uncond_pair = float(per_cell_pair_dis.mean()) if b_draws >= 2 else math.nan
    if n_classifiable > 0:
        cond_flip = float(per_cell_flip[mask].mean())
        cond_pair = float(per_cell_pair_dis[mask].mean()) if b_draws >= 2 else math.nan
        eff_stab = 1.0 - cond_flip
    else:
        cond_flip = math.nan
        cond_pair = math.nan
        eff_stab = math.nan

    return ConditionalInstability(
        n_cells=n_cells,
        n_draws=b_draws,
        n_classifiable=n_classifiable,
        unresolved_frac=unresolved_frac,
        cond_flip_rate=cond_flip,
        cond_pair_disagreement=cond_pair,
        uncond_flip_rate=uncond_flip,
        uncond_pair_disagreement=uncond_pair,
        effective_stability=eff_stab,
        per_cell_flip=_readonly(per_cell_flip),
        per_cell_pair_dis=_readonly(per_cell_pair_dis),
        note=(
            "Conditional instability excludes unclassifiable/zero cells from the denominator "
            "and reports unresolved_frac separately."
        ),
    )


def split_half_disagreement(
    half_a_labels,
    half_b_labels,
    *,
    classifiable_mask=None,
    unresolved_label=None,
) -> tuple[float, float, int]:
    """Compute conditional disagreement ``P(hat{Z}(Y_1) != hat{Z}(Y_2) | classifiable)``.

    Accepts ``(N,)`` or ``(R, N)`` label arrays for independent paired Poisson
    split-half replicates at total retention ``q``. Pass ``classifiable_mask``
    for the baseline positive-count cells (``total > 0`` at native depth). If
    only ``unresolved_label`` is supplied, cells that are ``unresolved_label`` in
    every split-half observation are excluded from the conditional denominator.
    Returns ``(cond_psi, unresolved_frac, n_classifiable)``.
    """
    a = np.asarray(half_a_labels)
    b = np.asarray(half_b_labels)
    if a.ndim == 1:
        a = a[None, :]
        b = b[None, :]
    if a.ndim != 2 or b.shape != a.shape or a.shape[1] < 1 or a.shape[0] < 1:
        raise ValueError("half_a_labels and half_b_labels must share shape (N,) or (R, N) with N >= 1, R >= 1")
    n_cells = a.shape[1]

    if classifiable_mask is not None:
        mask = np.asarray(classifiable_mask, dtype=bool)
        if mask.shape != (n_cells,):
            raise ValueError(f"classifiable_mask must have shape ({n_cells},)")
    elif unresolved_label is not None:
        mask = np.any((a != unresolved_label) | (b != unresolved_label), axis=0)
    else:
        mask = np.ones(n_cells, dtype=bool)

    n_classifiable = int(mask.sum())
    unresolved_frac = float(1.0 - n_classifiable / n_cells)
    if n_classifiable == 0:
        return math.nan, unresolved_frac, 0

    disagree = a[:, mask] != b[:, mask]
    return float(disagree.mean(dtype=np.float64)), unresolved_frac, n_classifiable


def split_half_nonconcordance(
    half_a_labels,
    half_b_labels,
    *,
    classifiable_mask=None,
    unresolved_label="UNRESOLVED",
) -> SplitHalfDecomposition:
    """Decompose split-half classification failure into dropout and lineage ambiguity.

    Resolved non-concordance counts a pair as concordant when both halves
    return the same resolved label. Raw disagreement also counts a pair of
    unresolved labels as agreement. Their difference is the dual-unresolved rate.

        psi_tilde(q) = 1 - P(Z_1 == Z_2 != UNRESOLVED | classifiable)
                     = delta(q) + (1 - delta(q)) * psi_res(q),

    where ``delta(q) = P(at least one half is UNRESOLVED | classifiable)`` and
    ``psi_res(q) = P(Z_1 != Z_2 | both resolved, classifiable)``.
    When no pair is jointly resolved, the conditional disagreement is undefined
    and its contribution to non-concordance is zero. For finite positive native
    counts with empty halves always unresolved, both dropout and non-concordance
    approach one as retention tends to zero. Interior values depend on the classifier.
    """
    a = np.asarray(half_a_labels)
    b = np.asarray(half_b_labels)
    if a.ndim == 1:
        a = a[None, :]
        b = b[None, :]
    if a.ndim != 2 or b.shape != a.shape or a.shape[1] < 1 or a.shape[0] < 1:
        raise ValueError("half_a_labels and half_b_labels must share shape (N,) or (R, N) with N >= 1, R >= 1")
    n_cells = a.shape[1]

    if classifiable_mask is not None:
        mask = np.asarray(classifiable_mask, dtype=bool)
        if mask.shape != (n_cells,):
            raise ValueError(f"classifiable_mask must have shape ({n_cells},)")
    else:
        mask = np.ones(n_cells, dtype=bool)

    n_classifiable = int(mask.sum())
    unresolved_frac = float(1.0 - n_classifiable / n_cells)
    if n_classifiable == 0:
        return SplitHalfDecomposition(
            nonconcordance=math.nan,
            dropout_rate=math.nan,
            resolved_disagreement=math.nan,
            raw_disagreement=math.nan,
            both_unresolved_rate=math.nan,
            unresolved_frac=unresolved_frac,
            n_classifiable=0,
        )

    am = a[:, mask]
    bm = b[:, mask]
    if unresolved_label is None:
        a_res = np.ones_like(am, dtype=bool)
        b_res = np.ones_like(bm, dtype=bool)
    else:
        a_res = am != unresolved_label
        b_res = bm != unresolved_label

    both_res = a_res & b_res
    both_unres = (~a_res) & (~b_res)
    concordant_resolved = both_res & (am == bm)

    nonconcordance = float(1.0 - concordant_resolved.mean(dtype=np.float64))
    dropout_rate = float(1.0 - both_res.mean(dtype=np.float64))
    both_unresolved_rate = float(both_unres.mean(dtype=np.float64))
    raw_disagreement = float((am != bm).mean(dtype=np.float64))
    n_both_res = int(both_res.sum())
    if n_both_res > 0:
        resolved_disagreement = float((am[both_res] != bm[both_res]).mean(dtype=np.float64))
    else:
        resolved_disagreement = math.nan

    return SplitHalfDecomposition(
        nonconcordance=nonconcordance,
        dropout_rate=dropout_rate,
        resolved_disagreement=resolved_disagreement,
        raw_disagreement=raw_disagreement,
        both_unresolved_rate=both_unresolved_rate,
        unresolved_frac=unresolved_frac,
        n_classifiable=n_classifiable,
    )


def _pava_nonincreasing(values: np.ndarray) -> np.ndarray:
    """Pool Adjacent Violators Algorithm enforcing monotone non-increasing sequence."""
    blocks: list[list[float]] = []
    for v in values:
        blocks.append([float(v), 1.0])
        while len(blocks) >= 2:
            prev_mean = blocks[-2][0] / blocks[-2][1]
            curr_mean = blocks[-1][0] / blocks[-1][1]
            if prev_mean < curr_mean:
                blocks[-2][0] += blocks[-1][0]
                blocks[-2][1] += blocks[-1][1]
                blocks.pop()
            else:
                break
    out = np.empty(len(values), dtype=np.float64)
    idx = 0
    for total, count in blocks:
        cnt = int(count)
        out[idx:idx + cnt] = total / count
        idx += cnt
    return out


def build_split_half_curve(
    q_vals,
    psi_vals,
    *,
    unresolved_frac: float = 0.0,
    enforce_monotone: bool = True,
    metric: str = "raw_disagreement",
    dropout_vals=None,
    resolved_disagreement_vals=None,
) -> SplitHalfCurve:
    """Construct a validated conditional split-half instability curve ``psi(q)``."""
    q = np.asarray(q_vals, dtype=np.float64)
    psi = np.asarray(psi_vals, dtype=np.float64)
    if q.ndim != 1 or psi.ndim != 1 or q.shape != psi.shape or q.size < 2:
        raise ValueError("q_vals and psi_vals must be aligned 1D arrays of length >= 2")
    if not np.isfinite(q).all() or np.any(q <= 0.0) or np.any(q > 1.0):
        raise ValueError("q_vals must be finite and lie in (0, 1]")
    if len(np.unique(q)) != len(q):
        raise ValueError("q_vals must be strictly distinct")
    if not np.isfinite(psi).all() or np.any(psi < 0.0) or np.any(psi > 1.0):
        raise ValueError("psi_vals must be finite probabilities in [0, 1]")
    ufrac = float(unresolved_frac)
    if not math.isfinite(ufrac) or not 0.0 <= ufrac <= 1.0:
        raise ValueError("unresolved_frac must lie in [0, 1]")

    order = np.argsort(q)
    q_sorted = q[order]
    psi_raw = psi[order]
    psi_mono = np.clip(_pava_nonincreasing(psi_raw), 0.0, 1.0) if enforce_monotone else psi_raw.copy()

    do_sorted = None
    if dropout_vals is not None:
        do_arr = np.asarray(dropout_vals, dtype=np.float64)
        if do_arr.shape != q.shape:
            raise ValueError("dropout_vals must match q_vals shape")
        do_sorted = _readonly(do_arr[order])

    res_sorted = None
    if resolved_disagreement_vals is not None:
        res_arr = np.asarray(resolved_disagreement_vals, dtype=np.float64)
        if res_arr.shape != q.shape:
            raise ValueError("resolved_disagreement_vals must match q_vals shape")
        res_sorted = _readonly(res_arr[order])

    # Flag endpoint inversion where the lowest retention has lower raw instability than the highest
    curve_inverted = bool(psi_raw[0] < psi_raw[-1] - 1e-6)

    return SplitHalfCurve(
        q_vals=_readonly(q_sorted),
        psi_vals=_readonly(psi_mono),
        raw_psi_vals=_readonly(psi_raw),
        unresolved_frac=ufrac,
        monotone_enforced=bool(enforce_monotone),
        metric=str(metric),
        dropout_vals=do_sorted,
        resolved_disagreement_vals=res_sorted,
        curve_inverted=curve_inverted,
    )


def _eval_curve(curve: SplitHalfCurve, q: float) -> float:
    return float(np.interp(math.log(q), np.log(curve.q_vals), curve.psi_vals))


def eval_split_half_curve(curve: SplitHalfCurve, q: float) -> tuple[float, bool]:
    """Evaluate ``curve`` at retention ``q`` via log-q interpolation and report grid support."""
    qf = float(q)
    if not math.isfinite(qf) or not 0.0 < qf <= 1.0:
        raise ValueError("retention probability q must lie in (0, 1]")
    in_grid = bool(float(curve.q_vals[0]) - 1e-12 <= qf <= float(curve.q_vals[-1]) + 1e-12)
    return _eval_curve(curve, qf), in_grid


def compute_residual_disagreement(
    curve_a: SplitHalfCurve,
    curve_b: SplitHalfCurve,
    q_depth_a: float,
    q_depth_b: float,
    *,
    threshold_pp: float = 5.0,
    medpos_a: float | None = None,
    medpos_b: float | None = None,
    common_q: float = 0.75,
) -> ResidualDisagreementResult:
    """Compute pre-outcome residual non-concordance ``Delta psi`` and stability ordering.

    Evaluates two ordering diagnostics prior to spatial scoring:
      - ``direction_reversed`` (historical v4.0 flag): True when the assay with higher
        median shared-panel transcript count exhibits higher resolved non-concordance
        at its own depth-matched retention rate than the count-poorer assay at its rate.
        Because the two assays are evaluated at unequal retentions, same-platform panel
        comparisons (e.g., Xenium Multi-Tissue vs Xenium Prime 5K) can trigger this flag
        even when the count-richer assay is more stable at equal retention.
      - ``direction_reversed_common_q`` (v4.1 diagnostic): evaluates both assays at the
        same retention ``common_q`` (default ``0.75``) on their PAVA-fitted curves. Both
        flags measure classifier stability ordering rather than isolating per-molecule SNR
        from tissue composition or probe coverage.
    """
    psi_a, in_a = eval_split_half_curve(curve_a, q_depth_a)
    psi_b, in_b = eval_split_half_curve(curve_b, q_depth_b)
    signed_pp = 100.0 * (psi_a - psi_b)
    delta_pp = abs(signed_pp)

    cq = float(common_q)
    psi_a_cq, _ = eval_split_half_curve(curve_a, cq)
    psi_b_cq, _ = eval_split_half_curve(curve_b, cq)
    signed_cq_pp = 100.0 * (psi_a_cq - psi_b_cq)

    do_a = (
        float(np.interp(math.log(float(q_depth_a)), np.log(curve_a.q_vals), curve_a.dropout_vals))
        if curve_a.dropout_vals is not None
        else math.nan
    )
    do_b = (
        float(np.interp(math.log(float(q_depth_b)), np.log(curve_b.q_vals), curve_b.dropout_vals))
        if curve_b.dropout_vals is not None
        else math.nan
    )

    direction_reversed = False
    direction_reversed_cq = False
    if medpos_a is not None and medpos_b is not None:
        sa, sb = float(medpos_a), float(medpos_b)
        if sa > sb * (1.0 + 1e-6):
            if psi_a > psi_b + 1e-6:
                direction_reversed = True
            if psi_a_cq > psi_b_cq + 1e-6:
                direction_reversed_cq = True
        elif sb > sa * (1.0 + 1e-6):
            if psi_b > psi_a + 1e-6:
                direction_reversed = True
            if psi_b_cq > psi_a_cq + 1e-6:
                direction_reversed_cq = True
    else:
        q_ref = max(float(q_depth_a), float(q_depth_b))
        if float(q_depth_a) < float(q_depth_b) - 1e-6:
            if _eval_curve(curve_a, q_ref) > _eval_curve(curve_b, q_ref) + 1e-6:
                direction_reversed = True
            if psi_a_cq > psi_b_cq + 1e-6:
                direction_reversed_cq = True
        elif float(q_depth_b) < float(q_depth_a) - 1e-6:
            if _eval_curve(curve_b, q_ref) > _eval_curve(curve_a, q_ref) + 1e-6:
                direction_reversed = True
            if psi_b_cq > psi_a_cq + 1e-6:
                direction_reversed_cq = True

    metric_label = curve_a.metric if curve_a.metric == curve_b.metric else f"{curve_a.metric}|{curve_b.metric}"
    exceeds = bool(delta_pp >= float(threshold_pp))
    note = (
        f"Residual non-concordance ({metric_label}): Delta_psi={delta_pp:.2f} pp "
        f"(psi_A={psi_a:.4f} @ q={q_depth_a:.4f}, psi_B={psi_b:.4f} @ q={q_depth_b:.4f}; "
        f"common q={cq:.2f}: psi_A={psi_a_cq:.4f}, psi_B={psi_b_cq:.4f}), "
        f"direction_reversed={direction_reversed}, direction_reversed_common_q={direction_reversed_cq}, "
        f"exceeds_{threshold_pp:.1f}pp={exceeds}."
    )
    return ResidualDisagreementResult(
        delta_psi_pp=float(delta_pp),
        signed_psi_a_minus_b_pp=float(signed_pp),
        psi_a_at_depth=float(psi_a),
        psi_b_at_depth=float(psi_b),
        q_depth_a=float(q_depth_a),
        q_depth_b=float(q_depth_b),
        in_grid_a=in_a,
        in_grid_b=in_b,
        dropout_a_at_depth=float(do_a),
        dropout_b_at_depth=float(do_b),
        direction_reversed=direction_reversed,
        exceeds_threshold=exceeds,
        threshold_pp=float(threshold_pp),
        metric=metric_label,
        note=note,
        common_q=cq,
        psi_a_at_common_q=float(psi_a_cq),
        psi_b_at_common_q=float(psi_b_cq),
        signed_psi_a_minus_b_common_q_pp=float(signed_cq_pp),
        direction_reversed_common_q=direction_reversed_cq,
    )


def _solve_q_for_psi(curve: SplitHalfCurve, target_psi: float, q_upper: float, min_q: float) -> tuple[float, bool]:
    q_lo = max(min_q, float(curve.q_vals[0]))
    q_hi = min(q_upper, float(curve.q_vals[-1]), 1.0)
    psi_at_lo = _eval_curve(curve, q_lo)
    psi_at_hi = _eval_curve(curve, q_hi)

    if target_psi > psi_at_lo + 1e-14:
        return float(q_lo), True
    if target_psi < psi_at_hi - 1e-14:
        return float(q_hi), True

    # Restrict monotone grid to [q_lo, q_hi] and interpolate in (log q, psi)
    qs = curve.q_vals
    ps = curve.psi_vals
    inside = (qs > q_lo) & (qs < q_hi)
    q_pts = np.concatenate([[q_lo], qs[inside], [q_hi]])
    p_pts = np.concatenate([[psi_at_lo], ps[inside], [psi_at_hi]])

    for i in range(len(q_pts) - 1):
        hi_p, lo_p = p_pts[i], p_pts[i + 1]
        if lo_p <= target_psi <= hi_p:
            if abs(hi_p - lo_p) <= 1e-14:
                log_q = 0.5 * (math.log(float(q_pts[i])) + math.log(float(q_pts[i + 1])))
            else:
                frac = (hi_p - target_psi) / (hi_p - lo_p)
                log_q = math.log(float(q_pts[i])) + frac * (math.log(float(q_pts[i + 1])) - math.log(float(q_pts[i])))
            q_sol = math.exp(log_q)
            clamped = q_sol < min_q
            return float(min(q_hi, max(q_lo, q_sol))), clamped
    return float(q_lo), True


def match_split_half_coverage(
    curve_a: SplitHalfCurve,
    curve_b: SplitHalfCurve,
    *,
    q0: float = 0.75,
    pairing: str = "both",
    min_q: float = 0.05,
    auto_onesided_on_clamp: bool = False,
) -> CoverageMatchResult:
    """Match conditional split-half classifier instability across two runs.

    Evaluates conditional split-half disagreement ``psi_k(q_ref)`` at
    ``q_ref = 1.0`` (``pairing='onesided'``) or ``q_ref = q0`` (``pairing='both'``),
    retains ``q_ref`` on the noisier run, and solves ``psi_clean(q*) = psi_noisy(q_ref)``
    on the cleaner run. Preserves exact exchange symmetry between A and B.
    When ``auto_onesided_on_clamp=True`` and ``pairing='both'`` hits the grid floor,
    automatically checks ``pairing='onesided'`` (``q_ref=1.0``) and switches if it avoids
    clamping or achieves closer target alignment.
    """
    if not isinstance(curve_a, SplitHalfCurve) or not isinstance(curve_b, SplitHalfCurve):
        raise ValueError("curve_a and curve_b must be SplitHalfCurve instances")
    if pairing not in _VALID_PAIRINGS:
        raise ValueError(f"pairing must be one of {_VALID_PAIRINGS}")
    q0_f = float(q0)
    min_q_f = float(min_q)
    if not math.isfinite(q0_f) or not 0.0 < q0_f <= 1.0:
        raise ValueError("q0 must be in (0, 1]")
    if not math.isfinite(min_q_f) or not 0.0 < min_q_f <= 1.0:
        raise ValueError("min_q must be in (0, 1]")

    q_ref = 1.0 if pairing == "onesided" else q0_f
    psi_a = _eval_curve(curve_a, q_ref)
    psi_b = _eval_curve(curve_b, q_ref)

    if psi_a > psi_b + 1e-14:
        noisier = "A"
        target_psi = psi_a
        q_a = q_ref
        q_b, clamped = _solve_q_for_psi(curve_b, target_psi, q_upper=q_ref, min_q=min_q_f)
    elif psi_b > psi_a + 1e-14:
        noisier = "B"
        target_psi = psi_b
        q_b = q_ref
        q_a, clamped = _solve_q_for_psi(curve_a, target_psi, q_upper=q_ref, min_q=min_q_f)
    else:
        noisier = "TIED"
        target_psi = 0.5 * (psi_a + psi_b)
        q_a = q_ref
        q_b = q_ref
        clamped = False

    if auto_onesided_on_clamp and clamped and pairing == "both":
        alt = match_split_half_coverage(
            curve_a,
            curve_b,
            q0=q0_f,
            pairing="onesided",
            min_q=min_q_f,
            auto_onesided_on_clamp=False,
        )
        if not alt.clamped or abs(_eval_curve(curve_a, alt.q_a) - _eval_curve(curve_b, alt.q_b)) < abs(_eval_curve(curve_a, q_a) - _eval_curve(curve_b, q_b)) - 1e-12:
            return CoverageMatchResult(
                q_a=alt.q_a,
                q_b=alt.q_b,
                target_psi=alt.target_psi,
                psi_a_at_ref=alt.psi_a_at_ref,
                psi_b_at_ref=alt.psi_b_at_ref,
                effective_ratio=alt.effective_ratio,
                noisier_side=alt.noisier_side,
                pairing="onesided",
                q0=q0_f,
                unresolved_frac_a=alt.unresolved_frac_a,
                unresolved_frac_b=alt.unresolved_frac_b,
                clamped=alt.clamped,
                note=f"Auto-switched from clamped two-sided (q0={q0_f:.4f}) to one-sided: {alt.note}",
                metric=alt.metric,
                fallback_to_onesided=True,
            )

    metric_label = curve_a.metric if curve_a.metric == curve_b.metric else f"{curve_a.metric}|{curve_b.metric}"
    eff_ratio = min(q_a, q_b) / max(q_a, q_b)
    note = (
        f"Conditional split-half coverage matching ({pairing}, metric={metric_label}, q_ref={q_ref:.4f}): "
        f"psi_A={psi_a:.4f}, psi_B={psi_b:.4f} -> noisier={noisier}, "
        f"q_a={q_a:.4f}, q_b={q_b:.4f}, clamped={clamped}."
    )
    return CoverageMatchResult(
        q_a=float(q_a),
        q_b=float(q_b),
        target_psi=float(target_psi),
        psi_a_at_ref=float(psi_a),
        psi_b_at_ref=float(psi_b),
        effective_ratio=float(eff_ratio),
        noisier_side=noisier,
        pairing=pairing,
        q0=q0_f,
        unresolved_frac_a=curve_a.unresolved_frac,
        unresolved_frac_b=curve_b.unresolved_frac,
        clamped=bool(clamped),
        note=note,
        metric=metric_label,
        fallback_to_onesided=False,
    )
