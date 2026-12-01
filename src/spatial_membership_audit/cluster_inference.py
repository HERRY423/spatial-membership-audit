"""Cluster-robust finite-sample inference for multi-core and multi-donor spatial benchmarks (v4.0).

Implements:
  - ``cluster_sign_flip_test``: exact (G <= 15) or seeded Monte Carlo (G > 15) two-sided
    patient/block sign-flip randomization test with test-inversion confidence interval
    (Canay, Romano & Shaikh, Econometrica 2017).
  - ``holm_adjust``: Holm sequentially rejective FWER adjustment (Holm 1979).
  - ``wild_cluster_bootstrap_interaction``: null-imposed Rademacher wild cluster bootstrap
    Wald test for heterogeneity across benchmark tracks with shared cluster weights
    (Cameron, Gelbach & Miller 2008; MacKinnon, Nielsen & Webb 2023).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class ClusterSignFlipResult:
    """Result of a two-sided cluster sign-flip test and inverted confidence interval."""

    estimate: float
    p_value: float
    ci_low: float
    ci_high: float
    n_units: int
    n_clusters: int
    effective_clusters: float
    exhaustive: bool
    n_draws: int
    min_two_sided_p: float
    alpha: float


@dataclass(frozen=True)
class WildClusterInteractionResult:
    """Result of a null-imposed Rademacher wild cluster bootstrap heterogeneity test."""

    wald_stat: float
    df: int
    p_value: float
    n_units: int
    n_clusters: int
    track_names: tuple[str, ...]
    track_means: dict[str, float]
    exhaustive: bool
    n_draws: int
    singular_draws: int


def holm_adjust(p_values: Sequence[float]) -> np.ndarray:
    """Holm step-down family-wise error rate adjustment."""
    p = np.asarray(p_values, dtype=np.float64)
    if p.ndim != 1 or p.size == 0:
        raise ValueError("p_values must be a nonempty 1D sequence")
    m = p.size
    order = np.argsort(p, kind="mergesort")
    ranked = p[order]
    adj_ranked = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for i in range(m):
        val = min(1.0, (m - i) * float(ranked[i]))
        running_max = max(running_max, val)
        adj_ranked[i] = running_max
    out = np.empty(m, dtype=np.float64)
    out[order] = adj_ranked
    return out


def _generate_sign_matrix(n_clusters: int, n_draws: int, seed: int, max_exact_g: int) -> tuple[np.ndarray, bool]:
    if n_clusters <= max_exact_g:
        total = 1 << n_clusters
        ints = np.arange(total, dtype=np.uint32)[:, None]
        bits = (ints >> np.arange(n_clusters, dtype=np.uint32)[None, :]) & 1
        signs = np.where(bits == 1, 1.0, -1.0)
        return signs, True
    rng = np.random.default_rng(int(seed))
    mc = rng.choice(np.array([-1.0, 1.0]), size=(int(n_draws), n_clusters))
    obs_row = np.ones((1, n_clusters), dtype=np.float64)
    return np.vstack([obs_row, mc]), False


def cluster_sign_flip_test(
    diffs: Sequence[float],
    clusters: Sequence,
    *,
    weights: Sequence[float] | None = None,
    n_draws: int = 49999,
    alpha: float = 0.05,
    seed: int = 0,
    max_exact_g: int = 15,
) -> ClusterSignFlipResult:
    """Two-sided cluster sign-flip test and inverted ``(1 - alpha)`` confidence interval.

    The estimand is the (weighted) unit-level mean ``mu = sum(w_i * d_i) / sum(w_i)``.
    All units in cluster ``g`` share one Rademacher sign flip, preserving arbitrary
    within-cluster dependence. When ``2 / 2^G > alpha`` (e.g., ``G <= 5`` at ``alpha=0.05``),
    the inverted confidence interval is transparently returned as ``(-inf, +inf)``.
    """
    d = np.asarray(diffs, dtype=np.float64)
    c = np.asarray(clusters, dtype=object)
    if d.ndim != 1 or c.ndim != 1 or d.size != c.size or d.size == 0:
        raise ValueError("diffs and clusters must be nonempty 1D sequences of equal length")
    if not np.isfinite(d).all():
        raise ValueError("diffs must contain only finite values")
    if weights is None:
        w = np.ones(d.size, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != d.shape or not np.isfinite(w).all() or np.any(w <= 0.0):
            raise ValueError("weights must be positive finite values matching diffs")

    uniq_clusters, inv = np.unique(c, return_inverse=True)
    g_count = int(uniq_clusters.size)
    total_w = float(w.sum())
    est = float(np.sum(w * d) / total_w)

    cluster_w = np.bincount(inv, weights=w, minlength=g_count).astype(np.float64)
    cluster_wd = np.bincount(inv, weights=w * d, minlength=g_count).astype(np.float64)
    eff_g = float((total_w ** 2) / np.sum(cluster_w ** 2))

    signs, exhaustive = _generate_sign_matrix(g_count, n_draws=n_draws, seed=seed, max_exact_g=max_exact_g)
    total_draws = int(signs.shape[0])
    min_p = 2.0 / float(1 << g_count) if exhaustive else 1.0 / float(total_draws)

    def _p_at(mu0: float) -> float:
        scores = cluster_wd - mu0 * cluster_w
        obs_stat = abs(float(scores.sum()))
        perm_stats = np.abs(signs @ scores)
        return float(np.mean(perm_stats >= obs_stat - 1e-12))

    p_val = _p_at(0.0)

    # Confidence interval via exact test inversion over mu0
    if min_p > float(alpha) + 1e-12:
        ci_low, ci_high = -math.inf, math.inf
    else:
        cluster_means = cluster_wd / cluster_w
        span = max(float(np.max(np.abs(cluster_means - est))), 1e-6)
        lo_bracket = est - 2.0 * span
        while _p_at(lo_bracket) > float(alpha) and abs(lo_bracket - est) < 1e6 * span:
            lo_bracket = est - 2.0 * (est - lo_bracket)
        hi_bracket = est + 2.0 * span
        while _p_at(hi_bracket) > float(alpha) and abs(hi_bracket - est) < 1e6 * span:
            hi_bracket = est + 2.0 * (hi_bracket - est)

        if _p_at(lo_bracket) > float(alpha):
            ci_low = -math.inf
        else:
            a_pt, b_pt = lo_bracket, est
            for _ in range(48):
                mid = 0.5 * (a_pt + b_pt)
                if _p_at(mid) > float(alpha):
                    b_pt = mid
                else:
                    a_pt = mid
            ci_low = b_pt

        if _p_at(hi_bracket) > float(alpha):
            ci_high = math.inf
        else:
            a_pt, b_pt = est, hi_bracket
            for _ in range(48):
                mid = 0.5 * (a_pt + b_pt)
                if _p_at(mid) > float(alpha):
                    a_pt = mid
                else:
                    b_pt = mid
            ci_high = a_pt

    return ClusterSignFlipResult(
        estimate=est,
        p_value=p_val,
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        n_units=int(d.size),
        n_clusters=g_count,
        effective_clusters=eff_g,
        exhaustive=exhaustive,
        n_draws=total_draws,
        min_two_sided_p=min_p,
        alpha=float(alpha),
    )


def wild_cluster_bootstrap_interaction(
    diffs: Sequence[float],
    track_labels: Sequence,
    clusters: Sequence,
    *,
    n_draws: int = 49999,
    seed: int = 0,
    max_exact_g: int = 13,
) -> WildClusterInteractionResult:
    """Null-imposed Rademacher wild cluster bootstrap Wald test for track heterogeneity.

    Tests ``H_0: mu_1 = mu_2 = ... = mu_K`` across ``K >= 2`` benchmark tracks while
    assigning identical Rademacher multipliers to shared clusters across tracks.
    """
    y = np.asarray(diffs, dtype=np.float64)
    tr = np.asarray([str(x) for x in track_labels], dtype=object)
    cl = np.asarray(clusters, dtype=object)
    if not (y.ndim == 1 and tr.shape == y.shape and cl.shape == y.shape) or y.size == 0:
        raise ValueError("diffs, track_labels, and clusters must be nonempty 1D sequences of equal length")
    if not np.isfinite(y).all():
        raise ValueError("diffs must be finite")

    tracks, tr_inv = np.unique(tr, return_inverse=True)
    k_tracks = int(tracks.size)
    if k_tracks < 2:
        raise ValueError("At least two distinct tracks are required for an interaction test")
    uniq_cl, cl_inv = np.unique(cl, return_inverse=True)
    g_count = int(uniq_cl.size)

    # Track unit counts and unrestricted OLS track means
    n_k = np.bincount(tr_inv, minlength=k_tracks).astype(np.float64)
    if np.any(n_k <= 0):
        raise ValueError("Every track must contain at least one unit")
    mu_hat = np.bincount(tr_inv, weights=y, minlength=k_tracks) / n_k

    # Null-imposed common mean and cluster-level score matrix S[g, k] = sum_{i in g,k} e_i
    mu_null = float(np.mean(y))
    e_unres = y - mu_hat[tr_inv]
    e_null = y - mu_null

    # Contrast matrix R of shape (K-1, K): track k - track 0
    r_mat = np.zeros((k_tracks - 1, k_tracks), dtype=np.float64)
    r_mat[:, 0] = -1.0
    for j in range(1, k_tracks):
        r_mat[j - 1, j] = 1.0

    def _wald_from_cluster_sums(cluster_y_sums: np.ndarray, cluster_n_mat: np.ndarray) -> float:
        means = cluster_y_sums.sum(axis=0) / n_k
        # Cluster score for unrestricted residuals: S_g,k = sum_{i in (g,k)} (y_i - means[k])
        scores = cluster_y_sums - cluster_n_mat * means[None, :]
        # CRVE covariance of means: diag(1/n_k) (S^T S) diag(1/n_k) * (G / (G-1))
        scale = float(g_count) / max(1.0, float(g_count - 1))
        meat = (scores.T @ scores) * scale
        cov_mu = meat / np.outer(n_k, n_k)
        v_con = r_mat @ cov_mu @ r_mat.T
        diff_vec = r_mat @ means
        try:
            sol = np.linalg.solve(v_con, diff_vec)
            stat = float(diff_vec @ sol)
            return stat if (math.isfinite(stat) and stat >= 0.0) else math.nan
        except np.linalg.LinAlgError:
            return math.nan

    # Precompute cluster x track counts and sums
    cluster_n = np.zeros((g_count, k_tracks), dtype=np.float64)
    cluster_y = np.zeros((g_count, k_tracks), dtype=np.float64)
    cluster_enull = np.zeros((g_count, k_tracks), dtype=np.float64)
    np.add.at(cluster_n, (cl_inv, tr_inv), 1.0)
    np.add.at(cluster_y, (cl_inv, tr_inv), y)
    np.add.at(cluster_enull, (cl_inv, tr_inv), e_null)

    obs_wald = _wald_from_cluster_sums(cluster_y, cluster_n)
    if not math.isfinite(obs_wald):
        raise ValueError("Observed cluster covariance matrix is singular")

    signs, exhaustive = _generate_sign_matrix(g_count, n_draws=n_draws, seed=seed, max_exact_g=max_exact_g)
    n_total = int(signs.shape[0])
    ge_count = 0
    singular = 0
    # Under H0, y*_i = mu_null + s_g * e_null_i => cluster_y*_gk = mu_null * n_gk + s_g * cluster_enull_gk
    base_y = mu_null * cluster_n
    for b in range(n_total):
        y_star = base_y + signs[b, :, None] * cluster_enull
        w_b = _wald_from_cluster_sums(y_star, cluster_n)
        if not math.isfinite(w_b):
            singular += 1
            ge_count += 1
        elif w_b >= obs_wald - 1e-12:
            ge_count += 1

    p_val = float(ge_count) / float(n_total)
    return WildClusterInteractionResult(
        wald_stat=obs_wald,
        df=k_tracks - 1,
        p_value=p_val,
        n_units=int(y.size),
        n_clusters=g_count,
        track_names=tuple(str(t) for t in tracks),
        track_means={str(t): float(m) for t, m in zip(tracks, mu_hat)},
        exhaustive=exhaustive,
        n_draws=n_total,
        singular_draws=singular,
    )
