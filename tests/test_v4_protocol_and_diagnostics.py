"""Unit tests for v4.0 resolved non-concordance, pre-analytic diagnostics, and cluster inference."""
from __future__ import annotations

import math
import unittest
import numpy as np

from spatial_membership_audit import (
    DEFAULT_PROTOCOL_V4,
    __version__,
    audit_colocalization_warnings,
    build_split_half_curve,
    cluster_sign_flip_test,
    compute_residual_disagreement,
    expected_half_empty_fraction,
    get_default_protocol_v4,
    holm_adjust,
    match_split_half_coverage,
    recommend_matching_strategy,
    split_half_nonconcordance,
    wild_cluster_bootstrap_interaction,
)


class TestV4ResolvedNonconcordanceAndDiagnostics(unittest.TestCase):
    def test_exact_decomposition_identity_and_sparse_monotonicity(self):
        # Mix of: both resolved & agree, both resolved & disagree, one unresolved, both unresolved
        a = np.array(["Epi", "Epi", "Epi", "UNRESOLVED", "UNRESOLVED", "T"])
        b = np.array(["Epi", "T",   "UNRESOLVED", "Mye", "UNRESOLVED", "T"])
        dec = split_half_nonconcordance(a, b, unresolved_label="UNRESOLVED")
        # Concordant resolved: indices 0, 5 -> 2/6; nonconcordance = 4/6
        self.assertAlmostEqual(dec.nonconcordance, 4.0 / 6.0, places=12)
        # Dropout (at least one unresolved): indices 2, 3, 4 -> 3/6
        self.assertAlmostEqual(dec.dropout_rate, 3.0 / 6.0, places=12)
        # Both unresolved: index 4 -> 1/6
        self.assertAlmostEqual(dec.both_unresolved_rate, 1.0 / 6.0, places=12)
        # Resolved disagreement given both resolved (indices 0, 1, 5): 1/3
        self.assertAlmostEqual(dec.resolved_disagreement, 1.0 / 3.0, places=12)
        # Exact identity: psi_tilde = delta + (1 - delta) * psi_res
        rhs = dec.dropout_rate + (1.0 - dec.dropout_rate) * dec.resolved_disagreement
        self.assertAlmostEqual(dec.nonconcordance, rhs, places=12)
        # Legacy raw disagreement misses index 4 (UNRESOLVED == UNRESOLVED counted as agreement) -> 3/6
        self.assertAlmostEqual(dec.raw_disagreement, 3.0 / 6.0, places=12)
        self.assertGreater(dec.nonconcordance, dec.raw_disagreement)

        # Synthetic sparse cohort (median=4) where legacy raw disagreement inverts downward at low q
        rng = np.random.default_rng(2026)
        n = 4000
        # 2-gene binary lineage counts with low depth (~4 total counts/cell)
        true_cls = rng.integers(0, 2, size=n)
        lam = np.where(true_cls[:, None] == np.array([[0, 1]]), 3.2, 0.8)
        counts = rng.poisson(lam)
        pos_mask = counts.sum(axis=1) > 0
        q_grid = np.array([0.10, 0.25, 0.50, 0.75, 1.00])
        raw_vals, tilde_vals, do_vals = [], [], []
        for qv in q_grid:
            th = rng.binomial(counts, qv)
            h1 = rng.binomial(th, 0.5)
            h2 = th - h1
            lab1 = np.where(h1.sum(axis=1) == 0, "UNRESOLVED", np.where(h1[:, 0] >= h1[:, 1], "A", "B"))
            lab2 = np.where(h2.sum(axis=1) == 0, "UNRESOLVED", np.where(h2[:, 0] >= h2[:, 1], "A", "B"))
            d = split_half_nonconcordance(lab1, lab2, classifiable_mask=pos_mask, unresolved_label="UNRESOLVED")
            raw_vals.append(d.raw_disagreement)
            tilde_vals.append(d.nonconcordance)
            do_vals.append(d.dropout_rate)

        c_raw = build_split_half_curve(q_grid, raw_vals, metric="raw_disagreement")
        c_tilde = build_split_half_curve(q_grid, tilde_vals, metric="resolved_nonconcordance", dropout_vals=do_vals)
        # Raw curve drops at q=0.10 because both halves go empty -> inverted!
        self.assertTrue(c_raw.curve_inverted)
        # Resolved non-concordance rises monotonically as q decreases -> never inverted!
        self.assertFalse(c_tilde.curve_inverted)
        self.assertGreater(c_tilde.raw_psi_vals[0], c_tilde.raw_psi_vals[-1])

    def test_direction_reversal_and_auto_onesided_on_clamp(self):
        q_grid = np.array([0.10, 0.25, 0.50, 0.75, 1.00])
        # Mimic SPATCH COAD: Assay B (CosMx) has higher median count (100 vs 68) so depth matching
        # thins B (q_depth_b = 0.51, q_depth_a = 0.75), yet Assay B is MUCH noisier than A!
        c_xenium = build_split_half_curve(q_grid, [0.55, 0.42, 0.33, 0.28, 0.24], metric="resolved_nonconcordance")
        c_cosmx = build_split_half_curve(q_grid, [0.80, 0.66, 0.53, 0.48, 0.44], metric="resolved_nonconcordance")
        resid = compute_residual_disagreement(
            c_xenium, c_cosmx, q_depth_a=0.75, q_depth_b=0.51, medpos_a=68.0, medpos_b=100.0
        )
        self.assertTrue(resid.direction_reversed)
        self.assertGreater(resid.delta_psi_pp, 20.0)
        self.assertTrue(resid.exceeds_threshold)

        # Auto-onesided fallback when two-sided matching clamps at grid floor
        c_very_noisy = build_split_half_curve(q_grid, [0.88, 0.78, 0.68, 0.60, 0.50], metric="resolved_nonconcordance")
        c_clean = build_split_half_curve(q_grid, [0.54, 0.40, 0.28, 0.20, 0.15], metric="resolved_nonconcordance")
        cm_2s = match_split_half_coverage(c_very_noisy, c_clean, q0=0.75, pairing="both", min_q=0.10, auto_onesided_on_clamp=False)
        self.assertTrue(cm_2s.clamped)
        cm_auto = match_split_half_coverage(c_very_noisy, c_clean, q0=0.75, pairing="both", min_q=0.10, auto_onesided_on_clamp=True)
        self.assertTrue(cm_auto.fallback_to_onesided)
        self.assertFalse(cm_auto.clamped)
        self.assertEqual(cm_auto.pairing, "onesided")
        self.assertAlmostEqual(cm_auto.q_a, 1.0, places=12)

    def test_pre_analytic_warnings_trackA_not_blocked_and_nA_blocked(self):
        # Track A: depth_ratio=0.50, snr_proxy=41.29, half_empty=0.098 -> MUST NOT block!
        w_trackA = audit_colocalization_warnings(
            depth_ratio=0.50, snr_proxy_fold=41.29, max_half_empty_fraction=0.098
        )
        self.assertTrue(w_trackA.elevated_snr_asymmetry)
        self.assertFalse(w_trackA.severe_depth_imbalance)
        self.assertFalse(w_trackA.joint_depth_and_snr_warning)
        self.assertFalse(w_trackA.any_blocking_warning)
        rec_A = recommend_matching_strategy(
            endpoint="cross_assay_agreement", delta_psi_pp=12.67, warnings=w_trackA
        )
        self.assertEqual(rec_A.action, "compare_both_prefer_split_half")
        self.assertEqual(rec_A.primary_method, "split_half_2s")

        # Wang N-A: depth_ratio=0.130, snr_proxy=38.34, half_empty=0.528 -> MUST block!
        w_nA = audit_colocalization_warnings(
            depth_ratio=0.130, snr_proxy_fold=38.34, max_half_empty_fraction=0.528
        )
        self.assertTrue(w_nA.joint_depth_and_snr_warning)
        self.assertTrue(w_nA.dropout_warning)
        self.assertTrue(w_nA.any_blocking_warning)
        rec_nA = recommend_matching_strategy(
            endpoint="cross_assay_agreement", delta_psi_pp=15.0, warnings=w_nA
        )
        self.assertEqual(rec_nA.action, "review_diagnostic_support")

        # Expected half-empty fraction exact check: for D=1, 2*(1 - q/2) - (1 - q) = 1.0
        self.assertAlmostEqual(expected_half_empty_fraction([1, 1, 1, 0], q=0.75), 1.0, places=12)
        # For D=2, q=1.0: 2*(0.5)^2 - 0 = 0.5
        self.assertAlmostEqual(expected_half_empty_fraction([2, 2], q=1.0), 0.5, places=12)

        # Within-specimen and fidelity endpoints
        rec_within = recommend_matching_strategy(endpoint="within_specimen")
        self.assertEqual(rec_within.primary_method, "native_rna")
        self.assertEqual(rec_within.secondary_method, "stability_weighted_w1")
        rec_fid = recommend_matching_strategy(endpoint="cross_assay_fidelity", warnings=w_trackA)
        self.assertEqual(rec_fid.primary_method, "mitm_geom_eb_guardrail")

    def test_cluster_sign_flip_holm_and_wild_cluster_interaction(self):
        # Exact SPATCH 3-donor boundary: all positive -> p = 2/8 = 0.25, CI = (-inf, +inf)
        res3 = cluster_sign_flip_test([0.3528, 0.0558, 0.2729], ["OV", "HCC", "COAD"])
        self.assertTrue(res3.exhaustive)
        self.assertAlmostEqual(res3.p_value, 0.25, places=12)
        self.assertEqual(res3.ci_low, -math.inf)
        self.assertEqual(res3.ci_high, math.inf)

        # 10 clusters with consistent positive effect -> exact p = 2/1024, finite positive CI
        diffs10 = np.repeat(np.linspace(0.05, 0.14, 10), 4)
        cl10 = np.repeat([f"P{i}" for i in range(10)], 4)
        res10 = cluster_sign_flip_test(diffs10, cl10)
        self.assertTrue(res10.exhaustive)
        self.assertAlmostEqual(res10.p_value, 2.0 / 1024.0, places=12)
        self.assertGreater(res10.ci_low, 0.0)
        self.assertLess(res10.ci_low, res10.estimate)
        self.assertGreater(res10.ci_high, res10.estimate)

        # Holm adjustment
        adj = holm_adjust([0.00002, 0.0935, 0.7709])
        np.testing.assert_allclose(adj, [0.00006, 0.1870, 0.7709], atol=1e-6)

        # Wild cluster bootstrap heterogeneity across 3 tracks with shared clusters
        rng = np.random.default_rng(7)
        clusters = np.tile(np.arange(12), 3)
        tracks = np.repeat(["A", "B", "C"], 12)
        y_het = np.concatenate([
            0.12 + rng.normal(0, 0.015, 12),
            0.005 + rng.normal(0, 0.015, 12),
            0.001 + rng.normal(0, 0.015, 12),
        ])
        w_het = wild_cluster_bootstrap_interaction(y_het, tracks, clusters, seed=1)
        self.assertTrue(w_het.exhaustive)
        self.assertEqual(w_het.df, 2)
        self.assertLess(w_het.p_value, 0.01)

        y_null = rng.normal(0.02, 0.03, 36)
        w_null = wild_cluster_bootstrap_interaction(y_null, tracks, clusters, seed=2)
        self.assertGreater(w_null.p_value, 0.10)

    def test_v4_protocol_definition(self):
        self.assertEqual(__version__, "4.1.0")
        p4 = DEFAULT_PROTOCOL_V4
        self.assertEqual(p4["protocol_version"], "4.0.0")
        self.assertEqual(p4["primary_cross_platform"]["disagreement_metric"], "resolved_nonconcordance")
        self.assertTrue(p4["primary_cross_platform"]["auto_onesided_on_clamp"])
        self.assertAlmostEqual(p4["pre_analytic_audit"]["delta_psi_pilot_cut_pp"], 5.0)
        self.assertAlmostEqual(p4["pre_analytic_audit"]["joint_depth_ratio_max"], 0.15)
        self.assertAlmostEqual(p4["pre_analytic_audit"]["joint_snr_fold_min"], 3.0)
        self.assertEqual(get_default_protocol_v4()["protocol_version"], "4.0.0")


if __name__ == "__main__":
    unittest.main()
