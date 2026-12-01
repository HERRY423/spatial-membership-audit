"""Unit tests for v4.1.0 common-q diagnostics, assay-pair candidate, Prop 3 counterexample, and Wilks calibration."""
from __future__ import annotations

import itertools
import math
import unittest

import numpy as np

from spatial_membership_audit import (
    __version__,
    build_split_half_curve,
    compute_residual_disagreement,
    evaluate_matched_reference,
    recommend_matching_strategy,
    select_assay_pair_arm,
    split_half_nonconcordance,
    wilks_tolerance_cutoffs,
    wilks_tolerance_tail_count,
)


class TestV41Upgrades(unittest.TestCase):
    def test_version_and_prop3_three_transcript_counterexample(self):
        self.assertEqual(__version__, "4.1.0")
        # Exact enumeration over all 3^3 = 27 assignments of 3 transcripts to (A, B, discarded)
        # Classifier: 0 -> UNRESOLVED, 1 -> A, >=2 -> B
        def classify(cnt: int) -> str:
            if cnt == 0:
                return "UNRESOLVED"
            return "A" if cnt == 1 else "B"

        for q, expected in [(0.0, 1.0), (2.0 / 3.0, 7.0 / 9.0), (1.0, 1.0)]:
            probs = (0.5 * q, 0.5 * q, 1.0 - q)
            exact_psi = 0.0
            for assign in itertools.product((0, 1, 2), repeat=3):
                p = probs[assign[0]] * probs[assign[1]] * probs[assign[2]]
                la = classify(assign.count(0))
                lb = classify(assign.count(1))
                concordant = (la != "UNRESOLVED") and (la == lb)
                if not concordant:
                    exact_psi += p
            self.assertAlmostEqual(exact_psi, expected, places=12)

        # Direct check against split_half_nonconcordance on the 27 unweighted assignments (q = 2/3 -> uniform 1/3 each)
        half_a, half_b = [], []
        for assign in itertools.product((0, 1, 2), repeat=3):
            half_a.append(classify(assign.count(0)))
            half_b.append(classify(assign.count(1)))
        dec = split_half_nonconcordance(half_a, half_b, unresolved_label="UNRESOLVED")
        self.assertAlmostEqual(dec.nonconcordance, 7.0 / 9.0, places=12)
        # d_3(2/3) = 2*(2/3)^3 - (1/3)^3 = 15/27 = 5/9
        self.assertAlmostEqual(dec.dropout_rate, 15.0 / 27.0, places=12)
        self.assertAlmostEqual(dec.both_unresolved_rate, 1.0 / 27.0, places=12)
        self.assertAlmostEqual(dec.nonconcordance - dec.raw_disagreement, dec.both_unresolved_rate, places=12)

    def test_common_q_ordering_fixes_unequal_retention_reversal(self):
        q_grid = np.array([0.10, 0.25, 0.50, 0.75, 1.00])
        # Mimic Cervilla C2: Assay B (Xenium 5K) has much higher median depth (med=200 vs 50)
        # AND is strictly more stable at equal q=0.75 (0.20 vs 0.30), yet after heavy depth
        # thinning (q_depth_b = 0.1875 vs q_depth_a = 0.75) psi_B(0.1875) > psi_A(0.75)!
        c_mt = build_split_half_curve(q_grid, [0.65, 0.48, 0.36, 0.30, 0.26], metric="resolved_nonconcordance")
        c_5k = build_split_half_curve(q_grid, [0.58, 0.34, 0.24, 0.20, 0.16], metric="resolved_nonconcordance")
        resid = compute_residual_disagreement(
            c_mt, c_5k, q_depth_a=0.75, q_depth_b=0.1875, medpos_a=50.0, medpos_b=200.0, common_q=0.75
        )
        # Unequal-retention depth-matched flag triggers falsely
        self.assertTrue(resid.direction_reversed)
        # Equal-retention common-q flag stays False (count-richer 5K is strictly more stable at q=0.75)
        self.assertFalse(resid.direction_reversed_common_q)
        self.assertAlmostEqual(resid.psi_a_at_common_q, 0.30, places=12)
        self.assertAlmostEqual(resid.psi_b_at_common_q, 0.20, places=12)
        self.assertAlmostEqual(resid.signed_psi_a_minus_b_common_q_pp, 10.0, places=12)

        # Compare historical vs common-q recommendation with small residual gap
        rec_hist = recommend_matching_strategy(
            endpoint="cross_assay_agreement",
            delta_psi_pp=3.0,
            direction_reversed=resid.direction_reversed,
            direction_reversed_common_q=resid.direction_reversed_common_q,
            use_common_q_flag=False,
        )
        rec_cq = recommend_matching_strategy(
            endpoint="cross_assay_agreement",
            delta_psi_pp=3.0,
            direction_reversed=resid.direction_reversed,
            direction_reversed_common_q=resid.direction_reversed_common_q,
            use_common_q_flag=True,
        )
        self.assertEqual(rec_hist.primary_method, "split_half_2s")
        self.assertEqual(rec_cq.primary_method, "depth_only_2s")

    def test_select_assay_pair_arm_and_abstention(self):
        r1 = select_assay_pair_arm("xenium_mt_377", "cosmx_universal_1k", qc="pass")
        self.assertEqual(r1.candidate_arm, "split_2s")
        # Order invariance
        r1_rev = select_assay_pair_arm("cosmx_universal_1k", "xenium_mt_377", qc="pass")
        self.assertEqual(r1_rev.candidate_arm, "split_2s")
        r2 = select_assay_pair_arm("xenium_prime_5k", "cosmx_6k", qc="pass")
        self.assertEqual(r2.candidate_arm, "split_2s")
        r3 = select_assay_pair_arm("xenium_mt_377", "xenium_prime_5k", qc="pass")
        self.assertEqual(r3.candidate_arm, "depth")
        # Abstentions
        self.assertEqual(select_assay_pair_arm("xenium_mt_377", "merscope_500", qc="pass").candidate_arm, "report_both")
        self.assertEqual(select_assay_pair_arm("xenium_mt_377", "cosmx_universal_1k", qc="fail").candidate_arm, "report_both")
        self.assertEqual(select_assay_pair_arm("xenium_mt_377", "cosmx_universal_1k", qc="unknown").candidate_arm, "report_both")
        self.assertEqual(
            select_assay_pair_arm("xenium_mt_377", "cosmx_universal_1k", target="protein_correspondence", qc="pass").candidate_arm,
            "report_both",
        )

    def test_wilks_tolerance_and_matched_reference(self):
        # Exact paper result: m = 399, target = 0.05, bank_error = 0.025 -> k = 6
        self.assertEqual(wilks_tolerance_tail_count(399, target_alpha=0.05, bank_error=0.025), 6)
        self.assertEqual(wilks_tolerance_tail_count(3, target_alpha=0.05, bank_error=0.025), 0)

        # Exact integer binomial polynomial check for m = 399, k = 6 vs k = 7
        m = 399
        den = 20 ** m
        mass_k6 = sum(math.comb(m, j) * (19 ** (m - j)) for j in range(12, m + 1))
        mass_k7 = sum(math.comb(m, j) * (19 ** (m - j)) for j in range(14, m + 1))
        self.assertGreaterEqual(40 * mass_k6, 39 * den)
        self.assertLess(40 * mass_k7, 39 * den)

        ref = np.linspace(-2.0, 2.0, 399)
        cut = wilks_tolerance_cutoffs(ref, target_alpha=0.05, bank_error=0.025)
        self.assertTrue(cut.feasible)
        self.assertEqual(cut.k_tail, 6)
        self.assertAlmostEqual(cut.marginal_size, 12.0 / 400.0, places=12)
        self.assertLessEqual(cut.upper_conditional_size, 0.05)
        self.assertAlmostEqual(cut.lower_cutoff, ref[5], places=12)
        self.assertAlmostEqual(cut.upper_cutoff, ref[-6], places=12)

        # Ties at the exact boundary do NOT reject under strict inequality
        obs = np.array([cut.lower_cutoff - 1e-6, cut.lower_cutoff, 0.0, cut.upper_cutoff, cut.upper_cutoff + 1e-6])
        res = evaluate_matched_reference(obs, ref, target_alpha=0.05, bank_error=0.025)
        self.assertEqual(res.reject_wilks_lower.tolist(), [True, False, False, False, False])
        self.assertEqual(res.reject_wilks_upper.tolist(), [False, False, False, False, True])
        self.assertEqual(res.reject_wilks_two_sided.tolist(), [True, False, False, False, True])
        # Ordinary empirical plus-one p-value at strictly below ref[5]: 5 scores <= obs -> p_L = 6/400 -> p_two = 12/400 = 0.03
        self.assertAlmostEqual(res.p_two_sided[0], 12.0 / 400.0, places=12)
        self.assertTrue(res.reject_rank_two_sided[0])

        # Infeasible small bank never rejects under Wilks rule
        res_small = evaluate_matched_reference([-10.0, 0.0, 10.0], [0.0, 1.0, 2.0], target_alpha=0.05, bank_error=0.025)
        self.assertFalse(res_small.cutoff.feasible)
        self.assertEqual(res_small.reject_wilks_two_sided.tolist(), [False, False, False])


if __name__ == "__main__":
    unittest.main()
