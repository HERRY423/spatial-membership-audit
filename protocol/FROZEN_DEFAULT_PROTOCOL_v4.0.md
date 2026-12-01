# Frozen Default Protocol v4.0.0 (`DEFAULT_PROTOCOL_V4`)

**Upgrade from `v3.0.0-protocol-freeze-20261125`:** This protocol is locked **prior to downloading or opening** any new v4.0 external validation cohorts (`Duchini 2026` Zenodo `21713660`, `Eapen 2026` `M131T/M131N/M397T`, and `Cervilla 2026` *Genome Biology* Zenodo `17986017` / `18000256`). All archived v3.0.0 outputs remain preserved under `DEFAULT_PROTOCOL_V3` for transparent before-vs-after comparison.

## Core Specification

1. **Resolved Non-Concordance Metric (`disagreement_metric = "resolved_nonconcordance"`):**
   For cells with positive native shared-panel transcript count ($T_{\mathrm{native}} > 0$),
   $$\tilde{\psi}(q) = 1 - P\big(\mathcal{C}(X_1) = \mathcal{C}(X_2) \neq \mathrm{UNRESOLVED} \mid T_{\mathrm{native}} > 0\big) = \delta(q) + (1 - \delta(q))\psi_{\mathrm{res}}(q),$$
   where $\delta(q) = P(\text{at least one half is UNRESOLVED})$ is the dropout component and $\psi_{\mathrm{res}}(q) = P(\mathcal{C}(X_1) \neq \mathcal{C}(X_2) \mid \text{both resolved})$ is the conditional lineage-ambiguity component. This guarantees monotonicity ($\tilde{\psi}(q) \to 1$ as $q \to 0$) and eliminates the sparse `UNRESOLVED == UNRESOLVED` curve-inversion artifact identified on `CosMx tTMA2`, `Wang nTMA N-A/N-B`, and hard-pruned `Xenium PR1`.
2. **Matching & Boundary Clamping Rule:**
   - Primary cross-assay arm: two-sided `split_half` (`q0 = 0.75`, `B = 20`, 9-point grid `1.00..0.10`, 3 split replicates, stratified `<= 10,000` probe cells, antitonic PAVA smoothing, zero-inclusive ratio `mean(O_b)/mean(E_b)`, synchronized joint permutation).
   - Automatic boundary rule (`auto_onesided_on_clamp = true`): whenever two-sided matching hits the lower grid bound (`clamped = True`), evaluate one-sided anchoring (`q0 = 1.00`) and switch if unclamped or strictly closer to target alignment.
3. **Pre-Analytic Audit & Decision Workflow:**
   - Compute $\Delta\tilde{\psi} = 100\,|\tilde{\psi}_A(q_A^{\text{depth}}) - \tilde{\psi}_B(q_B^{\text{depth}})|$ and SNR direction reversal (`direction_reversed = True` when the higher-median-count assay has higher non-concordance after depth matching).
   - Blocking warnings: `(depth_ratio <= 0.15 AND snr_proxy_fold >= 3.0)` OR `depth_ratio <= 0.15` OR `max(dropout, expected_half_empty) >= 0.50` OR `depth_rate_outside_grid`. Standalone `snr_proxy_fold >= 3.0` at moderate depth (`depth_ratio > 0.15`) is recorded as informational `elevated_snr_asymmetry` and routes normally to `Split-half`.
   - Operational endpoints: within-specimen architecture → `Native` + unthinned `Stability weighting (w_i = 1 - f_i)`; moderate-gap fidelity → `MITM (geometric, hier_eb, 1/sqrt(d), guardrail)`; cross-assay RNA agreement → `Split-half` when `direction_reversed` or $\Delta\tilde{\psi} \ge 5.0$ pp, else `Depth-only`.
4. **Cluster-Robust Inference:**
   - Within-track / multi-donor inference: exact (`G <= 15`) or seeded MC (`49,999`) cluster sign-flip test with test-inversion 95% CI and Holm FWER adjustment.
   - Multi-track heterogeneity: null-imposed Rademacher wild cluster bootstrap Wald test with shared cluster multipliers.
