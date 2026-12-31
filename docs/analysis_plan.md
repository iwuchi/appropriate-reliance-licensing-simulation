# Analysis Plan

Written before any results were generated. Do not edit after seeing results;
append corrections under a dated section instead.

## Research question
When historical licensing decisions contain group-related bias, how does that
bias pass through an AI recommendation, and under what simulated reviewer
policies does human oversight correct or amplify it?

## Primary fairness criterion
False-negative-rate gap among truly eligible applicants
(= equal-opportunity gap). Rationale: wrongly rejecting a qualified applicant
is the clearest harm in a licensing context.

## Secondary criteria
Demographic parity difference, equalized-odds difference,
predictive-parity difference — reported for completeness, not as primary.

## Hypotheses (write BEFORE running)
H1: Historical-label model will show a positive FNR gap for Group B
    vs Group A (qualified Group B rejected more often).
H2: Removing the proxy will reduce the gap but not eliminate it
    (measurement bias remains).
H3: Model calibrated to y_hist will be miscalibrated to y_true,
    and the miscalibration will be larger for Group B.
H4: Under always-follow-AI policy, final FNR gap will mirror the
    model's; under confidence-sensitive and checklist policies, some
    of the gap will be corrected.
H5: Deferral policy will improve decided-case accuracy but will defer
    Group B disproportionately (burden shift).

These are predictions. Results may confirm or refute any of them.

## Metrics (fixed set)
Performance: accuracy, balanced accuracy, ROC AUC, PR AUC.
Errors: TPR, FNR, FPR, TNR.
Predictive values: PPV, NPV.
Selection: recommendation rate.
Fairness: demographic-parity diff, equal-opportunity diff,
          equalized-odds diff, predictive-parity diff, FNR gap.
Calibration: Brier, log loss, ECE, reliability diagram — computed
             against BOTH y_hist and y_true.
Reliance: switch rate, AI agreement, override rate, beneficial switch,
          harmful switch, RAIR, RSR, overreliance, underreliance.
Final: final accuracy, final group error gaps.

## Uncertainty
- Bootstrap: >= 1,000 resamples, 95% CI, report group n and denominator.
- Monte Carlo: >= 30 seeds, whole-population regeneration.

## Provenance
Parameter values were chosen to be plausible in light of prior domain
knowledge of licensing requirements. They are not estimates from any
dataset, and this artifact does not use or cite real applicant records.

## Ablations (one at a time)
- historical group_b_penalty: 0, 0.4, 0.8, 1.2
- measurement bias: off / on
- proxy strength: none / moderate / strong
- proxy in vs out of model
- equal vs unequal true base rates
- reviewer skill: low / medium / high
- reviewer trust: low / medium / high
- threshold: 0.40 / 0.50 / 0.60


---

## Results Status (appended after pipeline ran, commit bde9081)

Hyphotheses were written before results (see above). This section records
what the results showed, without editing the hypotheses.

| Hypothesis | Prediction | Outcome | Evidence |
|---|---|---|---|
| H1 | Historical-label model shows positive FNR gap for Group B vs A | **Confirmed** | fnr_gap = 0.2021 (single seed); MC mean 0.226 ± 0.018 |
| H2 | Removing proxy reduces gap but does not eliminate it | **Confirmed** | Historical without proxy fnr_gap = 0.0916 vs with-proxy 0.2021; residual 0.0916 from measurement-bias channel |
| H3 | Model calibrated to y_hist is miscalibrated to y_true | **Confirmed** | ECE vs y_hist = 0.0187, vs y_true = 0.0850 — 4.5x worse |
| H4 | Always-follow-AI mirrors model gap; checklist/confidence correct some | **Partially confirmed** | Always-follow has RAIR = 1.0, RSR = 0.0 (blind). Confidence-sensitive has RAIR 0.575, RSR 0.586 (balanced). Checklist is stochastic partial-trust (limitation documented in defense_notes #9) |
| H5 | Deferral improves decided-case accuracy but burdens Group B | **Not tested** | Deferral rate 17.9% overall; **not broken down by group** — limitation |

### Interpretation notes

- The oracle FNR gap is **not zero** (0.0445). Reason: oracle uses
  `documentation_observed` (biased by −0.35 for B), not `documentation_true`.
  This is feature-level measurement bias that no label fix removes.
- Calibration finding is stronger than predicted: the model is
  calibrated-to-history *and* miscalibrated-to-truth by a factor of 4.5 in
  ECE. That is the artifact's key methodological contribution.
- H5 is honestly untested. Do not claim deferral burden was analysed.

### Scope note

This artifact does not, and cannot, demonstrate unfairness of any real
regulator, group, or licensing system. Groups A and B are abstract. The
reviewer is a policy model. The parameters are assumptions. See
`docs/limitations.md` for the full list.


---

## Final results status (appended after final pipeline correction)

The earlier Results Status section above records an intermediate run and is superseded by this section. The hypotheses themselves were not edited.

| Hypothesis | Final outcome | Final evidence |
|---|---|---|
| H1 | **Confirmed** | Historical-with-proxy FNR gap = 0.1892 on the default seed; Monte Carlo mean = 0.2112 across 30 seeds |
| H2 | **Confirmed** | Removing the proxy reduced the FNR gap from 0.1892 to 0.0907, but did not eliminate it |
| H3 | **Confirmed** | Historical-with-proxy ECE = 0.0161 against `y_hist` and 0.1098 against `y_true`; group calibration shows systematic under-prediction for Group B |
| H4 | **Partially confirmed** | Always-follow-AI mirrors the model gap. Confidence-sensitive reliance is comparatively balanced (RAIR 0.6161, RSR 0.5291) and reduces the final FNR gap to 0.1098. The evidence-checklist rule does not correct much in this specification (RAIR 0.9972, RSR 0.0291; final FNR gap 0.1812) |
| H5 | **Partly supported, burden prediction not supported** | Decided-case accuracy rises to 0.7334, but deferral is 16.5% for Group A and 14.1% for Group B, so Group B is not deferred more often. The decided-case FNR gap rises to 0.2441 |

Final interpretation: deferral was analysed by group. It improves accuracy only among cases that remain decided; it does not establish a fairer overall process because deferred-case outcomes are not modelled.
