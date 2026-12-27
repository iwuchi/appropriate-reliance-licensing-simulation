# Limitations — full list

Consolidated. Each limitation is stated with the specific claim it bounds.

## 1. Synthetic data — bounds all claims

Every number in this artifact is a property of the assumptions in
`config/default.yaml`, not of any real dataset. The parameter values
(`−0.80` penalty, `−0.35` measurement shift, `−0.50` proxy shift, etc.)
are plausible but **not estimated from any archive**.

*What this bounds:* **No claim about any real licensing system, regulator,
or applicant group is supported.** Every output is "if the assumptions
held, then this would be the number".

## 2. Reviewer is a policy model, not a person

The simulated reviewer's initial decision `H` is drawn from
`Bernoulli(sigmoid(logit(p_true) + N(0, skill_noise_sd²)))`. Six policies
apply rules to `H` and `Ŷ`. This is a **policy model** of reviewer
behaviour, not human behaviour.

*Specifically:*
- `evidence_checklist` is implemented as stochastic partial-trust (follow AI
  with probability `trust_ai`), not as a rule that uses `checklist_confidence_cutoff`.
  The cutoff parameter is unused. **This is a limitation of the implementation,
  not a claim that real checklist-aided reviewers behave this way.**
- Real reliance would need a human-subjects study capturing `H` before
  advice and `F` after. This artifact contains no human subjects.

*What this bounds:* **No claim about how real reviewers behave.**

## 3. Groups A and B are abstract

No mapping to ethnicity, religion, region, gender, or any real population.

*What this bounds:* No claim about any real group.

## 4. Oracle is a benchmark, not deployable

The oracle trains on `y_true`. In real life `y_true` is never observable —
that is the point of selective labels. The oracle shows what a model trained
on unbiased labels would look like; it is not a proposal for a real system.

*What this bounds:* The oracle is a counterfactual, not a recommendation.

## 5. Partial ablation coverage

Two ablations were swept automatically:
- label-bias penalty magnitude (0, 0.4, 0.8, 1.2)
- threshold (0.40, 0.50, 0.60)

Five more are specified in `config/default.yaml` under `ablations:` and
**not yet in the automated pipeline**:
- `measurement_bias` (on/off)
- `proxy_strength` (none/moderate/strong)
- `proxy_in_model` (true/false — implemented as the two historical models, not as an explicit ablation sweep)
- `equal_true_base_rates` (true/false)
- `reviewer_skill` (low/medium/high)
- `reviewer_trust` (low/medium/high)

*What this bounds:* Sensitivity to those five dimensions is not quantified.

## 6. Single-seed bootstrap vs 30-seed Monte Carlo

- **Bootstrap** (1000 resamples, single seed): 95% CI on the FNR gap is
  [0.1635, 0.2382] around the point estimate 0.2021. This is **within-sample
  uncertainty** — how much the metric would move if we'd sampled a different
  6,000 applicants from the same population.
- **Monte Carlo** (30 seeds, whole-population regeneration): the historical-with-proxy
  FNR gap has mean 0.226, std 0.018, range [0.199, 0.271]. This is
  **population-regeneration uncertainty** — how much the metric moves when the
  entire synthetic population changes.

The MC mean (0.226) is slightly higher than the single-seed point (0.202).
That is normal — a single seed is a draw from the MC distribution, and seed
12345 happened to be near the low end of that distribution. The two statistics
answer **different questions** and should not be conflated.

*What this bounds:* The headline number should be cited as "the MC mean
0.226 ± 0.018" or "single-seed point 0.202 [95% CI 0.164, 0.238]", never
as a bare number.

## 7. Design iteration, documented not hidden

An early Stage-3 run showed a **negative** FNR gap — the opposite direction
from intent. Root cause: `proxy.group_b_shift` was `+0.5`, meaning Group B
had **higher** proxy, and the historical proxy coefficient was positive — so
the proxy channel *advantaged* Group B in the fitted model. Fixed by flipping
the shift to `−0.5`. Documented in `docs/defense_notes.md` Entry #8.

Also: the first ablation run gave **inverted** monotonicity because the penalty
list was positive magnitudes but the DGP expected signed coefficients. Fixed
by negating magnitudes on the way into the config. Documented in Entry #10.

*What this bounds:* The final numbers reflect one specific designed DGP, not
"the only DGP this project could have built". Predictions-before-running is
what caught these.

## 8. Proportionality of effect to parameter magnitudes is untested

The specific magnitudes (−0.80, −0.35, −0.50) were chosen to make the
mechanisms legible. Different choices give different numbers. The
penalty ablation shows FNR gap grows monotonically with the penalty
magnitude (0.165 → 0.188 → 0.202 → 0.206 across 0 to 1.2), but no ablation
of the measurement-shift magnitude or proxy-shift magnitude was run.

*What this bounds:* "The gap is 0.20" is a statement of "the gap is 0.20
given these parameters", not "the gap is 0.20 in this scenario class".

## 9. Not tested

- **Per-group deferral burden.** The uncertainty_deferral policy defers
  17.9% of cases. Whether that deferral is disproportionately on Group B
  was not measured. H5 (deferral burden) was written in the analysis plan
  and is not tested. Do not claim.
- **External validation.** Even the optional pipeline check against a
  real tabular fairness dataset (German Credit, ACSIncome via folktables,
  HMDA) was not run.
- **Random forest comparator.** Specified as optional; not built.
- **A faithful evidence-checklist policy** (using `checklist_confidence_cutoff`).

## 10. What this artifact does not prove

- Does not prove any real regulator is biased.
- Does not prove any real group is unfairly treated.
- Does not prove any real reviewer behaves like the policy model.
- Does not validate any deployable licensing system.
- Does not show that explanations improve real human decisions.

## What this artifact does prove

A reproducible pipeline demonstrating competence in:
- formulating a research problem with pre-registered hypotheses
- generating synthetic data with known ground truth
- implementing three distinct bias mechanisms
- training interpretable models and comparing against truth, not label
- measuring fairness (FNR gap primary), calibration (against two targets),
  and reliance (RAIR, RSR, overreliance, underreliance, deferral)
- quantifying uncertainty with bootstrap *and* Monte Carlo
- running ablations and reading them honestly
- catching and documenting design iterations
- writing a technical report with a single-source-of-truth summary
