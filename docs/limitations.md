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
- `H` is generated from the latent true-eligibility log-odds plus noise. A real
  reviewer would not observe that latent signal directly, so `H` is a stylised
  benchmark rather than a realistic model of unaided judgment.
- `evidence_checklist` computes an evidence score from observable features,
  using `documentation_observed` and the configured checklist weights. The final
  decision starts from the AI recommendation. It is overridden to approve when
  the evidence score is at least `checklist_confidence_cutoff` (0.8), overridden
  to reject when the score is at most 0.2, and otherwise left as the AI decision.
  The rule does not use `H` to form the final decision; `H` is used when RAIR
  and RSR are calculated. As specified, it behaves almost like blind following.
  **This is a limitation of the implementation, not a claim that real
  checklist-aided reviewers behave this way.**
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

## 5. Ablation coverage and remaining sensitivity

Eight dimensions are swept automatically in `results/tables/ablation_results.csv`:

- historical-label penalty magnitude: 0, 0.4, 0.8, 1.2
- decision threshold: 0.40, 0.50, 0.60
- measurement bias: off/on
- proxy strength: none/moderate/strong
- proxy included in the model: yes/no
- equal true base rates: yes/no
- reviewer skill: low/medium/high
- reviewer trust: low/medium/high

These are one-at-a-time ablations around the default configuration. They do not estimate interactions between mechanisms, and the selected values are assumptions rather than estimates from a real licensing system.

*What this bounds:* The direction and rough sensitivity of each mechanism are quantified, but joint sensitivity and real-world parameter values are not.

## 6. Single-seed bootstrap vs 30-seed Monte Carlo

- **Bootstrap** (1000 resamples, single seed): the 95% CI for the
  historical-with-proxy FNR gap is [0.152, 0.226] around the point estimate
  0.189. Test rows are resampled while the fitted models, reviewer initial
  decisions, and policy outcomes are held fixed. This is **within-sample
  uncertainty**, not uncertainty from refitting the model or regenerating the
  whole population.
- **Monte Carlo** (30 seeds, whole-population regeneration): the
  historical-with-proxy FNR gap has mean 0.211, standard deviation 0.017, and
  range [0.188, 0.252]. This is **population-regeneration uncertainty**: how
  much the metric moves when the entire synthetic population is generated again.

The Monte Carlo mean, 0.211, is higher than the default-seed point estimate,
0.189. That is expected because one seed is only one draw from the Monte Carlo
distribution, and seed 12345 is near the low end of that distribution. The two
statistics answer **different questions** and should not be conflated.

*What this bounds:* Cite either "Monte Carlo mean 0.211 ± 0.017 across 30
seeds" or "default-seed estimate 0.189, 95% bootstrap CI [0.152, 0.226]".
Do not present either as a bare, exact effect size.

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

## 8. Effect size depends on the chosen parameter magnitudes

The specific magnitudes (−0.80 label penalty, −0.35 documentation shift, and
−0.50 proxy shift) were chosen to make the mechanisms visible. Different
choices give different numbers. The penalty ablation is monotonic
(0.164 → 0.180 → 0.189 → 0.197 as penalty magnitude rises from 0 to 1.2).
Proxy strength was also swept: the FNR gap is 0.055 with no proxy correlation,
0.189 at the default moderate setting, and 0.341 at the strong setting.
Measurement bias was tested on/off, but its magnitude was not swept across
several values.

*What this bounds:* "The gap is 0.189 on the default seed" and "the Monte
Carlo mean is 0.211" are statements about this parameter set. They are not
estimates for a real licensing system or for every similar scenario.

## 9. Not tested

- **External validation.** No check against a real tabular fairness dataset
  was run.
- **Random forest comparator.** This was specified as optional and was not
  built.
- **A faithful evidence-checklist process.** The present evidence-checklist
  policy is a stylised rule and behaves almost like blind following in the
  default run. It should not be presented as evidence that a real checklist
  would fail.
- **Deferred-case outcomes.** Per-group deferral is now measured: 15.3%
  overall, 16.5% for Group A and 14.1% for Group B. What happens after
  deferral, including delay, cost, and final approval, is not modelled.

## 10. What this artifact does not prove

- Does not prove any real regulator is biased.
- Does not prove any real group is unfairly treated.
- Does not prove any real reviewer behaves like the policy model.
- Does not validate any deployable licensing system.
- Does not show that explanations improve real human decisions.

## What this artifact does prove

A reproducible pipeline demonstrating competence in:
- formulating a research problem with hypotheses recorded before results
- generating synthetic data with known ground truth
- implementing three distinct bias mechanisms
- training interpretable models and comparing against truth, not label
- measuring fairness (FNR gap primary), calibration (against two targets),
  and reliance (RAIR, RSR, overreliance, underreliance, deferral)
- quantifying uncertainty with bootstrap *and* Monte Carlo
- running ablations and reading them honestly
- catching and documenting design iterations
- writing a technical report with a single-source-of-truth summary
