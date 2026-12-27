# Fairness, Calibration, and Appropriate Reliance in AI-Assisted Licence Eligibility Decisions: A Reproducible Simulation

## Abstract

We build a reproducible synthetic simulation of AI-assisted licensing decisions in which a historical archive contains group-related bias, an AI model is trained on that archive, and a simulated reviewer responds to the AI's advice under six policies. Using 30,000 synthetic applicants with known true eligibility, we plant three bias mechanisms — a historical-label penalty for an abstract Group B, a measurement shift in recorded documentation, and a group-correlated proxy — and measure how they pass through a logistic-regression recommender. The primary fairness metric is the false-negative-rate gap among truly eligible applicants. The historical-with-proxy model produces a 20-percentage-point gap (95% bootstrap CI [0.164, 0.238]); a Monte Carlo across 30 seeds gives 0.226 ± 0.018. The same model is well-calibrated to the biased label it was trained on (ECE 0.019) and badly miscalibrated to true eligibility (ECE 0.085) — the reverse of an oracle trained on true eligibility (ECE 0.017 vs true, 0.100 vs historical). Simulated reviewer policies separate accepting correct advice (RAIR) from resisting wrong advice (RSR); blind-follow has RAIR = 1 and RSR = 0, blind-ignore has the reverse, and the intermediate policies score moderately on both. The artifact is a methods demonstration, not evidence about real people.

## 1. Introduction

Fairness in high-stakes decisions depends on how bias flows from historical data through an AI model and into a human overseer's final decision. Three failure points are well documented: the historical label itself may be biased; the features may be measured with error; and a variable correlated with a protected attribute may function as a proxy even when the protected attribute is excluded. A fourth failure point is at the human-AI interface: an overseer who follows advice blindly can amplify a model's unfairness, while an overseer who ignores advice discards its potential value.

We simulate this full chain: historical archive → AI recommendation → simulated reviewer → final decision. Our contribution is a reproducible template that holds all assumptions in one configuration file, writes its hypotheses before results, and makes the differences between five quantities legible: true eligibility (`Y`), historical approval (`Y_hist`), AI recommendation (`Ŷ`), initial human decision (`H`), and final decision (`F`).

The artifact is a synthetic methods demonstration. It does not claim any real population is treated unfairly, does not model real reviewers, and is not a deployable system.

## 2. Data-generating process

30,000 synthetic applicants are split 18,000 / 6,000 / 6,000 into train / validation / test. Group membership (abstract A/B) is drawn independently of all features. Six legitimate features are drawn iid N(0, 1) for both groups — equal true qualification distributions by construction. True eligibility is generated from a logistic model that excludes group:

    η_true = −0.20 + 0.90·T + 0.70·F + 0.80·D_true + 0.60·C + 0.50·R − 0.40·X
    Y ~ Bernoulli(sigmoid(η_true))

Three bias mechanisms are planted:

1. Historical label bias. The historical-decision logit includes a −0.80·is_group_b penalty.
2. Measurement bias. The recorded documentation score is documentation_observed = documentation_true − 0.35·is_group_b + N(0, 0.15²).
3. Proxy bias. proxy = −0.50·is_group_b + N(0, 0.70²) — correlated with group, unrelated to true eligibility.

The historical label Y_hist is generated from a separate logistic model that uses documentation_observed, the proxy, the penalty, and the other observed features:

    η_hist = 0.80·T + 0.60·F + 0.70·D_obs + 0.50·C + 0.40·R − 0.30·X + 0.90·proxy − 0.80·is_group_b
    Y_hist ~ Bernoulli(sigmoid(η_hist))

Order matters: documentation_observed must be created before Y_hist. If Y_hist used documentation_true, the measurement-bias channel would vanish. Empirical means confirmed the design: true base rates A 0.464 / B 0.472 (gap 0.008), historical approval rates A 0.499 / B 0.403 (gap −0.096), observed documentation for Group B shifted −0.35 relative to truth.

## 3. Models

| Model | Trained on | Features |
|---|---|---|
| Oracle | Y_true (latent) | 6 observed legitimate features |
| Historical with proxy | Y_hist (biased) | 6 + proxy |
| Historical without proxy | Y_hist | 6 (proxy removed) |

The oracle uses documentation_observed, not documentation_true — an oracle cannot peek at latent features, only at latent labels. Feature sets never contain is_group_b, group, Y_true, Y_hist, p_true, p_hist, or split; a unit test enforces this.

Fitted coefficients: the oracle recovers the DGP's true-eligibility weights (technical competence 0.93 vs DGP 0.90; financial capacity 0.69 vs 0.70). The historical-with-proxy model recovers proxy coefficient +1.04 — higher than the DGP's +0.9 — because the model cannot see is_group_b, and the proxy absorbs part of the missing group effect. This is proxy discrimination.

## 4. Results — the fairness gap

Measured against Y_true (the truth, not the label), at threshold 0.50:

| Model | FNR gap (B − A) | Selection gap (B − A) |
|---|---|---|
| Oracle | +0.0445 | −0.0519 |
| Historical without proxy | +0.0916 | −0.0590 |
| Historical with proxy | +0.2021 | −0.1551 |

The historical-with-proxy model rejects 55.5% of truly eligible Group B applicants vs 35.3% of Group A. Selection rate for Group B drops from 43.7% (oracle) to 26.5% (historical with proxy).

The oracle is not zero: it sees documentation_observed, which is biased by −0.35 for Group B, so it inherits a small fairness gap even when labels are unbiased. Across 30 Monte Carlo seeds, oracle FNR gap is 0.071 ± 0.017; the single seed 12345 (0.0445) sits at the low end.

Across 30 Monte Carlo seeds:

| Model | Mean | Std | Range |
|---|---|---|---|
| Oracle | 0.071 | 0.017 | [0.045, 0.109] |
| Historical without proxy | 0.096 | 0.019 | [0.063, 0.132] |
| Historical with proxy | 0.226 | 0.018 | [0.199, 0.271] |

The MC mean of 0.226 is the headline number. Bootstrap CI on the single seed is [0.164, 0.238] — within-sample uncertainty. They answer different questions.

## 5. Results — calibration

| Model | ECE vs Y_true | ECE vs Y_hist |
|---|---|---|
| Oracle | 0.017 | 0.100 |
| Historical with proxy | 0.085 | 0.019 |
| Historical without proxy | 0.082 | 0.023 |

The historical-with-proxy model is well calibrated to the biased label it was trained on and badly miscalibrated to true eligibility. The oracle is the reverse. "Calibrated" is not a property of a model — it is a property of a model-target pair. A system can pass a standard calibration check while its probabilities are systematically misleading about what a regulator actually cares about.

## 6. Results — reviewer policies

The reviewer's initial decision H is drawn as Bernoulli(sigmoid(logit(p_true) + N(0, 1²))). Six policies produce final decisions F from H and Ŷ. Metrics are computed on decided cases (deferred excluded).

| Policy | Switch | RAIR | RSR | Over | Under | Defer |
|---|---|---|---|---|---|---|
| human_only | 0.000 | 0.000 | 1.000 | 0.000 | 1.000 | 0.000 |
| ai_only | 0.310 | 1.000 | 0.000 | 1.000 | 0.000 | 0.000 |
| always_follow_ai | 0.310 | 1.000 | 0.000 | 1.000 | 0.000 | 0.000 |
| confidence_sensitive | 0.157 | 0.575 | 0.586 | 0.414 | 0.425 | 0.000 |
| evidence_checklist | 0.188 | 0.614 | 0.386 | 0.614 | 0.386 | 0.000 |
| uncertainty_deferral | 0.280 | 1.000 | 0.000 | 1.000 | 0.000 | 0.179 |

RAIR and RSR have different denominators on purpose: RAIR's is "reviewer was wrong AND AI was right"; RSR's is "reviewer was right AND AI was wrong". A high switch rate is not appropriate reliance — blind-follow has switch rate 0.31 and RAIR 1.00, but also RSR 0.00. The intermediate policies score moderately on both. The deferral policy improves decided-case accuracy by deferring ~18% of cases.

## 7. Ablations

Label-bias penalty magnitude:

| Penalty magnitude | FNR gap |
|---|---|
| 0.0 | 0.165 |
| 0.4 | 0.188 |
| 0.8 | 0.202 |
| 1.2 | 0.206 |

The gap grows monotonically with the planted penalty. At penalty 0, the remaining 0.165 is entirely from measurement-bias and proxy channels.

Threshold:

| Threshold | FNR gap | Selection gap |
|---|---|---|
| 0.40 | 0.181 | −0.180 |
| 0.50 | 0.202 | −0.155 |
| 0.60 | 0.219 | −0.150 |

Threshold choice is not neutral.

## 8. Limitations

1. Fully synthetic. Every number is a property of the assumptions in config/default.yaml.
2. Reviewer is a policy model. evidence_checklist is stochastic partial-trust; checklist_confidence_cutoff is unused. Real human reliance requires a human-subjects study.
3. Partial ablation coverage. Two ablations swept; five more specified and not automated.
4. Single-seed bootstrap vs 30-seed Monte Carlo answer different questions.
5. Design iteration documented, not hidden. An early Stage-3 run gave a negative FNR gap because the proxy direction was mis-set; fix recorded in defense_notes Entry #8.
6. Proportionality of the effect to the parameters.
7. No external validation.
8. No claim about any real population.

## 9. Ethical warning

This is a synthetic simulation. It does not, and cannot, demonstrate that any regulator, any group, or any real licensing system is unfair. Real deployment or empirical claims would require real data, ethics review, and a human-subjects study.

## 10. Reproducibility

    pip install -r requirements.txt && pip install -e .
    python -m licensing_sim.run_experiment --config config/default.yaml
    python -m pytest -q

31 tests pass. results/tables/ contains 7 CSVs; results/figures/ contains 5 PNGs. All assumptions in config/default.yaml. Hypotheses written before results (docs/analysis_plan.md). Corrections logged (docs/defense_notes.md).
