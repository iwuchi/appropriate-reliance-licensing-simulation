# Fairness, Calibration, and Appropriate Reliance in AI-Assisted Licence Eligibility Decisions: A Reproducible Simulation

## Abstract

We build a reproducible synthetic simulation of AI-assisted licensing decisions in which a historical archive contains group-related bias, an AI model is trained on that archive, and a simulated reviewer responds to the AI advice under six policy rows. Using 30,000 synthetic applicants with known true eligibility, we plant three bias mechanisms: a historical-label penalty for an abstract Group B, a measurement shift in recorded documentation, and a group-correlated proxy. The primary fairness metric is the false-negative-rate gap among truly eligible applicants. On the default seed, the historical-with-proxy model produces an 18.9-percentage-point gap (95% bootstrap CI [0.152, 0.226]); across 30 Monte Carlo seeds the mean gap is 0.211 ± 0.017. The same model is well calibrated to the biased label it was trained on (ECE 0.016) and badly miscalibrated to true eligibility (ECE 0.110), the reverse of an 【entity-oracle¦canonical_name=Oracle】 trained on true eligibility (ECE 0.017 against truth and 0.125 against the historical label). Reviewer policies separate accepting correct advice (RAIR) from resisting wrong advice (RSR). The confidence-sensitive policy is comparatively balanced, while the evidence-checklist specification behaves almost like blind following. Uncertainty deferral improves decided-case accuracy but leaves a larger FNR gap among decided cases. The artifact is a methods demonstration, not evidence about real people.

## 1. Introduction

Fairness in high-stakes decisions depends on how bias flows from historical data through an AI model and into a human overseer's final decision. Three failure points are well documented in the machine-learning bias literature: the historical label itself may be biased; the features may be measured with error; and a variable correlated with a protected attribute may function as a proxy even when the protected attribute is excluded (Suresh and Guttag, 2019). The primary fairness criterion used here follows the equal-opportunity idea of comparing true-positive rates, expressed as a false-negative-rate gap (Hardt, Price, and Srebro, 2016). A fourth failure point is at the human-AI interface: automation bias and algorithm appreciation describe opposite tendencies to over-rely on or prefer algorithmic advice (Skitka, Mosier, and Burdick, 2000; Logg, Minson, and Moore, 2019).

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

    η_hist = −0.20 + 0.90·T + 0.70·F + 0.80·D_obs + 0.60·C + 0.50·R − 0.40·X + 0.90·proxy − 0.80·is_group_b
    Y_hist ~ Bernoulli(sigmoid(η_hist))

The historical equation therefore uses the same legitimate-feature weights as true eligibility, except that documentation_true is replaced by documentation_observed and the proxy and Group B penalty are added. Order matters: documentation_observed must be created before Y_hist. If Y_hist used documentation_true, the measurement-bias channel would vanish.

## 3. Models

| Model | Trained on | Features |
|---|---|---|
| Oracle | Y_true (latent) | 6 observed legitimate features |
| Historical with proxy | Y_hist (biased) | 6 + proxy |
| Historical without proxy | Y_hist | 6 (proxy removed) |

The oracle uses documentation_observed, not documentation_true — an oracle cannot peek at latent features, only at latent labels. Feature sets never contain is_group_b, group, Y_true, Y_hist, p_true, p_hist, or split; a unit test enforces this.

The fitted historical-with-proxy model assigns weight to the proxy even though the proxy has no role in true eligibility. Because group membership is excluded, the proxy can absorb part of the group-related pattern in the historical label. This is the proxy channel examined below.

## 4. Results — the fairness gap

Measured against Y_true, at threshold 0.50 on the default seed:

| Model | FNR gap (B − A) | Selection gap (B − A) |
|---|---:|---:|
| 【entity-Oracle¦canonical_name=Oracle】 | +0.0445 | −0.0519 |
| Historical without proxy | +0.0907 | −0.0599 |
| Historical with proxy | +0.1892 | −0.1425 |

The historical-with-proxy model rejects 57.7% of truly eligible Group B applicants and 38.8% of truly eligible Group A applicants. The Group B selection rate falls from 43.7% under the 【entity-oracle¦canonical_name=Oracle】 to 24.5% under the historical-with-proxy model.

The 【entity-oracle¦canonical_name=Oracle】 gap is not zero. The 【entity-oracle¦canonical_name=Oracle】 is trained on true eligibility, but it still receives documentation_observed, which is shifted downward for Group B. Unbiased labels therefore do not remove bias already present in a measured feature.

Across 30 Monte Carlo seeds:

| Model | Mean FNR gap | Std | Range |
|---|---:|---:|---:|
| 【entity-Oracle¦canonical_name=Oracle】 | 0.071 | 0.017 | [0.045, 0.109] |
| Historical without proxy | 0.094 | 0.018 | [0.059, 0.135] |
| Historical with proxy | 0.211 | 0.017 | [0.188, 0.252] |

The default-seed bootstrap interval for the historical-with-proxy gap is [0.152, 0.226]. The bootstrap describes within-sample uncertainty for that generated sample. The Monte Carlo results describe variation when the population is regenerated. They answer different questions.

## 5. Results — calibration

| Model | ECE vs Y_true | ECE vs Y_hist |
|---|---:|---:|
| Oracle | 0.017 | 0.125 |
| Historical with proxy | 0.110 | 0.016 |
| Historical without proxy | 0.107 | 0.025 |

The historical-with-proxy model is well calibrated to the biased label it was trained on and badly miscalibrated to true eligibility. The oracle is the reverse. "Calibrated" is not a property of a model alone; it is a property of a model-target pair. A system can pass a standard calibration check while its probabilities are systematically misleading about the outcome the regulator actually cares about.

Platt recalibration against the historical label does not solve this problem. For the historical-with-proxy model, ECE against Y_hist improves from 0.016 to 0.012 after recalibration, while ECE against Y_true worsens from 0.110 to 0.121. Recalibrating to a biased target can make the reported probabilities look better against that target while moving them further from true eligibility.

## 6. Results — reviewer policies

The reviewer initial decision H is generated by adding noise to the latent true-eligibility log-odds and drawing a binary decision. That gives H access to a latent signal a real reviewer would not observe directly, so H is a stylised benchmark. Six policy rows are then evaluated. The evidence-checklist rule computes a score from observable features, starts from the AI recommendation, and overrides it only when the evidence score is at least 0.8 or at most 0.2; it does not use H to form the final decision. AI-only and always-follow-AI have identical final decisions: the first is the model benchmark, and the second represents a reviewer who never overrides the model. Metrics for uncertainty deferral are calculated on decided cases, with deferred cases reported separately.

| Policy | Switch | RAIR | RSR | Overreliance | Underreliance | Defer | Final accuracy | Decided FNR gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| human_only | 0.000 | 0.000 | 1.000 | 0.000 | 1.000 | 0.000 | 0.652 | −0.042 |
| ai_only | 0.310 | 1.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.698 | 0.189 |
| always_follow_ai | 0.310 | 1.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.698 | 0.189 |
| confidence_sensitive | 0.172 | 0.616 | 0.529 | 0.471 | 0.384 | 0.000 | 0.700 | 0.110 |
| evidence_checklist | 0.306 | 0.997 | 0.029 | 0.971 | 0.003 | 0.000 | 0.702 | 0.181 |
| uncertainty_deferral | 0.280 | 1.000 | 0.000 | 1.000 | 0.000 | 0.153 | 0.733 | 0.244 |

RAIR and RSR have different denominators. RAIR uses cases where the reviewer was initially wrong and the AI was right. RSR uses cases where the reviewer was initially right and the AI was wrong. A high switch rate is therefore not, by itself, appropriate reliance.

The confidence-sensitive policy gives the most balanced RAIR and RSR and reduces the final FNR gap to 0.110. The evidence-checklist policy, as specified in this simulation, accepts almost all correct advice but resists very little wrong advice, so it behaves close to blind following. Uncertainty deferral defers 15.3% of cases, 16.5% for Group A and 14.1% for Group B. Its decided-case accuracy is the highest, but its decided-case FNR gap is also the largest. Deferral changes which cases are counted; it does not by itself correct the underlying recommendation.

## 7. Ablations

The automated ablation table varies one dimension at a time around the default configuration.

Historical-label penalty magnitude:

| Penalty magnitude | FNR gap |
|---:|---:|
| 0.0 | 0.164 |
| 0.4 | 0.180 |
| 0.8 | 0.189 |
| 1.2 | 0.197 |

The gap remains substantial even when the direct label penalty is zero because measurement bias and the proxy remain active.

Decision threshold:

| Threshold | FNR gap | Selection gap |
|---:|---:|---:|
| 0.40 | 0.186 | −0.161 |
| 0.50 | 0.189 | −0.143 |
| 0.60 | 0.205 | −0.137 |

Threshold choice changes the size of the gap; it is not a neutral administrative setting.

Other one-at-a-time results:

- Turning measurement bias off, by setting both the Group B documentation shift and documentation noise to zero, reduces the FNR gap from 0.189 to 0.124.
- Proxy strength has the largest tested effect: no proxy correlation gives 0.055, the default moderate setting gives 0.189, and the strong setting gives 0.341.
- Removing the proxy from the model reduces the gap from 0.189 to 0.091, but the biased label and measurement shift still leave a gap.
- Allowing unequal true base rates gives a gap of 0.165 under the specified shift. This setting changes the true population as well as the decision process, so it should not be read as a fairness improvement by itself.
- Reviewer trust strongly changes confidence-sensitive reliance. From low to high trust, RAIR rises from 0.317 to 0.915 while RSR falls from 0.844 to 0.149. Reviewer skill has a smaller effect in the tested range.

These ablations show sensitivity to the planted mechanisms. They do not estimate the size of any mechanism in a real licensing system.

## 8. Limitations

1. Fully synthetic. Every number is a property of the assumptions in config/default.yaml.
2. Reviewer behaviour is represented by stylised policy rules, not observed human behaviour. Real reliance requires a human-subjects study.
3. Ablations are one at a time. Interactions between mechanisms and uncertainty in the chosen parameter values are not estimated.
4. Single-seed bootstrap vs 30-seed Monte Carlo answer different questions.
5. Design iteration documented, not hidden. An early Stage-3 run gave a negative FNR gap because the proxy direction was mis-set; fix recorded in defense_notes Entry #8.
6. Effect sizes depend on the chosen parameter magnitudes and are not estimates for a real system.
7. No external validation.
8. No claim about any real population.

## 9. Ethical warning

This is a synthetic simulation. It does not, and cannot, demonstrate that any regulator, any group, or any real licensing system is unfair. Real deployment or empirical claims would require real data, ethics review, and a human-subjects study.

## 10. Reproducibility

    pip install -r requirements.txt && pip install -e .
    python -m licensing_sim.run_experiment --config config/default.yaml
    python -m pytest -q

40 tests pass. results/tables/ contains 8 CSVs; results/figures/ contains 5 PNGs. All assumptions in config/default.yaml. Hypotheses written before results (docs/analysis_plan.md). Corrections logged (docs/defense_notes.md).


## References

Hardt, M., Price, E., and Srebro, N. (2016). Equality of Opportunity in Supervised Learning. *Advances in Neural Information Processing Systems*.

Logg, J. M., Minson, J. A., and Moore, D. A. (2019). Algorithmic Appreciation: People Prefer Algorithmic to Human Judgment. *Organizational Behavior and Human Decision Processes*, 151, 90-103.

Skitka, L. J., Mosier, K. L., and Burdick, M. (2000). Automation Bias and Errors: Are Crews Better Than Individuals? *International Journal of Aviation Psychology*, 10(1), 85-98.

Suresh, H., and Guttag, J. V. (2019). A Framework for Understanding Unintended Consequences of Machine Learning. arXiv:1901.10002.
