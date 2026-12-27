# Data Dictionary

All rows are synthetic. Groups A and B are abstract labels; they are
not ethnicity, religion, region, gender, or any real population.

## Split columns
| Column | Type | Meaning |
|---|---|---|
| split | str | "train" \| "val" \| "test" |

## Group
| Column | Type | Meaning | Observable in reality? |
|---|---|---|---|
| group | str | "A" or "B" — abstract | Group membership may be known; here it is a label only |
| is_group_b | int | 1 if group B, else 0 | — |

## Legitimate features (standardized, mean 0 sd 1 by design)
| Column | Type | Meaning | Observable in reality? |
|---|---|---|---|
| technical_competence | float | Technical skill score | Yes |
| financial_capacity | float | Financial standing | Yes |
| documentation_true | float | TRUE documentation completeness (latent) | No |
| compliance_history | float | Prior compliance record | Yes |
| operational_readiness | float | Readiness to operate | Yes |
| application_complexity | float | Complexity of application | Yes |

## Measurement-biased feature
| Column | Type | Meaning | Observable in reality? |
|---|---|---|---|
| documentation_observed | float | Recorded documentation score = documentation_true + shift*is_group_b + noise | Yes |

## Proxy
| Column | Type | Meaning | Observable in reality? |
|---|---|---|---|
| proxy | float | Group-correlated, not causally related to eligibility (e.g. digital-access quality) | Yes — plausibly available |

## Outcomes (the five quantities)
| Column | Type | Meaning | Observable in reality? |
|---|---|---|---|
| y_true | int | Y — true eligibility, generated without group | **No** |
| y_hist | int | Y_hist — historical approval decision, generated WITH group-related bias | Yes (archive) |
| y_hat_<model>_<threshold> | int | Ŷ — AI recommendation, per model and threshold | Yes once deployed |
| h_initial | int | H — reviewer initial decision, before AI advice | Only in a study that captures it |
| f_final_<policy> | int | F — final decision after AI advice, per policy | Yes in production |

## Derived (per run)
- y_hat_<model>_p<prob> : model recommendation at threshold p (0.40 / 0.50 / 0.60)
- f_final_<policy>     : final decision under each reviewer policy
- deferred_<policy>    : 1 if case deferred (not decided), else 0
