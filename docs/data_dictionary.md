# Data Dictionary

All rows are synthetic. Groups A and B are abstract labels; they are not ethnicity, religion, region, gender, or any real population.

## Split and group columns

| Column | Type | Meaning |
|---|---|---|
| `split` | str | `train`, `val`, or `test` |
| `group` | str | Abstract group label, `A` or `B` |
| `is_group_b` | int | 1 for Group B, 0 for Group A |

## Legitimate features

The six legitimate features are drawn independently from standard normal distributions for both groups in the default configuration.

| Column | Type | Meaning | Observable in the simulated decision process? |
|---|---|---|---|
| `technical_competence` | float | Technical skill score | Yes |
| `financial_capacity` | float | Financial standing | Yes |
| `documentation_true` | float | Latent true documentation completeness | No |
| `prior_compliance` | float | Prior compliance record | Yes |
| `operational_readiness` | float | Readiness to operate | Yes |
| `application_complexity` | float | Complexity of application | Yes |

## Measured documentation and proxy

| Column | Type | Meaning | Observable? |
|---|---|---|---|
| `documentation_observed` | float | `documentation_true + documentation_shift_group_b * is_group_b + noise` | Yes |
| `proxy` | float | Group-correlated variable unrelated to true eligibility | Yes |

## Latent probabilities and outcomes

| Column | Type | Meaning | Observable? |
|---|---|---|---|
| `p_true` | float | Probability of true eligibility from the true-eligibility equation | No |
| `y_true` | int | True eligibility, `Y` | No |
| `p_hist` | float | Probability of historical approval from the historical-decision equation | No |
| `y_hist` | int | Historical approval decision, `Y_hist` | Yes, as an archive label |
| `h_initial` | int | Simulated reviewer initial decision, `H`, generated for the test split | Only if captured before advice |

## Model and policy outputs

Model probabilities and thresholded recommendations are calculated during the experiment; they are not stored as permanent columns in the simulated applicant table.

For each configured reviewer policy, the experiment creates:

| Column pattern | Type | Meaning |
|---|---|---|
| `f_final_<policy>` | int | Final decision, `F`; `-1` means deferred |
| `deferred_<policy>` | int | 1 if deferred, otherwise 0 |

The evidence-checklist score is calculated from observable features during policy simulation and is not stored as a permanent applicant-table column.
