# Results Summary

This file reports the final simulation run. Unless stated otherwise, results are from the default seed, 12345, the 6,000-applicant test split, and a decision threshold of 0.50. Groups A and B are abstract. The results describe the synthetic data-generating process in `config/default.yaml`; they are not evidence about a real population or regulator.

## Main fairness result

The historical model with the proxy produced a much larger false-negative-rate gap than the oracle model and the historical model without the proxy.

| Model | Group A FNR | Group B FNR | FNR gap (B − A) | Selection gap (B − A) | Equal-opportunity difference | Predictive-parity difference |
|---|---:|---:|---:|---:|---:|---:|
| Oracle | 0.2465 | 0.2911 | 0.0445 | −0.0519 | −0.0445 | 0.0608 |
| Historical with proxy | 0.3880 | 0.5773 | 0.1892 | −0.1425 | −0.1892 | 0.0921 |
| Historical without proxy | 0.4325 | 0.5232 | 0.0907 | −0.0599 | −0.0907 | 0.0457 |

The historical-with-proxy model rejected 57.7% of truly eligible Group B applicants and 38.8% of truly eligible Group A applicants. Its Group B selection rate was 24.5%, compared with 43.7% under the oracle.

The bootstrap 95% confidence interval for the historical-with-proxy FNR gap was 0.1522 to 0.2263. The paired difference against the oracle was 0.1447 (95% CI: 0.1118 to 0.1771). The paired difference against the historical-without-proxy model was 0.0985 (95% CI: 0.0697 to 0.1267).

Across 30 Monte Carlo seeds, the FNR gap was:

| Model | Mean | Standard deviation | Range |
|---|---:|---:|---:|
| Oracle | 0.0710 | 0.0168 | 0.0445 to 0.1086 |
| Historical without proxy | 0.0935 | 0.0178 | 0.0586 to 0.1350 |
| Historical with proxy | 0.2112 | 0.0169 | 0.1882 to 0.2524 |

The bootstrap interval and Monte Carlo distribution answer different questions. The bootstrap describes within-sample uncertainty for the default generated sample. Monte Carlo describes variation when the synthetic population is regenerated.

## Calibration result

| Model | ECE against `y_true` | ECE against `y_hist` |
|---|---:|---:|
| Oracle | 0.0166 | 0.1248 |
| Historical with proxy | 0.1098 | 0.0161 |
| Historical without proxy | 0.1069 | 0.0254 |

The historical-with-proxy model was well calibrated to historical decisions but poorly calibrated to true eligibility. Platt scaling fitted to `y_hist` improved calibration to historical decisions, with ECE falling from 0.0161 to 0.0124, but worsened calibration to true eligibility, with ECE rising from 0.1098 to 0.1211. Calibration to a biased target does not repair the target.

Group calibration shows the mechanism clearly. For Group B, the historical-with-proxy model under-predicted true eligibility. In the 0.2 to 0.3 predicted-probability bin, mean predicted probability was 0.2500 while mean observed true eligibility was 0.5144. In the lowest bin, mean predicted probability was 0.0438 while mean observed true eligibility was 0.1636.

## Reviewer policy result

| Policy | Switch rate | Final accuracy | RAIR | RSR | Overreliance | Underreliance | Final FNR gap | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Human only | 0.0000 | 0.6520 | 0.0000 | 1.0000 | 0.0000 | 1.0000 | −0.0420 | 1.000 |
| AI only | 0.3097 | 0.6983 | 1.0000 | 0.0000 | 1.0000 | 0.0000 | 0.1892 | 1.000 |
| Always follow AI | 0.3097 | 0.6983 | 1.0000 | 0.0000 | 1.0000 | 0.0000 | 0.1892 | 1.000 |
| Confidence sensitive | 0.1717 | 0.6997 | 0.6161 | 0.5291 | 0.4709 | 0.3839 | 0.1098 | 1.000 |
| Evidence checklist | 0.3060 | 0.7020 | 0.9972 | 0.0291 | 0.9709 | 0.0028 | 0.1812 | 1.000 |
| Uncertainty deferral | 0.2802 | 0.7334 on decided cases | 1.0000 | 0.0000 | 1.0000 | 0.0000 | 0.2441 on decided cases | 0.847 |

AI only and always follow AI produce the same final decisions. The first is the model benchmark; the second represents a reviewer who never overrides the model.

The evidence checklist gave the highest full-coverage accuracy, but it also showed extreme overreliance: RAIR was 0.9972 and RSR was only 0.0291. The confidence-sensitive policy had similar accuracy with more balanced reliance and a smaller final FNR gap. Uncertainty deferral improved accuracy on decided cases, but it deferred 918 of 6,000 cases, or 15.3%. Deferral was 16.5% for Group A and 14.1% for Group B. The FNR gap among decided cases was larger, at 0.2441. Deferral therefore changes which cases are counted and creates a separate workload and outcome question for deferred applicants.

## Ablation result

The automated ablations vary one dimension at a time around the default configuration.

- **Proxy strength:** the FNR gap was 0.0550 with no proxy correlation, 0.1892 with moderate proxy strength, and 0.3414 with strong proxy strength.
- **Proxy in model:** removing the proxy reduced the FNR gap from 0.1892 to 0.0907. The gap did not disappear because the biased label and measurement shift remained.
- **Measurement bias:** turning measurement bias off, by setting both the Group B documentation shift and documentation noise to zero, reduced the FNR gap from 0.1892 to 0.1239.
- **Historical-label penalty:** increasing the Group B penalty magnitude from 0.0 to 0.4, 0.8, and 1.2 changed the FNR gap from 0.1637 to 0.1801, 0.1892, and 0.1971.
- **Threshold:** raising the threshold from 0.40 to 0.50 and 0.60 changed the FNR gap from 0.1860 to 0.1892 and 0.2049.
- **Equal true base rates:** allowing the specified unequal base-rate shift gave an FNR gap of 0.1645. This changes the true population as well as the decision process, so it is not by itself a fairness improvement.
- **Reviewer trust:** in the confidence-sensitive policy, low trust gave RAIR 0.3165 and RSR 0.8443; medium trust gave RAIR 0.6161 and RSR 0.5291; high trust gave RAIR 0.9148 and RSR 0.1494.
- **Reviewer skill:** skill had a smaller effect than trust in the tested range. For the confidence-sensitive policy, RAIR was 0.6593 at low skill, 0.6161 at medium skill, and 0.6105 at high skill; RSR was 0.5236, 0.5291, and 0.5531.

These are one-at-a-time sensitivity results. They do not estimate interactions between mechanisms or parameter values in a real licensing system.

## Reproducibility

The final run produces 8 CSV tables in `results/tables/`, 5 PNG figures in `results/figures/`, and 40 passing tests.
