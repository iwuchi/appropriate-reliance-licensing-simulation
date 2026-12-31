# Fairness, Calibration, and Appropriate Reliance in AI-Assisted Licence Eligibility Decisions: A Reproducible Simulation

**Read first: this is a synthetic methods artifact.**

- It is not a human-subject study.
- It is not evidence about real Nigerian applicants, reviewers, or regulators.
- It is not a deployable licensing system.
- Groups A and B are abstract. They do not represent ethnicity, religion, region, gender, or any real population.
- The reviewer is a policy model, not simulated human judgment. Its assumptions are stated in the configuration and varied in ablations.

## Research question

When historical licensing decisions contain group-related bias, how does that bias pass through an AI recommendation, and under what simulated reviewer policies does human oversight correct or amplify it?

## Status

Complete. One command regenerates the tables and figures:

    python -m licensing_sim.run_experiment --config config/default.yaml

The final run produces 8 CSV tables, 5 PNG figures, and 40 passing tests.

## Method summary

The simulation generates 30,000 synthetic applicants, split into 18,000 training, 6,000 validation, and 6,000 test cases. Six legitimate features are drawn from the same distribution for both groups, so true qualification distributions are equal by construction in the default configuration. True eligibility, `y_true`, is generated from a logistic model that excludes group membership.

Three bias mechanisms are planted:

1. A historical-label penalty of −0.8 log-odds for Group B.
2. Measurement bias in recorded documentation: `documentation_observed = documentation_true − 0.35 × is_group_b + noise`.
3. A proxy correlated with group membership but unrelated to true eligibility. Group B is shifted by −0.5 on the proxy in the default configuration.

The historical label, `y_hist`, uses the same legitimate-feature weights as true eligibility, except that `documentation_true` is replaced by `documentation_observed`, and the proxy term and Group B penalty are added. Three logistic-regression models are compared against `y_true` on the test split:

- **Oracle:** trained on `y_true`, using six observed legitimate features and no proxy.
- **Historical with proxy:** trained on `y_hist`, using the six observed legitimate features plus the proxy.
- **Historical without proxy:** trained on `y_hist`, with the proxy removed.

The analysis uses 1,000 bootstrap resamples, 30 Monte Carlo seeds, eight one-at-a-time ablation dimensions, and six reviewer-policy rows.

## Main findings

Results below use the default seed, 12345, and a threshold of 0.50 unless stated otherwise.

### Fairness gap

The primary metric is the false-negative-rate gap, Group B minus Group A, among truly eligible applicants.

| Model | Group A FNR | Group B FNR | FNR gap | 95% bootstrap CI |
|---|---:|---:|---:|---:|
| Oracle | 0.2465 | 0.2911 | 0.0445 | 0.0126 to 0.0775 |
| Historical without proxy | 0.4325 | 0.5232 | 0.0907 | 0.0538 to 0.1284 |
| Historical with proxy | 0.3880 | 0.5773 | 0.1892 | 0.1522 to 0.2263 |

The historical-with-proxy model rejected 57.7% of truly eligible Group B applicants and 38.8% of truly eligible Group A applicants. Removing the proxy reduced the gap but did not remove it, because the biased historical label and measurement shift remained.

Across 30 Monte Carlo seeds, the mean FNR gap was 0.0710 for the oracle, 0.0935 for the historical-without-proxy model, and 0.2112 for the historical-with-proxy model. The bootstrap interval describes within-sample uncertainty; Monte Carlo describes population-regeneration uncertainty.

### Calibration

| Model | ECE against `y_true` | ECE against `y_hist` |
|---|---:|---:|
| Oracle | 0.0166 | 0.1248 |
| Historical with proxy | 0.1098 | 0.0161 |
| Historical without proxy | 0.1069 | 0.0254 |

The historical-with-proxy model was well calibrated to the biased label it was trained on and badly miscalibrated to true eligibility. The oracle showed the reverse pattern. Calibration is therefore a property of a model-target pair, not of a model alone.

Platt scaling fitted to `y_hist` improved ECE against `y_hist` from 0.0161 to 0.0124 but worsened ECE against `y_true` from 0.1098 to 0.1211. Recalibration to a biased target does not repair that target.

### Reviewer policies

RAIR measures accepting correct AI advice when the reviewer was initially wrong. RSR measures resisting wrong AI advice when the reviewer was initially right.

| Policy | Switch rate | RAIR | RSR | Overreliance | Underreliance | Deferral | Final FNR gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| Human only | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 1.0000 | 0.0000 | −0.0420 |
| AI only | 0.3097 | 1.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.1892 |
| Always follow AI | 0.3097 | 1.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.1892 |
| Confidence sensitive | 0.1717 | 0.6161 | 0.5291 | 0.4709 | 0.3839 | 0.0000 | 0.1098 |
| Evidence checklist | 0.3060 | 0.9972 | 0.0291 | 0.9709 | 0.0028 | 0.0000 | 0.1812 |
| Uncertainty deferral | 0.2802 | 1.0000 | 0.0000 | 1.0000 | 0.0000 | 0.1530 | 0.2441 on decided cases |

AI only and always follow AI produce the same final decisions. The confidence-sensitive policy was the most balanced. The evidence-checklist policy, as specified, behaved almost like blind following despite having the highest full-coverage accuracy, 0.7020. Uncertainty deferral reached 0.7334 accuracy on decided cases, but coverage fell to 0.847 and the decided-case FNR gap rose to 0.2441.

### Ablations

Eight dimensions were varied one at a time: historical-label penalty, threshold, measurement bias, proxy strength, proxy inclusion, equal true base rates, reviewer skill, and reviewer trust.

Within the tested ranges, proxy strength had the largest effect. The FNR gap was 0.0550 with no proxy correlation, 0.1892 at the default moderate setting, and 0.3414 at the strong setting. Turning measurement bias off, by setting both the Group B documentation shift and documentation noise to zero, reduced the gap to 0.1239. Increasing the historical-label penalty magnitude from 0.0 to 1.2 increased the gap from 0.1637 to 0.1971. Raising the threshold from 0.40 to 0.60 increased the gap from 0.1860 to 0.2049.

Reviewer trust strongly changed confidence-sensitive reliance. From low to high trust, RAIR rose from 0.3165 to 0.9148 while RSR fell from 0.8443 to 0.1494.

Full numbers are in `docs/results_summary.md`.

## How to run

    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    pip install -e .
    python -m licensing_sim.run_experiment --config config/default.yaml
    python -m pytest -q

Expected: 40 tests pass; `results/tables/` contains 8 CSVs; `results/figures/` contains 5 PNGs. A step-by-step walkthrough is in `docs/how_to_reproduce.md`.

## Repository structure

    config/default.yaml            main simulation parameters
    docs/                          analysis plan, data dictionary, defense notes,
                                   how to reproduce, limitations, portfolio entry,
                                   references, results summary
    src/licensing_sim/             config, simulate, models, metrics, reviewer,
                                   plots, run_experiment
    tests/                         40 unit tests
    results/tables/                8 CSVs, generated
    results/figures/               5 PNGs, generated
    report/technical_report.md     technical writeup

## Limitations

1. The simulation is synthetic. Every number depends on the assumptions in `config/default.yaml`.
2. The reviewer is a stylised policy model, not a person. Real reliance requires a human-subjects study.
3. Groups A and B are abstract. No claim is made about any real population.
4. The oracle is a benchmark, not a deployable model, because it is trained on latent true eligibility.
5. Ablations vary one dimension at a time. Interactions between mechanisms are not estimated.
6. Bootstrap and Monte Carlo uncertainty answer different questions.
7. Design corrections are documented in `docs/defense_notes.md`, including the proxy-direction error and ablation sign error.
8. Effect sizes depend on the chosen parameter magnitudes. They are not estimates for a real licensing system.
9. Deferred-case outcomes, including delay, cost, and final approval, are not modelled.

The full list is in `docs/limitations.md`.

## Ethical warning

This is a synthetic simulation. It does not demonstrate that any regulator, group, reviewer, or licensing system is unfair. It should be cited as a methods demonstration: a reproducible template for studying how bias can pass from historical labels and measured features through a model and reviewer policy.

## License

MIT. See `LICENSE`.

## Citation

See `CITATION.cff`.
