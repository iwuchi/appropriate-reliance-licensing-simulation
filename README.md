# Fairness, Calibration, and Appropriate Reliance in AI-Assisted Licence Eligibility Decisions: A Reproducible Simulation

**⚠️ READ FIRST — this is a synthetic methods artifact.**

- NOT a human-subject study
- NOT evidence about real Nigerian applicants, reviewers, or regulators
- NOT a deployable licensing system
- Groups A and B are **abstract** — not ethnicity, religion, region, gender, or any real population
- The "reviewer" is a **policy model**, not simulated human judgment. Its assumptions are stated and swept, not claimed as human behaviour.

## Research question

When historical licensing decisions contain group-related bias, how does that bias pass through an AI recommendation, and under what simulated reviewer policies does human oversight correct or amplify it?

## Status

Complete — Stages 1–7 implemented. One command regenerates every table and figure:

    python -m licensing_sim.run_experiment --config config/default.yaml

## Method (summary)

30,000 synthetic applicants (18k train / 6k val / 6k test). Six legitimate features drawn iid N(0,1) for both groups — equal true qualification distributions by construction. True eligibility `Y` is generated from a logistic model that excludes group membership. Three bias mechanisms are planted: (i) historical-label penalty of −0.8 log-odds for Group B; (ii) measurement bias on documentation (`documentation_observed = documentation_true − 0.35·is_group_b + noise`); (iii) a proxy correlated with group (Group B shifted −0.5) but not with true eligibility. `Y_hist` — the biased label a historical model trains on — is generated from a separate logistic model using `documentation_observed`, the proxy, and the Group B penalty. Three models are compared on the test split against `Y_true`: oracle (trained on `Y_true`, six observed legitimate features, no proxy), historical with proxy (trained on `Y_hist`, features plus proxy), historical without proxy (ablation). One thousand bootstrap resamples for CIs, 30 Monte Carlo seeds for population regeneration, two ablation sweeps, six reviewer policies.

## Main findings (single seed = 12345, threshold 0.50)

### Primary fairness metric — false-negative-rate gap (B − A) among truly eligible applicants

| Model | FNR gap | 95% bootstrap CI |
|---|---|---|
| Oracle | +0.0445 | — |
| Historical without proxy | +0.0916 | — |
| Historical with proxy | +0.2021 | [0.164, 0.238] |

The historical-with-proxy model wrongly rejects 55.5% of truly eligible Group B applicants vs 35.3% of Group A — a 20-percentage-point gap. Selection rate for Group B drops from 43.7% (oracle) to 26.5% (historical with proxy). The bias passes through all three channels.

### Calibration — the sophisticated finding

| Model | ECE vs `Y_true` | ECE vs `Y_hist` |
|---|---|---|
| Oracle | 0.0166 | 0.0999 |
| Historical with proxy | 0.0850 | 0.0187 |
| Historical without proxy | 0.0822 | 0.0234 |

The historical-with-proxy model is well calibrated to the biased label it was trained on and badly calibrated to the truth. The oracle shows the reverse. "Calibrated" is not a property of a model alone — it is a model-target pair.

### Reliance under reviewer policies

| Policy | Switch | RAIR | RSR | Over | Under | Defer |
|---|---|---|---|---|---|---|
| human_only | 0.000 | 0.000 | 1.000 | 0.000 | 1.000 | 0.000 |
| ai_only | 0.310 | 1.000 | 0.000 | 1.000 | 0.000 | 0.000 |
| always_follow_ai | 0.310 | 1.000 | 0.000 | 1.000 | 0.000 | 0.000 |
| confidence_sensitive | 0.157 | 0.575 | 0.586 | 0.414 | 0.425 | 0.000 |
| evidence_checklist | 0.188 | 0.614 | 0.386 | 0.614 | 0.386 | 0.000 |
| uncertainty_deferral | 0.280 | 1.000 | 0.000 | 1.000 | 0.000 | 0.179 |

RAIR (Relative AI Reliance) and RSR (Relative Self-Reliance) separate two distinct abilities: accepting correct advice and resisting wrong advice. Blind-follow has RAIR = 1 and RSR = 0. Ignore-AI has the reverse. The confidence-sensitive and checklist policies score moderately on both. The deferral policy defers ~18% of cases; deferral burden by group is not analysed here (limitation).

### Monte Carlo variability (30 seeds)

| Model | Mean | Std | Min | Max |
|---|---|---|---|---|
| Oracle | 0.071 | 0.017 | 0.045 | 0.109 |
| Historical without proxy | 0.096 | 0.019 | 0.063 | 0.132 |
| Historical with proxy | 0.226 | 0.018 | 0.199 | 0.271 |

The single-seed historical-with-proxy value (0.202) sits near the low end of the MC range. The MC mean (0.226) is the more defensible headline.

### Ablation — label-bias penalty magnitude, threshold 0.50

| Penalty magnitude | FNR gap | Selection gap |
|---|---|---|
| 0.0 | 0.165 | −0.159 |
| 0.4 | 0.188 | −0.158 |
| 0.8 | 0.202 | −0.155 |
| 1.2 | 0.206 | −0.155 |

FNR gap grows monotonically with the planted penalty. At penalty 0, the remaining gap of 0.165 is entirely from measurement-bias and proxy channels.

### Ablation — threshold

| Threshold | FNR gap | Selection gap |
|---|---|---|
| 0.40 | 0.181 | −0.180 |
| 0.50 | 0.202 | −0.155 |
| 0.60 | 0.219 | −0.150 |

Higher threshold → higher FNR gap but slightly narrower selection gap. Threshold choice is not neutral.

## How to run

    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    pip install -e .
    python -m licensing_sim.run_experiment --config config/default.yaml
    python -m pytest -q

Expected: 31 tests pass; `results/tables/` has 7 CSVs; `results/figures/` has 5 PNGs. Step-by-step walkthrough: `docs/how_to_reproduce.md`.

## Repository structure

    config/default.yaml            all tunable parameters
    docs/                          analysis_plan, data_dictionary, defense_notes,
                                   how_to_reproduce, limitations, portfolio_entry,
                                   references.bib, results_summary
    src/licensing_sim/             config, simulate, models, metrics, reviewer,
                                   plots, run_experiment
    tests/                         31 unit tests
    results/tables/                7 CSVs (generated)
    results/figures/               5 PNGs (generated)
    report/technical_report.md     4–6 page writeup

## Limitations (summary — full list in `docs/limitations.md`)

1. Synthetic. Every number is a property of the assumptions in `config/default.yaml`.
2. Reviewer is a policy model, not a person. `evidence_checklist` is stochastic partial-trust; `checklist_confidence_cutoff` is unused.
3. Groups A and B are abstract. No claim about any real population.
4. Oracle is a benchmark, not deployable. It requires `Y_true` as a training label.
5. Partial ablation coverage. Two dimensions swept; five specified in config.
6. Bootstrap vs Monte Carlo answer different questions.
7. Design iteration documented (Entry #8 of defense notes).
8. Proportionality untested.

## Ethical warning

This is a synthetic simulation. It does not, and cannot, demonstrate that any regulator, group, or licensing system is unfair. Anyone citing this artifact must cite it as a methods demonstration — a reproducible template for studying bias pass-through and reliance — not as empirical evidence about people.

## License

MIT — see `LICENSE`.

## Citation

See `CITATION.cff`.
