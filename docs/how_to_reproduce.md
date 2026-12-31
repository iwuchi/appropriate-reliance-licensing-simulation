# How to Reproduce

Reproduces the entire artifact — from clean checkout to all 8 CSVs, 5 PNGs,
and 40 passing tests — on any machine with Python ≥ 3.11.

## Prerequisites

- Python ≥ 3.11 (tested on 3.13)
- `git` (to clone the repo)
- ~200 MB disk for `.venv` and dependencies

## Step-by-step

    # 1. Clone the repo
    git clone https://github.com/iwuchi/appropriate-reliance-licensing-simulation.git
    cd appropriate-reliance-licensing-simulation

    # 2. Create and activate the virtual environment
    python -m venv .venv
    source .venv/bin/activate    # Linux/macOS
    # .venv\Scripts\activate     # Windows

    # 3. Confirm the Python is the venv's
    which python
    # Expected: .../appropriate-reliance-licensing-simulation/.venv/bin/python

    # 4. Install dependencies
    python -m pip install -r requirements.txt

    # 5. Install the package in editable mode
    python -m pip install -e .

    # 6. Confirm imports work
    python -c "import licensing_sim; print(licensing_sim.__file__)"
    # Expected: .../src/licensing_sim/__init__.py

    # 7. Run the test suite (40 tests)
    python -m pytest -q
    # Expected: 40 passed

    # 8. Run the full pipeline (single seed + bootstrap + MC + ablations + figures)
    python -m licensing_sim.run_experiment --config config/default.yaml
    # Expected: progress lines, then "Done. Tables in results/tables/, figures in results/figures/."

    # 9. Verify outputs
    ls results/tables/
    # Expected: 8 CSVs
    ls results/figures/
    # Expected: 5 PNGs

## Expected outputs

`results/tables/` (8 files):
- `model_performance.csv` — per-model, per-group accuracy / TPR / FNR / FPR / PPV / selection rate
- `fairness_gaps.csv` — per-model dp_diff / eo_diff / eod_diff / pp_diff / fnr_gap
- `calibration.csv` — per-model Brier / logloss / ECE, computed against both y_true and y_hist
- `calibration_by_group.csv` — calibration results separated by abstract group
- `reviewer_policies.csv` — per-policy switch / RAIR / RSR / overreliance / underreliance / deferral
- `bootstrap_ci.csv` — 1000-resample 95% CI for each fairness metric
- `mc_results.csv` — 30-seed Monte Carlo for each model (fnr_gap, dp_diff, eo_diff, pp_diff)
- `ablation_results.csv` — penalty, threshold, measurement-bias, proxy-strength, proxy-in-model, equal-base-rate, reviewer-skill, and reviewer-trust sweeps

`results/figures/` (5 files):
- `fairness_gaps_by_model.png` — bar chart of fnr_gap per model
- `reliability_hist_with_proxy_vs_ytrue.png` — reliability diagram vs truth
- `reliability_hist_with_proxy_vs_yhist.png` — reliability diagram vs label
- `rair_rsr_by_policy.png` — RAIR and RSR per policy
- `mc_fnr_gap_distribution.png` — boxplot of fnr_gap across 30 seeds

## Reproducibility guarantees

- **Fixed seed.** `config/default.yaml::project.seed: 12345` fixes the single-seed run. Changing it produces a different population — reproduce the published numbers only with this seed.
- **Monte Carlo seeds.** MC uses `12345 + i` for i = 0..29. Deterministic.
- **Bootstrap.** Uses `project.seed + 101` (12446 with the default config). Deterministic.
- **Main simulation parameters** live in `config/default.yaml`. Some structural choices remain in code, including the model feature sets, reviewer-policy rules, and seed offsets. Changing those code choices can change the results even when the config is unchanged.
- **No external data downloads.** Everything is generated locally from the seed. The pipeline works offline.

## Verifying that a fresh run matches this repo's committed CSVs

    # after running the pipeline
    git diff --stat results/
    # Expected: no diff if the committed CSVs were generated with the same seed,
    #           code, and package versions. Dependency versions are constrained
    #           by ranges rather than exact pins, so small numerical differences
    #           can occur across library versions.

## Rebuilding the summary document

After a pipeline rerun, refresh `docs/results_summary.md` by copying the
new CSV values into its tables. README and report should reference the
summary, not the CSVs directly.
