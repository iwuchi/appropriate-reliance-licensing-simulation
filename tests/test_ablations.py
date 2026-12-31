"""Smoke tests for the ablation functions using a small config."""
import copy

from licensing_sim.config import load_config
from licensing_sim.run_experiment import (
    run_ablation_measurement_bias,
    run_ablation_proxy_strength,
    run_ablation_proxy_in_model,
    run_ablation_equal_true_base_rates,
    run_ablation_reviewer_skill,
    run_ablation_reviewer_trust,
    run_bootstrap_block,
)


def small_cfg():
    cfg = copy.deepcopy(load_config("config/default.yaml"))
    cfg["data"]["n_train"] = 600
    cfg["data"]["n_validation"] = 200
    cfg["data"]["n_test"] = 200
    cfg["uncertainty"]["bootstrap_resamples"] = 5
    cfg["ablations"]["measurement_bias"] = [False, True]
    cfg["ablations"]["proxy_strength"] = ["none", "strong"]
    cfg["ablations"]["proxy_in_model"] = [True, False]
    cfg["ablations"]["equal_true_base_rates"] = [True, False]
    cfg["ablations"]["reviewer_skill"] = ["low", "high"]
    cfg["ablations"]["reviewer_trust"] = ["low", "high"]
    return cfg


def test_all_ablation_functions_return_rows():
    cfg = small_cfg()
    frames = [
        run_ablation_measurement_bias(cfg),
        run_ablation_proxy_strength(cfg),
        run_ablation_proxy_in_model(cfg),
        run_ablation_equal_true_base_rates(cfg),
        run_ablation_reviewer_skill(cfg),
        run_ablation_reviewer_trust(cfg),
    ]
    for frame in frames:
        assert len(frame) == 2
        assert "fnr_gap" in frame.columns
        assert "rair_evidence_checklist" in frame.columns

def test_joint_bootstrap_returns_paired_differences():
    cfg = small_cfg()
    boot = run_bootstrap_block(cfg)
    assert "fnr_gap_diff" in set(boot["metric"])
    assert "with_proxy_minus_oracle" in set(boot["model_or_policy"])
    assert (boot["n_boot"] == 5).all()