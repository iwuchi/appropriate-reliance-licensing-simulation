"""One command regenerates all tables, figures, and results.

Usage:
    python -m licensing_sim.run_experiment --config config/default.yaml
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
import numpy as np
import pandas as pd

from .config import load_config
from .simulate import simulate
from .models import (
    ORACLE_FEATURES, HISTORICAL_FEATURES_WITH_PROXY, HISTORICAL_FEATURES_NO_PROXY,
    fit_oracle, fit_historical_with_proxy, fit_historical_without_proxy, predict_proba,
    fit_platt_scaler, apply_platt_scaler,
)
from .metrics import (
    confusion_binary, tpr, fnr, fpr, tnr, ppv, npv, accuracy, balanced_accuracy,
    demographic_parity_difference, equal_opportunity_difference,
    equalized_odds_difference, predictive_parity_difference, fnr_gap,
    brier_score, log_loss_safe, expected_calibration_error, reliance_metrics,
    calibration_intercept_slope, calibration_by_group,
)
from .reviewer import generate_reviewer_initial, simulate_all_policies
from .plots import (
    plot_fairness_gaps, plot_reliability, plot_rair_rsr, plot_mc_distribution,
)


def _group_metrics(y_true, y_pred, group):
    out = {}
    for g in ["A", "B"]:
        m = group == g
        cm = confusion_binary(y_true[m], y_pred[m])
        out[g] = {
            "n": int(m.sum()),
            "accuracy": accuracy(cm),
            "balanced_accuracy": balanced_accuracy(cm),
            "tpr": tpr(cm), "fnr": fnr(cm), "fpr": fpr(cm), "tnr": tnr(cm),
            "ppv": ppv(cm), "npv": npv(cm),
            "selection_rate": float(np.mean(y_pred[m])) if m.sum() > 0 else float("nan"),
        }
    return out


def run_single_seed(cfg: dict, seed: int | None = None):
    if seed is None:
        seed = int(cfg["project"]["seed"])
    df = simulate(cfg, seed=seed)
    train = df[df["split"] == "train"]
    val = df[df["split"] == "val"]
    test = df[df["split"] == "test"]

    fits = [
        ("oracle", fit_oracle(train), ORACLE_FEATURES),
        ("historical_with_proxy", fit_historical_with_proxy(train), HISTORICAL_FEATURES_WITH_PROXY),
        ("historical_without_proxy", fit_historical_without_proxy(train), HISTORICAL_FEATURES_NO_PROXY),
    ]
    threshold = float(cfg["models"]["primary_threshold"])
    y_true = test["y_true"].to_numpy()
    y_hist = test["y_hist"].to_numpy()
    group = test["group"].to_numpy()

    model_results = {}
    for name, model, feats in fits:
        proba = predict_proba(model, test, feats)
        proba_val = predict_proba(model, val, feats)
        calibration_target = "y_true" if name == "oracle" else "y_hist"
        platt = fit_platt_scaler(proba_val, val[calibration_target].to_numpy())
        proba_calibrated = apply_platt_scaler(platt, proba)
        cal_true = calibration_intercept_slope(y_true, proba)
        cal_hist = calibration_intercept_slope(y_hist, proba)
        y_pred = (proba >= threshold).astype(int)
        model_results[name] = {
            "proba": proba,
            "group": _group_metrics(y_true, y_pred, group),
            "fairness": {
                "dp_diff": demographic_parity_difference(y_pred, group),
                "eo_diff": equal_opportunity_difference(y_true, y_pred, group),
                "eod_diff": equalized_odds_difference(y_true, y_pred, group),
                "pp_diff": predictive_parity_difference(y_true, y_pred, group),
                "fnr_gap": fnr_gap(y_true, y_pred, group),
            },
            "calibration": {
                "calibration_fit_target": calibration_target,
                "brier_vs_ytrue": brier_score(y_true, proba),
                "logloss_vs_ytrue": log_loss_safe(y_true, proba),
                "ece_vs_ytrue": expected_calibration_error(y_true, proba),
                "cal_intercept_vs_ytrue": cal_true["intercept"],
                "cal_slope_vs_ytrue": cal_true["slope"],
                "brier_vs_yhist": brier_score(y_hist, proba),
                "logloss_vs_yhist": log_loss_safe(y_hist, proba),
                "ece_vs_yhist": expected_calibration_error(y_hist, proba),
                "cal_intercept_vs_yhist": cal_hist["intercept"],
                "cal_slope_vs_yhist": cal_hist["slope"],
                "brier_calibrated_vs_ytrue": brier_score(y_true, proba_calibrated),
                "logloss_calibrated_vs_ytrue": log_loss_safe(y_true, proba_calibrated),
                "ece_calibrated_vs_ytrue": expected_calibration_error(y_true, proba_calibrated),
                "brier_calibrated_vs_yhist": brier_score(y_hist, proba_calibrated),
                "logloss_calibrated_vs_yhist": log_loss_safe(y_hist, proba_calibrated),
                "ece_calibrated_vs_yhist": expected_calibration_error(y_hist, proba_calibrated),
            },
            "proba_calibrated": proba_calibrated,
        }

    proba_primary = model_results["historical_with_proxy"]["proba"]
    rng_h = np.random.default_rng(seed + 7)
    test_h = test.copy()
    test_h["h_initial"] = generate_reviewer_initial(test_h, cfg, rng_h)
    rng_p = np.random.default_rng(seed + 13)
    test_p = simulate_all_policies(test_h, proba_primary, cfg, rng_p)

    y_hat = (proba_primary >= threshold).astype(int)
    policy_results = {}
    for policy in cfg["reviewer"]["policies"]:
        f = test_p[f"f_final_{policy}"].to_numpy()
        d = test_p[f"deferred_{policy}"].to_numpy()
        decided = d == 0
        r = reliance_metrics(
            y_true, test_h["h_initial"].to_numpy(), f, y_hat, deferred=d,
        )
        r["final_accuracy"] = (
            float((f[decided] == y_true[decided]).mean()) if decided.sum() > 0 else float("nan")
        )
        r["defer_rate_group_a"] = float(d[group == "A"].mean())
        r["defer_rate_group_b"] = float(d[group == "B"].mean())
        r["defer_rate_gap_b_minus_a"] = r["defer_rate_group_b"] - r["defer_rate_group_a"]
        r["final_fnr_gap_decided"] = (
            fnr_gap(y_true[decided], f[decided], group[decided])
            if decided.sum() > 0 else float("nan")
        )
        policy_results[policy] = r

    return {
        "model_results": {k: {"group": v["group"], "fairness": v["fairness"],
                              "calibration": v["calibration"]} for k, v in model_results.items()},
        "policy_results": policy_results,
        "y_test": y_true, "y_hist_test": y_hist, "group_test": group,
        "proba_primary": proba_primary, "seed": seed,
        "proba_by_model": {k: v["proba"] for k, v in model_results.items()},
        "h_initial": test_h["h_initial"].to_numpy(),
        "policy_final": {
            p: test_p[f"f_final_{p}"].to_numpy() for p in cfg["reviewer"]["policies"]
        },
        "policy_deferred": {
            p: test_p[f"deferred_{p}"].to_numpy() for p in cfg["reviewer"]["policies"]
        },
    }


def _bootstrap_summary(point, samples, ci_level):
    lo = float(np.nanpercentile(samples, (1 - ci_level) / 2 * 100))
    hi = float(np.nanpercentile(samples, (1 + ci_level) / 2 * 100))
    return float(point), lo, hi


def run_bootstrap_block(cfg: dict) -> pd.DataFrame:
    """Joint bootstrap: one resampled row set for every metric in a replicate."""
    res = run_single_seed(cfg)
    y_true = res["y_test"]
    y_hist = res["y_hist_test"]
    group = res["group_test"]
    threshold = float(cfg["models"]["primary_threshold"])
    proba_by_model = res["proba_by_model"]
    y_pred_by_model = {
        name: (proba >= threshold).astype(int)
        for name, proba in proba_by_model.items()
    }
    proba_primary = res["proba_primary"]
    y_pred_primary = y_pred_by_model["historical_with_proxy"]
    y_hat = y_pred_primary
    h = res["h_initial"]

    def metrics_for(idx):
        yt = y_true[idx]
        yh = y_hist[idx]
        g = group[idx]
        out = {}
        for name, y_pred in y_pred_by_model.items():
            out[f"fnr_gap:{name}"] = fnr_gap(yt, y_pred[idx], g)
        out["dp_diff:historical_with_proxy"] = demographic_parity_difference(y_pred_primary[idx], g)
        out["eo_diff:historical_with_proxy"] = equal_opportunity_difference(yt, y_pred_primary[idx], g)
        out["eod_diff:historical_with_proxy"] = equalized_odds_difference(yt, y_pred_primary[idx], g)
        out["pp_diff:historical_with_proxy"] = predictive_parity_difference(yt, y_pred_primary[idx], g)
        out["ece_vs_ytrue:historical_with_proxy"] = expected_calibration_error(yt, proba_primary[idx])
        out["ece_vs_yhist:historical_with_proxy"] = expected_calibration_error(yh, proba_primary[idx])
        out["fnr_gap_diff:with_proxy_minus_oracle"] = (
            out["fnr_gap:historical_with_proxy"] - out["fnr_gap:oracle"]
        )
        out["fnr_gap_diff:with_proxy_minus_without_proxy"] = (
            out["fnr_gap:historical_with_proxy"] - out["fnr_gap:historical_without_proxy"]
        )
        for policy in ["evidence_checklist", "uncertainty_deferral"]:
            r = reliance_metrics(
                yt, h[idx], res["policy_final"][policy][idx], y_hat[idx],
                deferred=res["policy_deferred"][policy][idx],
            )
            out[f"rair:{policy}"] = r["rair"]
            out[f"rsr:{policy}"] = r["rsr"]
            out[f"defer_rate:{policy}"] = r["defer_rate"]
        return out

    n = len(y_true)
    point = metrics_for(np.arange(n))
    n_boot = int(cfg["uncertainty"]["bootstrap_resamples"])
    ci = float(cfg["uncertainty"]["ci_level"])
    rng = np.random.default_rng(int(cfg["project"]["seed"]) + 101)
    samples = {name: np.empty(n_boot) for name in point}
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        vals = metrics_for(idx)
        for name, value in vals.items():
            samples[name][i] = value

    rows = []
    for name, pt in point.items():
        metric, model_or_policy = name.split(":", 1)
        point_value, lo, hi = _bootstrap_summary(pt, samples[name], ci)
        rows.append({
            "metric": metric,
            "model_or_policy": model_or_policy,
            "point": point_value,
            "ci_lo": lo,
            "ci_hi": hi,
            "n_boot": n_boot,
            "ci_level": ci,
            "n_group_a": int((group == "A").sum()),
            "n_group_b": int((group == "B").sum()),
        })
    return pd.DataFrame(rows)


def run_monte_carlo(cfg: dict) -> pd.DataFrame:
    n_seeds = int(cfg["uncertainty"]["monte_carlo_seeds"])
    base_seed = int(cfg["project"]["seed"])
    rows = []
    for i in range(n_seeds):
        seed = base_seed + i
        res = run_single_seed(cfg, seed=seed)
        for name, mr in res["model_results"].items():
            rows.append({
                "seed": seed, "model": name,
                "fnr_gap": mr["fairness"]["fnr_gap"],
                "dp_diff": mr["fairness"]["dp_diff"],
                "eo_diff": mr["fairness"]["eo_diff"],
                "pp_diff": mr["fairness"]["pp_diff"],
            })
    return pd.DataFrame(rows)

def _ablation_row(ablation, value, res=None, model_name="historical_with_proxy", fairness=None):
    if fairness is None:
        fairness = res["model_results"][model_name]["fairness"]
    row = {
        "ablation": ablation,
        "value": value,
        "model": model_name,
        "fnr_gap": fairness["fnr_gap"],
        "dp_diff": fairness["dp_diff"],
        "eo_diff": fairness["eo_diff"],
        "eod_diff": fairness["eod_diff"],
        "pp_diff": fairness["pp_diff"],
    }
    if res is None:
        row.update({
            "rair_confidence_sensitive": float("nan"),
            "rsr_confidence_sensitive": float("nan"),
            "rair_evidence_checklist": float("nan"),
            "rsr_evidence_checklist": float("nan"),
            "defer_rate_uncertainty_deferral": float("nan"),
            "defer_rate_gap_b_minus_a": float("nan"),
        })
    else:
        pol = res["policy_results"]
        row.update({
            "rair_confidence_sensitive": pol["confidence_sensitive"]["rair"],
            "rsr_confidence_sensitive": pol["confidence_sensitive"]["rsr"],
            "rair_evidence_checklist": pol["evidence_checklist"]["rair"],
            "rsr_evidence_checklist": pol["evidence_checklist"]["rsr"],
            "defer_rate_uncertainty_deferral": pol["uncertainty_deferral"]["defer_rate"],
            "defer_rate_gap_b_minus_a": pol["uncertainty_deferral"]["defer_rate_gap_b_minus_a"],
        })
    return row

def run_ablation_penalty(cfg: dict) -> pd.DataFrame:
    """Sweep historical_decision.group_b_penalty over config list.

    The ablation list gives PENALTY MAGNITUDE (positive). The DGP expects
    a signed log-odds coefficient where negative = penalty against B. So
    we negate on the way in.
    """
    rows = []
    for penalty_magnitude in cfg["ablations"]["historical_group_b_penalty"]:
        new_cfg = copy.deepcopy(cfg)
        new_cfg["historical_decision"]["group_b_penalty"] = -float(penalty_magnitude)
        res = run_single_seed(new_cfg)
        rows.append(_ablation_row("group_b_penalty", float(penalty_magnitude), res=res))
    return pd.DataFrame(rows)

def run_ablation_threshold(cfg: dict) -> pd.DataFrame:
    """Sweep primary threshold over config list (holds model fits constant)."""
    df = simulate(cfg)
    train = df[df["split"] == "train"]
    test = df[df["split"] == "test"]
    model = fit_historical_with_proxy(train)
    proba = predict_proba(model, test, HISTORICAL_FEATURES_WITH_PROXY)
    y_true = test["y_true"].to_numpy()
    group = test["group"].to_numpy()
    rows = []
    for t in cfg["ablations"]["threshold"]:
        y_pred = (proba >= float(t)).astype(int)
        fairness = {
            "fnr_gap": fnr_gap(y_true, y_pred, group),
            "dp_diff": demographic_parity_difference(y_pred, group),
            "eo_diff": equal_opportunity_difference(y_true, y_pred, group),
            "eod_diff": equalized_odds_difference(y_true, y_pred, group),
            "pp_diff": predictive_parity_difference(y_true, y_pred, group),
        }
        rows.append(_ablation_row("threshold", float(t), fairness=fairness))
    return pd.DataFrame(rows)

def run_ablation_measurement_bias(cfg: dict) -> pd.DataFrame:
    rows = []
    for value in cfg["ablations"]["measurement_bias"]:
        new_cfg = copy.deepcopy(cfg)
        if not value:
            new_cfg["measurement_bias"]["documentation_shift_group_b"] = 0.0
            new_cfg["measurement_bias"]["documentation_noise_sd"] = 0.0
        res = run_single_seed(new_cfg)
        rows.append(_ablation_row("measurement_bias", bool(value), res=res))
    return pd.DataFrame(rows)


def run_ablation_proxy_strength(cfg: dict) -> pd.DataFrame:
    rows = []
    for value in cfg["ablations"]["proxy_strength"]:
        new_cfg = copy.deepcopy(cfg)
        settings = cfg["ablation_values"]["proxy_strength"][value]
        new_cfg["proxy"]["strength"] = value
        new_cfg["proxy"]["group_b_shift"] = float(settings["group_b_shift"])
        new_cfg["proxy"]["noise_sd"] = float(settings["noise_sd"])
        res = run_single_seed(new_cfg)
        rows.append(_ablation_row("proxy_strength", value, res=res))
    return pd.DataFrame(rows)


def run_ablation_proxy_in_model(cfg: dict) -> pd.DataFrame:
    res = run_single_seed(cfg)
    rows = []
    for value in cfg["ablations"]["proxy_in_model"]:
        model_name = "historical_with_proxy" if value else "historical_without_proxy"
        if value:
            rows.append(_ablation_row("proxy_in_model", bool(value), res=res, model_name=model_name))
        else:
            fairness = res["model_results"][model_name]["fairness"]
            rows.append(_ablation_row("proxy_in_model", bool(value), fairness=fairness, model_name=model_name))
    return pd.DataFrame(rows)

def run_ablation_equal_true_base_rates(cfg: dict) -> pd.DataFrame:
    rows = []
    for value in cfg["ablations"]["equal_true_base_rates"]:
        new_cfg = copy.deepcopy(cfg)
        new_cfg["data"]["equal_true_base_rates"] = bool(value)
        res = run_single_seed(new_cfg)
        rows.append(_ablation_row("equal_true_base_rates", bool(value), res=res))
    return pd.DataFrame(rows)


def run_ablation_reviewer_skill(cfg: dict) -> pd.DataFrame:
    rows = []
    for value in cfg["ablations"]["reviewer_skill"]:
        new_cfg = copy.deepcopy(cfg)
        new_cfg["reviewer"]["skill_noise_sd"] = float(
            cfg["ablation_values"]["reviewer_skill_noise_sd"][value]
        )
        res = run_single_seed(new_cfg)
        rows.append(_ablation_row("reviewer_skill", value, res=res))
    return pd.DataFrame(rows)


def run_ablation_reviewer_trust(cfg: dict) -> pd.DataFrame:
    rows = []
    for value in cfg["ablations"]["reviewer_trust"]:
        new_cfg = copy.deepcopy(cfg)
        new_cfg["reviewer"]["trust_ai"] = float(
            cfg["ablation_values"]["reviewer_trust_ai"][value]
        )
        res = run_single_seed(new_cfg)
        rows.append(_ablation_row("reviewer_trust", value, res=res))
    return pd.DataFrame(rows)


def main(cfg_path: str = "config/default.yaml") -> None:
    cfg = load_config(cfg_path)
    out_tables = Path("results/tables"); out_tables.mkdir(parents=True, exist_ok=True)
    out_figs = Path("results/figures"); out_figs.mkdir(parents=True, exist_ok=True)

    print("== Single-seed pipeline ==")
    res = run_single_seed(cfg)

    perf_rows = []
    for name, mr in res["model_results"].items():
        for g, gm in mr["group"].items():
            perf_rows.append({"model": name, "group": g, **gm})
    pd.DataFrame(perf_rows).to_csv(out_tables / "model_performance.csv", index=False)

    fair_rows = [{"model": name, **mr["fairness"]} for name, mr in res["model_results"].items()]
    pd.DataFrame(fair_rows).to_csv(out_tables / "fairness_gaps.csv", index=False)

    cal_rows = [{"model": name, **mr["calibration"]} for name, mr in res["model_results"].items()]
    pd.DataFrame(cal_rows).to_csv(out_tables / "calibration.csv", index=False)

    cal_group_frames = []
    for target_name, target_values in [("y_true", res["y_test"]), ("y_hist", res["y_hist_test"])]:
        frame = calibration_by_group(target_values, res["proba_primary"], res["group_test"])
        frame.insert(0, "target", target_name)
        frame.insert(0, "model", "historical_with_proxy")
        cal_group_frames.append(frame)
    pd.concat(cal_group_frames, ignore_index=True).to_csv(
        out_tables / "calibration_by_group.csv", index=False
    )

    pol_rows = [{"policy": p, **r} for p, r in res["policy_results"].items()]
    pd.DataFrame(pol_rows).to_csv(out_tables / "reviewer_policies.csv", index=False)

    print(f"== Bootstrap ({cfg['uncertainty']['bootstrap_resamples']} resamples) ==")
    boot_df = run_bootstrap_block(cfg)
    boot_df.to_csv(out_tables / "bootstrap_ci.csv", index=False)

    print(f"== Monte Carlo ({cfg['uncertainty']['monte_carlo_seeds']} seeds) ==")
    mc_df = run_monte_carlo(cfg)
    mc_df.to_csv(out_tables / "mc_results.csv", index=False)

    print("== Ablations ==")
    ablation_frames = [
        run_ablation_penalty(cfg),
        run_ablation_threshold(cfg),
        run_ablation_measurement_bias(cfg),
        run_ablation_proxy_strength(cfg),
        run_ablation_proxy_in_model(cfg),
        run_ablation_equal_true_base_rates(cfg),
        run_ablation_reviewer_skill(cfg),
        run_ablation_reviewer_trust(cfg),
    ]
    pd.concat(ablation_frames, ignore_index=True).to_csv(
        out_tables / "ablation_results.csv", index=False
    )

    print("== Figures ==")
    plot_fairness_gaps(pd.DataFrame(fair_rows), str(out_figs / "fairness_gaps_by_model.png"), threshold=float(cfg["models"]["primary_threshold"]))
    plot_reliability(
        res["y_test"], res["proba_primary"],
        str(out_figs / "reliability_hist_with_proxy_vs_ytrue.png"),
        "Reliability: historical_with_proxy vs y_true",
    )
    plot_reliability(
        res["y_hist_test"], res["proba_primary"],
        str(out_figs / "reliability_hist_with_proxy_vs_yhist.png"),
        "Reliability: historical_with_proxy vs y_hist",
    )
    plot_rair_rsr(pd.DataFrame(pol_rows), str(out_figs / "rair_rsr_by_policy.png"))
    plot_mc_distribution(mc_df, str(out_figs / "mc_fnr_gap_distribution.png"), n_seeds=int(cfg["uncertainty"]["monte_carlo_seeds"]))

    print("Done. Tables in results/tables/, figures in results/figures/.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/default.yaml")
    args = parser.parse_args()
    main(args.config)
