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
)
from .metrics import (
    confusion_binary, tpr, fnr, fpr, tnr, ppv, npv, accuracy, balanced_accuracy,
    demographic_parity_difference, equal_opportunity_difference,
    equalized_odds_difference, predictive_parity_difference, fnr_gap,
    brier_score, log_loss_safe, expected_calibration_error, reliance_metrics,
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
                "brier_vs_ytrue": brier_score(y_true, proba),
                "logloss_vs_ytrue": log_loss_safe(y_true, proba),
                "ece_vs_ytrue": expected_calibration_error(y_true, proba),
                "brier_vs_yhist": brier_score(y_hist, proba),
                "logloss_vs_yhist": log_loss_safe(y_hist, proba),
                "ece_vs_yhist": expected_calibration_error(y_hist, proba),
            },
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
            y_true[decided], test_h["h_initial"].to_numpy()[decided],
            f[decided], y_hat[decided],
        )
        r["defer_rate"] = float(d.mean())
        r["final_accuracy"] = (
            float((f[decided] == y_true[decided]).mean()) if decided.sum() > 0 else float("nan")
        )
        policy_results[policy] = r

    return {
        "model_results": {k: {"group": v["group"], "fairness": v["fairness"],
                              "calibration": v["calibration"]} for k, v in model_results.items()},
        "policy_results": policy_results,
        "y_test": y_true, "y_hist_test": y_hist, "group_test": group,
        "proba_primary": proba_primary, "seed": seed,
    }


def bootstrap_ci(y_true, y_pred, group, metric_fn, n_resamples, ci_level, seed=0):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    point = float(metric_fn(y_true, y_pred, group))
    samples = np.empty(n_resamples)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        samples[i] = metric_fn(y_true[idx], y_pred[idx], group[idx])
    lo = float(np.nanpercentile(samples, (1 - ci_level) / 2 * 100))
    hi = float(np.nanpercentile(samples, (1 + ci_level) / 2 * 100))
    return point, lo, hi


def run_bootstrap_block(cfg: dict) -> pd.DataFrame:
    df = simulate(cfg)
    train = df[df["split"] == "train"]
    test = df[df["split"] == "test"]
    model = fit_historical_with_proxy(train)
    proba = predict_proba(model, test, HISTORICAL_FEATURES_WITH_PROXY)
    y_pred = (proba >= cfg["models"]["primary_threshold"]).astype(int)
    y_true = test["y_true"].to_numpy()
    group = test["group"].to_numpy()

    n_boot = int(cfg["uncertainty"]["bootstrap_resamples"])
    ci = float(cfg["uncertainty"]["ci_level"])
    rows = []
    for name, fn in [
        ("fnr_gap", fnr_gap),
        ("dp_diff", lambda yt, yp, g: demographic_parity_difference(yp, g)),
        ("eo_diff", equal_opportunity_difference),
        ("eod_diff", equalized_odds_difference),
        ("pp_diff", predictive_parity_difference),
    ]:
        pt, lo, hi = bootstrap_ci(y_true, y_pred, group, fn, n_boot, ci)
        rows.append({
            "metric": name, "point": pt, "ci_lo": lo, "ci_hi": hi,
            "n_boot": n_boot, "ci_level": ci,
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
        mr = res["model_results"]["historical_with_proxy"]
        rows.append({
            "ablation": "group_b_penalty",
            "value": float(penalty_magnitude),
            "fnr_gap": mr["fairness"]["fnr_gap"],
            "dp_diff": mr["fairness"]["dp_diff"],
            "eo_diff": mr["fairness"]["eo_diff"],
        })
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
        rows.append({
            "ablation": "threshold", "value": float(t),
            "fnr_gap": fnr_gap(y_true, y_pred, group),
            "dp_diff": demographic_parity_difference(y_pred, group),
            "eo_diff": equal_opportunity_difference(y_true, y_pred, group),
        })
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

    pol_rows = [{"policy": p, **r} for p, r in res["policy_results"].items()]
    pd.DataFrame(pol_rows).to_csv(out_tables / "reviewer_policies.csv", index=False)

    print("== Bootstrap (1000 resamples) ==")
    boot_df = run_bootstrap_block(cfg)
    boot_df.to_csv(out_tables / "bootstrap_ci.csv", index=False)

    print("== Monte Carlo (30 seeds) ==")
    mc_df = run_monte_carlo(cfg)
    mc_df.to_csv(out_tables / "mc_results.csv", index=False)

    print("== Ablation: group_b_penalty ==")
    pen_df = run_ablation_penalty(cfg)
    print("== Ablation: threshold ==")
    thr_df = run_ablation_threshold(cfg)
    pd.concat([pen_df, thr_df], ignore_index=True).to_csv(
        out_tables / "ablation_results.csv", index=False
    )

    print("== Figures ==")
    plot_fairness_gaps(pd.DataFrame(fair_rows), str(out_figs / "fairness_gaps_by_model.png"))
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
    plot_mc_distribution(mc_df, str(out_figs / "mc_fnr_gap_distribution.png"))

    print("Done. Tables in results/tables/, figures in results/figures/.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/default.yaml")
    args = parser.parse_args()
    main(args.config)
