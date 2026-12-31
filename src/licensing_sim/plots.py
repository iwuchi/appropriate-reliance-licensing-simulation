"""Plots: fairness gaps, reliability diagram, RAIR/RSR, Monte Carlo."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_fairness_gaps(fairness_df: pd.DataFrame, path: str, threshold: float = 0.50) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    fairness_df.set_index("model")["fnr_gap"].plot(kind="bar", ax=ax, color="C0")
    ax.axhline(0, color="k", linewidth=0.5)
    ax.set_ylabel("FNR gap (B - A)")
    ax.set_title(f"Primary fairness metric by model (threshold {threshold:.2f})")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_reliability(y_true, proba, path: str, title: str) -> None:
    from .metrics import reliability_curve
    rc = reliability_curve(y_true, proba)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", label="perfect calibration")
    ax.plot(rc["mean_predicted"], rc["mean_observed"], "o-", label="model")
    ax.set_xlabel("mean predicted probability")
    ax.set_ylabel("observed frequency")
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_rair_rsr(policy_df: pd.DataFrame, path: str) -> None:
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(policy_df))
    ax.bar(x - 0.2, policy_df["rair"].astype(float), width=0.4, label="RAIR")
    ax.bar(x + 0.2, policy_df["rsr"].astype(float), width=0.4, label="RSR")
    ax.set_xticks(x)
    ax.set_xticklabels(policy_df["policy"], rotation=30, ha="right")
    ax.set_ylabel("metric")
    ax.set_title("Appropriate reliance by policy (historical_with_proxy)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_mc_distribution(mc_df: pd.DataFrame, path: str, n_seeds: int = 30) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    groups = mc_df.groupby("model")["fnr_gap"].apply(list)
    models = list(groups.index)
    ax.boxplot([groups[m] for m in models])
    ax.set_xticklabels(models)
    ax.axhline(0, color="k", linewidth=0.5)
    ax.set_ylabel(f"FNR gap across {n_seeds} Monte Carlo seeds")
    ax.set_title("Monte Carlo variability of the FNR gap")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
