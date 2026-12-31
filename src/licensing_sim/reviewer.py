"""Simulated reviewer: initial decision H and six policies producing F.

The reviewer is a POLICY MODEL — not a human. Skill is controlled by
`reviewer.skill_noise_sd`; higher = noisier = less skilled. No claim
about real reviewers is made.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import hashlib

def _policy_seed(base_seed: int, policy: str) -> int:
    """Deterministic seed derived from base seed and policy name."""
    digest = hashlib.sha256(f"{base_seed}:{policy}".encode()).hexdigest()
    return int(digest, 16) % (2**31)

def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def checklist_evidence_probability(df: pd.DataFrame, cfg: dict) -> np.ndarray:
    """Evidence score from observable checklist items only.

    Uses documentation_observed, not documentation_true. It does not use
    group, is_group_b, proxy, y_true, y_hist, p_true, or p_hist.
    """
    reviewer_cfg = cfg["reviewer"]
    eta = np.full(len(df), float(reviewer_cfg["checklist_intercept"]))
    for feat, coef in reviewer_cfg["checklist_weights"].items():
        eta = eta + float(coef) * df[feat].to_numpy()
    return _sigmoid(eta)

def generate_reviewer_initial(df: pd.DataFrame, cfg: dict, rng: np.random.Generator) -> np.ndarray:
    """H ~ Bernoulli(sigmoid(logit(p_true) + Normal(0, skill_noise_sd))).

    Higher skill_noise_sd = noisier reviewer. Lower = more skilled.
    The reviewer's internal signal is the latent true log-odds plus noise.
    """
    sd = float(cfg["reviewer"]["skill_noise_sd"])
    eta = _logit(df["p_true"].to_numpy())
    noisy = eta + rng.normal(0.0, sd, len(df))
    p_h = _sigmoid(noisy)
    return (rng.random(len(df)) < p_h).astype(int)


def apply_policy(policy_name: str, h: np.ndarray, proba: np.ndarray,
                 cfg: dict, rng: np.random.Generator,
                 evidence_proba: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return (f_final, deferred_mask). f = -1 where deferred."""
    n = len(h)
    threshold = float(cfg["models"]["primary_threshold"])
    trust = float(cfg["reviewer"]["trust_ai"])
    cutoff = float(cfg["reviewer"]["checklist_confidence_cutoff"])
    y_hat = (proba >= threshold).astype(int)
    deferred = np.zeros(n, dtype=int)

    if policy_name == "human_only":
        f = h.copy()
    elif policy_name == "ai_only":
        f = y_hat.copy()
    elif policy_name == "always_follow_ai":
        f = y_hat.copy()
    elif policy_name == "confidence_sensitive":
        # follow AI when the AI is confident: |p - 0.5| * 2 > (1 - trust)
        confidence = np.abs(proba - 0.5) * 2.0
        follow_ai = confidence > (1.0 - trust)
        f = np.where(follow_ai, y_hat, h)
    elif policy_name == "evidence_checklist":
        if evidence_proba is None:
            raise ValueError("evidence_checklist requires evidence_proba")
        evidence_proba = np.asarray(evidence_proba, dtype=float)
        f = y_hat.copy()
        f = np.where(evidence_proba >= cutoff, 1, f)
        f = np.where(evidence_proba <= 1.0 - cutoff, 0, f)
    elif policy_name == "uncertainty_deferral":
        # defer when probability is close to the decision threshold
        band = float(cfg["reviewer"]["deferral_band"])
        deferred = (np.abs(proba - threshold) < band).astype(int)
        f = np.where(deferred == 1, -1, y_hat)
    else:
        raise ValueError(f"unknown policy: {policy_name}")

    return f, deferred


def simulate_all_policies(df: pd.DataFrame, proba: np.ndarray,
                          cfg: dict, rng: np.random.Generator) -> pd.DataFrame:
    """Return a copy of df with f_final_<policy> and deferred_<policy> columns."""
    out = df.copy()
    h = out["h_initial"].to_numpy()
    evidence_proba = checklist_evidence_probability(out, cfg)
    for policy in cfg["reviewer"]["policies"]:
        # seed a fresh rng stream per policy so policies are independent
        policy_rng = np.random.default_rng(_policy_seed(int(cfg["project"]["seed"]), policy))
        f, deferred = apply_policy(policy, h, proba, cfg, policy_rng, evidence_proba=evidence_proba)
        out[f"f_final_{policy}"] = f
        out[f"deferred_{policy}"] = deferred
    return out
