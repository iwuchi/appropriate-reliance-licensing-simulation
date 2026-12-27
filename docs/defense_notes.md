# Defense Notes
Running record. Append as we go. Do not delete earlier entries.

## Entry #1 — the five quantities
Y = true eligibility. Generated without group. Unobservable in reality.
Y_hist = historical approval. Generated WITH group-related bias. Observable
         in the archive. This is the biased label, not the truth.
Ŷ = AI recommendation. Model output at a chosen threshold.
H = reviewer initial decision, before advice.
F = final decision after advice.
Common error to avoid: treating Y_hist as "the truth."

## Entry #2 — denominators
Every metric is P(event | condition); the condition is the denominator.
- TPR = P(Ŷ=1 | Y=1). Denominator: truly eligible applicants.
- PPV = P(Y=1 | Ŷ=1). Denominator: recommended applicants.
- RAIR = P(F=Ŷ | H wrong AND Ŷ=Y). Denominator: both conditions.
- RSR is the mirror: P(F=H | H right AND Ŷ≠Y).

## Entry #3 — why equal base rates
Equal true qualification across groups is a control. It removes the
"maybe Group B just wasn't qualified" explanation, so any gap must
come from planted bias mechanisms. Unequal base rates are tested
separately in Stage 6 to show what happens without the control.

## Entry #4 — assumptions vs results
All numbers in config/default.yaml are ASSUMPTIONS, not estimates.
We will sweep them in Stage 6 to show sensitivity.

## Expected examiner questions (running list)
- Why synthetic data? (Ask me before the defense — fill in answer.)
- Why abstract groups A and B?
- Why equal base rates?
- What is ground truth here, and why does it matter?
- Why logistic regression, not a neural net or LLM?
- Why is FNR gap primary and not demographic parity?
- How could human oversight make the final system less fair?
- What assumptions drive the reviewer results?
- What would change in a real human-subject study?

## Environment

The project uses Python 3.13.13 in an isolated .venv created from
Miniforge Python. Because include-system-site-packages is false, the
venv does not inherit packages from Miniforge base. Direct
dependencies are pinned in requirements.txt so another researcher can
recreate the environment without relying on locally installed
libraries.

## Entry #6 — Stage 3: the three models
ORACLE: trained on LATENT y_true, features = 6 observed legitimate
features (documentation_observed, NOT documentation_true). This is the
"if labels were unbiased but features were what's on file" benchmark.
HISTORICAL WITH PROXY: trained on BIASED y_hist, features = 6 observed
legitimate + proxy. This is the deployable-in-principle model.
HISTORICAL WITHOUT PROXY: same label, proxy removed. Ablation.
Feature sets never contain is_group_b, group, y_true, y_hist, p_true,
p_hist, or split. Enforced by test_models.py::test_no_group_or_label_in_any_feature_set.

## Entry #7 — primary metric
FNR gap (B-A) = P(reject | y_true=1, group=B) - P(reject | y_true=1, group=A).
Measured against y_TRUE, not against y_hist. A model can be perfectly
accurate against y_hist and still be unfair against y_true — that is the
point of the selective-labels framing.

## Entry #8 — DGP iteration (documented, not deleted)
First run of Stage 3 showed the historical_with_proxy model INVERTING the
intended bias direction: FNR gap -0.0549 (B favored), selection gap +0.0404.
Root cause: proxy.group_b_shift was +0.5 (B had HIGHER proxy) and
historical proxy coefficient was +0.9 (higher proxy -> approve), so the proxy
channel net-advantaged B. The model cannot see is_group_b directly, so the
direct -0.8 group penalty was approximated imperfectly and got overridden.
Fix: flipped proxy.group_b_shift to -0.5 (B has LOWER proxy, natural
"less digital access" story). Re-run gives historical_with_proxy FNR gap
positive (B rejected more), confirming bias passes through.
Lesson: writing predictions BEFORE running is how you catch design
inversions. Had we interpreted without predictions, we would have built a
false narrative on top of an unintended bias direction.

## Entry #9 — evidence_checklist limitation
The `evidence_checklist` policy is implemented as stochastic following
(follow AI with probability trust_ai, else keep H). It does NOT currently
use `checklist_confidence_cutoff` — that parameter is unused. The name
implies "check evidence before following", but the implementation is
"partial trust". A faithful version would use |p_true − 0.5| as a proxy
for evidence strength and follow AI only when the reviewer's own evidence
is weak. Listed as a limitation; fix is post-deadline.

## Entry #10 — ablation sign bug (fixed)
First ablation run passed penalty magnitudes [0.0, 0.4, 0.8, 1.2] directly
into historical_decision.group_b_penalty, which the DGP adds to Group B's
eta_hist. Positive values therefore ADVANTAGED Group B (opposite of intent).
Result: fnr_gap fell monotonically with "penalty" (0.165 -> 0.097).
Fix: negate penalty magnitude on the way into the config. Direction now
matches intent (fnr_gap rises with penalty). Documented rather than deleted.

## Entry #11 — calibration finding (the sophisticated one)
Oracle: ece_vs_ytrue = 0.0166, ece_vs_yhist = 0.0999  -> calibrated to TRUTH.
Hist_with_proxy: ece_vs_ytrue = 0.0850, ece_vs_yhist = 0.0187 -> calibrated
to HISTORY, miscalibrated to TRUTH (4.5x worse).
This is the artifact's key methodological point: a model can look
well-calibrated against the biased label it was trained on while being
miscalibrated against true eligibility. "Calibrated" is not a property of
the model alone; it is a model-target pair.

## Entry #12 — oracle FNR gap is NOT zero (why)
Oracle trained on y_true (unbiased label) but on observed features,
which include documentation_observed (biased by -0.35 for B). So even the
oracle inherits some fairness gap through the feature channel. Its MC mean
FNR gap is 0.071 (std 0.017). Single-seed 12345 happens to be at the low
end of the MC range (0.0445, the minimum of 30 seeds). Report should
present the MC mean as the typical oracle value, not the single-seed number.

## Entry #13 — bootstrap vs Monte Carlo (the distinction)
- Bootstrap 95% CI for fnr_gap (single seed): [0.164, 0.238], point 0.202.
  This is within-sample uncertainty.
- Monte Carlo across 30 seeds: fnr_gap mean 0.226, std 0.018, range
  [0.199, 0.271]. This is population-regeneration uncertainty.
The MC mean (0.226) is a bit higher than the single-seed point (0.202) —
that is normal variation, not a bug. Bootstrap and MC answer different
questions; the report must present both, not pick one.

## Entry #14 — Documentation structure
Six files an examiner may open, each with a distinct purpose:
- README.md — front door: question, method, main findings, how to run,
  limitations, ethical warning
- report/technical_report.md — the 4–6 page writeup, real numbers, real
  figures referenced
- docs/results_summary.md — single source of truth for every number, with
  CSV source cited
- docs/limitations.md — full consolidated list, one place
- docs/how_to_reproduce.md — explicit step-by-step for a new machine
- docs/portfolio_entry.md — 1-page application-ready summary
Plus analysis_plan.md (hypotheses before results, results status appended),
data_dictionary.md (every column), defense_notes.md (this file), references.bib.

## Entry #15 — Calibration finding, memorized
The historical_with_proxy model: ECE vs y_hist = 0.0187 (well calibrated to
the LABEL it was trained on), ECE vs y_true = 0.0850 (badly miscalibrated to
TRUTH). Ratio ~4.5x. The oracle: reverse — ECE vs y_true = 0.0166, ECE vs
y_hist = 0.0999. Memorize: "calibrated to history, miscalibrated to truth".
Say it in the interview.

## Entry #16 — the honesty sentence
At the end of the interview, if the examiner asks "what does this prove and
what doesn't": "This proves I can build a reproducible synthetic world with
known truth, plant three distinct bias mechanisms, train interpretable
models, measure fairness/calibration/reliance, quantify uncertainty, and read
an ablation honestly. It does not prove any real regulator is unfair, any
real group is treated badly, or any real reviewer behaves like the policy
model. That distinction is the discipline I am most proud of."

## Entry #17 — commit history artifact
Two commits (c18d4b2, 142bb6b) share the message "Docs: complete README
and technical report with all findings". The first was a paste failure —
only untracked source files got committed. The second added the actual
README and report. Not rewritten, since the repo was already published.
If asked: "I do not rewrite published history for cosmetic reasons."


Predictions written before you run — write these down in your defense_notes.md before executing:

Oracle FNR gap should be near 0 (|gap| < 0.03). Group is not in eta_true, so an honest model has no systematic fairness gap against truth.

Historical with proxy FNR gap should be positive (B rejected more) and larger than the oracle's.

Historical without proxy FNR gap should be positive but smaller than historical-with-proxy (removing the proxy removes one bias channel — measurement bias and historical-label bias remain).

Selection gap for historical models should be negative (B approved less).

Oracle coefficient on documentation_observed should be close to the DGP value of +0.8 (the oracle learns the true relationship from y_true).

Historical-with-proxy coefficient on proxy should be positive and roughly +0.5 to +0.7 — not the DGP value of +0.9, because it is partially absorbing the omitted is_group_b effect.

Historical-without-proxy should behave similarly to historical-with-proxy but slightly worse overall accuracy (fewer features), with a smaller fairness gap than with-proxy.

Do not interpret the numbers until you paste them. Some of my predictions above are careful estimates; if they're wrong, we stop and diagnose before moving to Stage 4. If a prediction is wrong in a way that contradicts the DGP, it's a bug. If it's wrong in size but right in direction, it's parameter sensitivity — note it and continue.

