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


Predictions written before you run — write these down in your defense_notes.md before executing:

Oracle FNR gap should be near 0 (|gap| < 0.03). Group is not in eta_true, so an honest model has no systematic fairness gap against truth.

Historical with proxy FNR gap should be positive (B rejected more) and larger than the oracle's.

Historical without proxy FNR gap should be positive but smaller than historical-with-proxy (removing the proxy removes one bias channel — measurement bias and historical-label bias remain).

Selection gap for historical models should be negative (B approved less).

Oracle coefficient on documentation_observed should be close to the DGP value of +0.8 (the oracle learns the true relationship from y_true).

Historical-with-proxy coefficient on proxy should be positive and roughly +0.5 to +0.7 — not the DGP value of +0.9, because it is partially absorbing the omitted is_group_b effect.

Historical-without-proxy should behave similarly to historical-with-proxy but slightly worse overall accuracy (fewer features), with a smaller fairness gap than with-proxy.

Do not interpret the numbers until you paste them. Some of my predictions above are careful estimates; if they're wrong, we stop and diagnose before moving to Stage 4. If a prediction is wrong in a way that contradicts the DGP, it's a bug. If it's wrong in size but right in direction, it's parameter sensitivity — note it and continue.

