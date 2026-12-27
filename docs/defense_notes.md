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


Predictions written before you run — write these down in your defense_notes.md before executing:

Oracle FNR gap should be near 0 (|gap| < 0.03). Group is not in eta_true, so an honest model has no systematic fairness gap against truth.

Historical with proxy FNR gap should be positive (B rejected more) and larger than the oracle's.

Historical without proxy FNR gap should be positive but smaller than historical-with-proxy (removing the proxy removes one bias channel — measurement bias and historical-label bias remain).

Selection gap for historical models should be negative (B approved less).

Oracle coefficient on documentation_observed should be close to the DGP value of +0.8 (the oracle learns the true relationship from y_true).

Historical-with-proxy coefficient on proxy should be positive and roughly +0.5 to +0.7 — not the DGP value of +0.9, because it is partially absorbing the omitted is_group_b effect.

Historical-without-proxy should behave similarly to historical-with-proxy but slightly worse overall accuracy (fewer features), with a smaller fairness gap than with-proxy.

Do not interpret the numbers until you paste them. Some of my predictions above are careful estimates; if they're wrong, we stop and diagnose before moving to Stage 4. If a prediction is wrong in a way that contradicts the DGP, it's a bug. If it's wrong in size but right in direction, it's parameter sensitivity — note it and continue.
