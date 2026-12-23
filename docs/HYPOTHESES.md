# Hypotheses, written before the first full run

- **H1.** A one-parameter model (each guess is accepted with the same chance) fitted to PayPal's
  3-guess acceptance rate predicts its 5-guess rate within 3 points.
- **H2.** Speculative decoding returns exactly the same greedy text as normal decoding.
- **H3.** In our own small models, guesses for JSON keys are accepted more often than guesses for values.
- **H4.** Tokens per step predicted by the one-parameter model are within 10% of the measured value.
- **H5.** A second model's single-pass check, added to the writer's own confidence, catches more wrong
  orders than the writer's confidence alone, at the same rate of questions to the user.
- **H6.** The check costs less than 10% of the time needed to write the order.

A failed hypothesis stays in the results.

Note: H1 was roughly worked out by hand before it was written down, so it is a check, not a blind prediction.

## Outcome

| | Result |
| --- | --- |
| H1 | Held. Predicted 24.4%, reported 25.4% |
| H2 | Held in the final run: 400 of 400 outputs identical. In an earlier run with badly trained models, one request in 100 differed (at 1, 2 and 3 guesses), where the two best words were tied to within 0.000001. That is rounding |
| H3 | Held for structure against values together (100% against 5% to 99%). The free-text note was as easy as structure |
| H4 | **Failed.** Within 10% for 1, 2 and 3 guesses, but 15% too high for 5 |
| H5 | **Failed.** The second model added nothing measurable |
| H6 | Held narrowly: 8.6% and 9.9% of plain writing time in two runs. It is about 12% of the fastest version |

**Changes after seeing results.** The first training run gave a writer that got every purchase wrong, because
position embeddings started 50 times larger than word embeddings. We fixed that, made the models smaller
(2 layers, and width 32 for the drafter) and trained longer. The analysis of *why* H5 failed and the
question-cost table were added afterwards.

## Follow-up Engineering Resolution (2026-12-23)

- **H4 resolved (Schema-Aware Markov Theory):** Original homogeneous model failed at `g=5` (`+14.58%` error). Replacing the constant-`a` assumption with exact field-conditioned Markov DP (`predict_schema_step`) dropped error to **`+0.02%` (`g=1`), `+0.10%` (`g=2`), `+0.04%` (`g=3`), and `+0.15%` (`g=5`)**.
- **H5 re-examined (Orthogonal Signals & Calibration):**
  - Separating critical-field `(logp, margin, entropy)` from JSON boilerplate + training a clean-only bidirectional prompt model (`BiPromptLM`, `noise=0.0`, 131K params) + adding cross-model disagreement improved **calibration ECE 5.5×** (`0.0367 → 0.0067`), **Brier** (`0.0550 → 0.0470`), **AUROC** (`0.9402 → 0.9484`), **AUPRC** (`0.8709 → 0.8936`), and cut `$1`-ask-cost uniform spend from `$1.000 → $0.820` (`$0.713` tiered).
  - Exact 99% Bonferroni Learn-Then-Test Conformal Risk Control holds on held-out test (`α=5%`: `66.8%` auto-approved, `2.44%` residual wrong rate; `α=10%`: `80.5%` auto-approved, `4.67%` residual wrong rate) and correctly flags `α=1%–2%` as infeasible.
  - **Honest negative findings kept:** (1) Naive keyword guardrail (`"find"`/`"show"` in prompt) had `3.2%` precision due to random word corruption; (2) under extreme OOD noise (`10%–15%`), standalone `BiPromptLM` saturates (`AUROC 0.984 → 0.616`), while output field uncertainty stays robust (`0.910–0.914`).

