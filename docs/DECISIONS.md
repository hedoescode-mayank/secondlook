# Decisions and trade-offs

**D1. Test the theory on PayPal's own numbers first.** It costs nothing, needs no GPU, and shows which
experiment is worth paying for: 2 guesses, which the paper did not test.

**D2. Tiny models trained from scratch.** No GPU was available. They prove that the algorithm is correct
and let us see acceptance by field. They say nothing about real LLM speed.

**D3. Check by scoring, not by asking an LLM to review.** Scoring a finished order takes one pass because
all tokens are known. A written review would be generated token by token and use up the time saved.

**D4. A separate checker.** A model that made a mistake is often sure of it. A model trained separately makes
partly different mistakes. The cost is a second model in memory.

**D5. Ask the user when `chance of error x cost of error > cost of asking`.** Both costs are assumptions:
31.43 (the egg order) and 1 per question.

**D6. Greedy decoding.** It makes "same text" testable token for token. The sampling rule is
implemented and tested too (`accept_or_fix`), but the experiments do not use it.

**What D4 taught us.** The separate checker did not help. In 91% of wrong purchases the true word never
reached the model, because it was misheard. A checker that reads the same damaged text cannot repair it.
Only the user can. So use the writer's own confidence, which is free, and add a second model only if it sees something
new: the audio, the shopping history, or the product page.
