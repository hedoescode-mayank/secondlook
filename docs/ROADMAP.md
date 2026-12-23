# Roadmap: how the problem was cut into parts

**Business problem.** A shopping agent must answer in about 2 seconds and must not buy the wrong thing.
Teams usually trade one for the other.

| Part | Question | Answer used | Status |
| --- | --- | --- | --- |
| 1. Speed theory | How many tokens should we guess? | Geometric series, exact best value with Lambert W | Built |
| 2. Does it fit PayPal? | Do their numbers follow the theory? | Fit on 3 guesses, predict 5 | Built |
| 3. Speed in code | Same text, fewer steps? | Speculative decoding with cache rollback | Built on small models |
| 4. Where guesses fail | Which JSON fields are hard? | Acceptance by field | Built on small models |
| 5. Safety | Is the order right? | One-pass check by a second model | Built on small models |
| 6. When to ask | Pay or ask? | Expected cost rule | Built |
| 7. Real LLM, real load | Does it hold on a GPU? | vLLM or SGLang sweep | Not started: S2, S3, S4 |

**Next step.** S2 is one experiment with a clear yes or no: does 2 beat 3?
