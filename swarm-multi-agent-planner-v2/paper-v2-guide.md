# Paper v2 guide: research questions and how to frame them

Terminology: use "research question" (RQ) and "research sub-question" throughout.

Working notes for the paper revision and the README overview. Numbers: 400 test tasks, 3 seeds, solve rate, headline rule `verified_last3`.

## 1. Overall research question

Can we merge the high-level semantic reasoning abilities of LLMs with the decentralised coordination principles of swarm intelligence to create a new form of collective semantic intelligence?

We test it on constrained planning (calendar scheduling) with small language models (SLMs), in steps that follow the original path: benchmark a single-SLM baseline, introduce a swarm that explores a Tree of Thoughts (ToT), then add ACO coordination on top.

## 2. Research sub-questions

| # | Question | What was built to answer it | What we found |
|---|---|---|---|
| RQ1 | Does a swarm of SLM agents that explore alternative reasoning strategies outperform a single SLM? | Baseline against ToT-only (8 agents × 6 iterations) | Yes: 21.75% → 57.4% |
| RQ2 | Is the swarm's gain over a single SLM due to its structured exploration, or just to more attempts plus a verifier? | Equal-budget sampling control (48 samples at temperature 0.7, verifier picks the best) | The structure. The control reaches only 27.7%, because its samples hardly differ: 1.7 distinct answers per task against 8.0 for ToT-only. |
| RQ3 | Does ACO coordination, with no manager agent, influence how the swarm searches? | Per-iteration pheromone and verified-share logs; pheromone compared with the true quality of each branch | Yes. The verified share rises from 12.6% to 39.3% against flat (about 13%) for ToT-only. At level 1 the pheromone's favourite branch is the truly best one in 65% of tasks and the worst in 5%. |
| RQ4 | Does ACO coordination improve the final solve rate compared with the same swarm without ACO? | ToT+ACO against ToT-only under nine selection rules, three seeds, paired tests | Only slightly: +1.9 points (95% CI [+0.3, +3.6]), significant in 1 of 3 seeds. Under best-of-all the gap is sampling noise, because the best answer is found before the pheromone has learned anything. |

## 3. Why this wording

- RQ1 and RQ2 establish that the swarm helps and why. RQ3 and RQ4 test the part that makes it decentralized. ACO stays the focus without hiding that the tree supplies most of the gain.
- RQ3 asks about behaviour (answered yes) and RQ4 about accuracy (answered barely). This avoids implying that ACO beats ToT-only, which the data do not support.
- The sampling control appears as a question about structure, not as a technical detail, because it is what shows the gain is not "many samples plus a verifier".

## 4. Caveats to state with the questions

- **Verifier role.** The verifier alone reaches 92.75%, so the system is verifier-guided generation: the agents propose, a deterministic verifier judges. Frame it in one sentence in the overview, and let the Limitations section explain that an almost perfect reward makes ACO's credit assignment an easy test. A learned reward model or a feasibility-only checker is future work.
- **How decentralized it is.** Decentralized in the ACO sense: no manager agent, and coordination only through pheromone. There is still one shared pheromone table per task and a central verifier. Write "decentralized coordination through shared pheromone", not "fully decentralized".
- **Claim for RQ4.** "ACO influences the search" is supported (RQ3). "ACO beats ToT-only in accuracy" is not.
