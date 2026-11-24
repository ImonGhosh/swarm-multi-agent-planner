# Decentralized SLM Swarm Reasoning for Calendar Scheduling (v2)

A swarm of small language model (SLM) agents solves a constrained planning task by exploring a fixed Tree of Thoughts (ToT). Optionally, the agents are coordinated by Ant Colony Optimization (ACO) pheromones, with no central manager. A deterministic verifier scores every answer the swarm produces.

- **Paper:** _link to be added_
- **Code versions:** frozen core code `<experiments-freeze tag: to be added>`; version with `--config` support `<config-support tag: to be added>`
- **Results archive (run logs and LLM cache):** _link and SHA-256 checksum to be added_

## Contents
1. [Overview](#1-overview)
2. [Task and benchmark](#2-task-and-benchmark)
3. [Method](#3-method)
4. [Results](#4-results)
5. [Installation](#5-installation)
6. [Running experiments](#6-running-experiments)
7. [Replaying the results without API calls](#7-replaying-the-results-without-api-calls)
8. [Repository layout](#8-repository-layout)
9. [Outputs and logs](#9-outputs-and-logs)
10. [Cost](#10-cost)
11. [Limitations](#11-limitations)
12. [Citation](#12-citation)

---

## 1. Overview

**Motivation.** Large language models are weak at constrained planning: on the calendar-scheduling task used here, even the strongest models in the original benchmark paper stay below 50%. Using a large model for every planning step is also expensive. We ask whether many *small* models, each doing a cheap step-by-step reasoning walk, can do better together.

**Research questions**
1. Does a swarm of SLM agents exploring a Tree of Thoughts beat a single SLM call?
2. Is that gain due to the tree, or only to "many samples plus a verifier"?
3. Does the ACO component (pheromone-guided branch choice) actually influence the search, and does it improve accuracy over the same swarm without pheromones (ToT-only)?

**Approach in short.** For each task, 8 agents walk a hand-designed 5-level tree six times (48 walks). At each level an agent picks one of three reasoning strategies. Each walk ends in one proposed meeting slot, which a deterministic verifier scores. With ACO, strategies that led to perfect answers receive pheromone and are chosen more often in the following iterations. A selection rule finally picks one of the 48 answers.

**What this repository contains**
- the complete implementation (tree, verifier, ACO, LLM gateway with cache, selection rules) and its tests;
- configs, scripts and prompts to reproduce every reported number, with seeds 0, 1, 2;
- per-run logs (predictions, full event logs with pheromone states and agent traces), analysis tables and figures;
- an LLM response cache that lets every run be replayed without API calls.

**This is version 2.** Compared with the first version, it fixes verifier bugs, replaces the pheromone update and selection rule, logs everything, and runs all configurations with three seeds. Its numbers replace those of the first version.

---

## 2. Task and benchmark

**Source.** The task comes from the **Calendar Scheduling** subset of **NATURAL PLAN** (Zheng et al., 2024, Google DeepMind), a benchmark of planning problems in natural language: <https://github.com/google-deepmind/natural-plan>. All the information a model needs (people's calendars, constraints) is given in the prompt, so no tools are used; the benchmark tests planning only. The benchmark has three tasks (Trip Planning, Meeting Planning, Calendar Scheduling); we use only Calendar Scheduling, which has 1,000 tasks.

**The task.** Schedule one meeting of 30 or 60 minutes within work hours (9:00–17:00) for 2 to 7 people. Every person has busy intervals. Some tasks add preferences, for example "would like to meet at the earliest availability" or "would rather not meet on Monday after 13:30". The answer is one slot in a fixed format:

> *Task:* Schedule one hour for Michelle, Steven and Jerry between 9:00 and 17:00 on Monday. Michelle is busy 11:00–12:00; Steven is busy 9:00–9:30, 11:30–12:00, 13:30–14:00, 15:30–16:00; Jerry is busy 9:00–9:30, 10:00–11:00, 11:30–12:30, 13:00–14:30, 15:30–16:00, 16:30–17:00.
> *Gold answer:* `Here is the proposed time: Monday, 14:30 - 15:30`

**Categories.** The 1,000 tasks form 10 categories of 100 tasks: 2, 3, 4, 5, 6 or 7 people on one day (`2p_1d` … `7p_1d`), plus 2 people over 2 to 5 days (`2p_2d` … `2p_5d`). Longer calendars (more days) are harder for small models. Each task is available as a 5-shot prompt (five solved examples, then the task) and as a 0-shot prompt (the task only). The LLM sees the 5-shot prompt; the verifier parses the 0-shot text.

**Datasets used here** (built from the NATURAL PLAN source file with `scripts/build_datasets.py`, hashes in `data/manifest.json`):

| File | Tasks | Content | Use |
|---|---|---|---|
| `data/curated_400.json` | 400 | the first 40 tasks of each of the 10 categories | **test set**: all reported results |
| `data/dev_100.json` | 100 | the next 10 tasks of each category | design analysis only; never overlaps the test set |

**A property of the benchmark.** The benchmark paper adds its constraints "to make sure there is a single solution". Running our verifier over all 1,000 tasks, we observe that 166 of them have several equally good answers (all constraints met, no "earliest" request to pick one). The gold answer is only one of them, and the evaluator accepts only that one. No system can therefore reach 100% solve rate (Section 11).

---

## 3. Method

### 3.1 The search loop

Every task is solved independently, and the pheromone is local to the task (reset at its start).

```
                          ONE TASK
                              |
              pheromone table: every branch tau = 1.0
                              |
   +--------------  ITERATION t = 1 ... 6  ---------------------------+
   |                                                                  |
   |   Agent 1    Agent 2    Agent 3   ...   Agent 8   (in parallel)  |
   |      |          |          |               |                     |
   |      v          v          v               v                     |
   |   +--------------------------------------------------+           |
   |   | WALK THE TREE: 5 levels, pick 1 of 3 branches    |           |
   |   |  L1 parse -> L2 organise -> L3 availability      |           |
   |   |           -> L4 preferences -> L5 answer         |           |
   |   |  ToT-only: uniformly at random                   |           |
   |   |  ToT+ACO : with probability ~ pheromone          |           |
   |   |  = 5 level calls + 1 finalize call = 6 LLM calls |           |
   |   +--------------------------------------------------+           |
   |      |          |          |               |                     |
   |      v          v          v               v                     |
   |   one proposed slot per agent                                    |
   |      |                                                           |
   |      v                                                           |
   |   VERIFIER scores every slot (0 ... 1.0)                         |
   |      |                                                           |
   |      v                                                           |
   |   ToT+ACO only: evaporate pheromone, then deposit on the        |
   |   branches of every walk the verifier scored 1.0                 |
   +------------------------------------------------------------------+
                              |
        48 scored answers (8 agents x 6 iterations), all logged
                              |
                  SELECTION RULE picks one answer
                              |
           "Here is the proposed time: Monday, 14:30 - 15:30"
```

- An **agent** is one independent walk of the tree by the same SLM; agents have no memory and do not talk to each other. In ToT+ACO they coordinate only indirectly through the shared pheromone table (stigmergy, as ants do).
- An **iteration** is one round of 8 walks followed by a pheromone update. Without ACO the iterations are simply more random samples.
- **Budget:** 8 agents × 6 iterations = 48 walks = 288 LLM calls per task. The full budget is always used (no early stopping); otherwise the pheromone would never act, because it only changes after a verified answer.
- Identical LLM requests are cached, so agents that share a path prefix share calls (at most 606 distinct requests per task).

### 3.2 Tree of Thoughts (`src/swarm_planner/tot/`)

A fixed tree of 5 levels × 3 branches, so 3⁵ = 243 possible paths per task. At each level the agent receives the task and all earlier intermediate results and produces only the result for its chosen branch.

| Level | Goal | Branch A | Branch B | Branch C |
|---|---|---|---|---|
| **L1** Parse the task | what must be scheduled | constraint-first | people-first | preference-first |
| **L2** Organise calendars | structure the busy times | participant-wise | day-wise | mixed (day, then person) |
| **L3** Generate availability | find free windows | free-slot computation (per person, then intersect) | candidate enumeration, then removal | progressive elimination |
| **L4** Apply preferences | choose among candidates | earliest-valid | preference-priority | conservative (keep a buffer) |
| **L5** Final answer | produce the answer | direct output | one-step self-check | format check |

After L5, one extra **finalize** call writes the answer in the required one-line format.

### 3.3 Verifier (`src/swarm_planner/verifier/`)

Deterministic code, not an LLM. It parses the task text (people, busy times, days, work hours, duration, preferences) and judges a proposed slot in strict priority order:

1. **Hard constraints:** allowed day, correct duration, inside work hours, nobody busy, no "cannot meet" rule violated.
2. **Soft preferences:** "would like to avoid…", "would rather not…".
3. **Earliest availability** (only if requested): the slot must be the earliest among those that best satisfy the preferences.

**Score.** A hard-valid slot scores 0.5 + 0.5 × (share of preferences met), i.e. 0.5 to 1.0. A slot that fails a hard check scores 0.49 × (share of hard checks passed), at most 0.39, so every valid answer outranks every invalid one. **Verified** means a score of exactly 1.0.

The verifier is used for (a) scoring every answer, (b) deciding the pheromone deposit, and (c) the selection rule. Checked against all 1,000 gold answers, gold scores 1.0 and is a top-scoring slot in every task. Because the verifier enumerates every valid slot, it is also a strong solver on its own; we report that as a reference row (Section 4).

### 3.4 Ant Colony Optimization (`src/swarm_planner/aco/`)

ACO copies how ants find short paths: successful paths receive pheromone, pheromone evaporates, and later ants prefer paths with more pheromone. Here a "path" is the choice of one branch per level.

One pheromone value τ is kept per branch (15 values), starting at 1.0, so every branch has probability 1/3.

```
Choosing a branch (each agent, each level):
    p(j at level i) = (τ_ij + ε)^α / Σ_k (τ_ik + ε)^α          α = 1.0,  ε = 0.001

Updating after each iteration:
    τ ← (1 − ρ) · τ  +  deposits                               ρ = 0.1
    deposit: +1 on each of the 5 branches of every walk the verifier scores 1.0; nothing otherwise
```

*Example (level 1).* τ = (1, 1, 1). In iteration 1, two walks are verified and both used constraint-first. After the update τ = (0.9 + 2, 0.9, 0.9) = (2.9, 0.9, 0.9), so p ≈ (0.62, 0.19, 0.19) and about 62% of the agents start with constraint-first in iteration 2. If no walk is verified, only evaporation applies, which scales all values equally, so the probabilities do not change.

**ToT-only** is the same tree and budget with every branch drawn uniformly at random and no pheromone: the control with ACO switched off. There is no heuristic term in the branch probability.

### 3.5 Selection rules (`src/swarm_planner/selection_rules.py`)

After 48 walks, a selection rule picks the submitted answer. It changes the answer, not the search. Because all 48 answers are logged, every rule is computed offline from the same runs and all are reported. "Best answer" means: highest verifier score, then more preferences met, then earlier slot.

| Rule | What it submits |
|---|---|
| **`verified_last3` (headline)** | The earliest slot among the answers of iterations 4–6 that score 1.0. If there is none, the best answer of the whole run. Chosen before the test runs. |
| `verified_last2` | The same, over iterations 5–6. |
| `verified_vote_last3` | Among the verified answers of iterations 4–6, the most frequent slot (ties: earliest). |
| `best_of_all` | The best answer of all 48 walks. |
| `best_of_last3` / `best_of_last2` | The best answer of the last 3 / 2 iterations. |
| `last_iteration` | The best answer of iteration 6 only (the rule of the first version). |
| `majority_vote` | The most frequent answer of all 48; the verifier is not used. |
| `early_stop` | The best answer up to the first iteration that contains a verified answer. |

The headline rule draws on the later iterations, where ACO has had time to act, and uses the verifier only as a filter. Rules that read only late iterations penalise ToT-only, whose late iterations are no better than its early ones.

### 3.6 Compared configurations

| Configuration | What it does | LLM calls per task |
|---|---|---|
| **Baseline** | one 5-shot call, temperature 0; the seed is the cache nonce so every seed is a real call | 1 |
| **Sampling control** | the same single prompt 48 times at temperature 0.7; the verifier picks the best answer. Separates the effect of the tree from "sampling plus verifier" | 48 |
| **ToT-only** | 8 × 6 walks, random branches | 288 |
| **ToT+ACO** | 8 × 6 walks, pheromone-guided branches | 288 |
| **Verifier-as-solver** | no LLM; submits the verifier's own best slot (reference) | 0 |

### 3.7 Evaluation: solve rate

We use the official NATURAL PLAN evaluator, unchanged (`scripts/evaluate.py`, Apache-2.0 header kept). The **solve rate** is the fraction of tasks whose answer, parsed into (day, start time, end time), matches the gold answer in all three components; the benchmark paper calls the same quantity exact match. A valid slot that differs from the gold slot counts as unsolved.

Statistics: mean ± SD over seeds 0, 1, 2; 95% bootstrap confidence intervals over tasks; paired exact McNemar tests per seed (both systems answer the same 400 tasks).

### 3.8 Setup and reproducibility

| Item | Value |
|---|---|
| Model | `google/gemma-3-4b-it` via OpenRouter, pinned to provider DeepInfra, no fallback |
| Generation | temperature 0, top_p 1, max 400 tokens |
| Seeds | 0, 1, 2; every random draw uses its own stream derived with `numpy.random.SeedSequence` from (seed, task, iteration, agent, level), so seeds are independent |
| LLM cache | SQLite (`results/cache/llm_cache.sqlite`): each request and answer is stored once. Identical requests get the same answer, so runs are repeatable, interrupted runs resume for free, and ToT-only and ToT+ACO are compared on the same LLM outputs. Temperature 0 is not perfectly deterministic on the provider, so the cache fixes one realisation. |
| Cost cap | `--max_cost_usd` stops a run once it has paid that amount |

The model was chosen from five SLMs evaluated on the full 1,000 tasks: `gemma-3-4b-it` (4B) reached 22.9% against 25.5% for the best model, `gemma-2-9b-it` (9B), at less than half its size.

---

## 4. Results

All numbers: 400 test tasks, mean over seeds 0, 1, 2, solve rate. Swarm rows use the headline rule `verified_last3`.

### 4.1 Main results

**Table 1. Solve rate.**

| Configuration | Solve rate (mean ± SD) | Seeds 0 / 1 / 2 |
|---|---|---|
| Baseline (single call) | **21.75% ± 0.4** | 21.50 / 21.50 / 22.25 |
| Sampling control (48 samples, verifier picks) | 27.7% ± 0.9 | 26.75 / 28.50 / 27.75 |
| ToT-only | **57.4% ± 0.3** | 57.75 / 57.25 / 57.25 |
| ToT+ACO | **59.3% ± 1.3** | 60.75 / 58.25 / 59.00 |
| Verifier-as-solver (reference, no LLM) | 92.75% | |

**Finding 1: the swarm gains about 36–38 points over the single call** (Table 1; paired McNemar p < 0.0001 in every seed). Both swarm modes beat the baseline in every one of the 10 categories (Table 3).

### 4.2 Is it the tree or just sampling?

![Figure 1](results/aggregate/analysis/figures/sampling_control_comparison.png)
**Figure 1.** Equal-budget sampling control against the swarm.

**Finding 2: the tree, not "sampling plus verifier", carries the gain.** The control has the same 48 attempts and the same verifier but reaches only 27.7% (Table 1), about 30 points below the swarm (paired p < 0.0001 in every seed, Figure 1). It does not explore: its 48 samples of a task contain only 1.7 distinct answers on average (ToT-only: 8.0), and in 52% of tasks all 48 are identical. The tree forces different intermediate reasoning and therefore different answers. (The control was run at temperature 0.7 only.)

### 4.3 Does ACO influence the search?

![Figure 2](results/aggregate/analysis/figures/verified_share_per_iteration.png)
**Figure 2.** Share of walks per iteration whose answer is verified (score 1.0).

![Figure 3](results/aggregate/analysis/figures/scores_per_iteration.png)
**Figure 3.** Verifier score per iteration: best walk of the iteration (left), mean of the 8 walks (right).

**Finding 3: ACO steadily pulls the swarm towards verified answers.** In iteration 1 both modes are identical (no pheromone yet, 12.5% vs 12.6%). By iteration 6 the verified share is **39.3% with ACO against 13.6% for ToT-only**, which stays flat (Figure 2). The mean verifier score of a walk rises from 0.48 to 0.64 with ACO and stays flat without it, so the whole swarm improves, not only its best walk (Figure 3).

![Figure 4](results/aggregate/analysis/figures/pheromone_vs_branch_quality.png)
**Figure 4.** Pheromone against the true quality of branches. True quality is the verified rate of each branch in the ToT-only runs, which choose branches at random. Panels: (a) true quality of the best, middle and worst branch per level; (b) ACO's final probability on those branches; (c) how often ACO's favourite branch is the truly best or worst one; (d) probability on the best branch over iterations.

**Finding 4: the pheromone moves onto the branches that really work.** The ranking of the pheromone matches the true ranking at every level (Figure 4a, b). At level 1, ACO's favourite branch is the truly best one in 65% of tasks and the worst in 5% (chance: 33% each); at level 5 it is close to chance (Figure 4c). Learning builds up gradually over the iterations and is strongest where the branch choice matters: level 1 and, less so, level 2 (Figure 4d).

| Level | L1 | L2 | L3 | L4 | L5 |
|---|---|---|---|---|---|
| Final probability on the truly best branch (chance 0.333) | 0.588 | 0.546 | 0.492 | 0.392 | 0.369 |

### 4.4 Does ACO improve the solve rate?

**Table 2. Solve rate of the same runs under each selection rule.**

| Rule | ToT-only | ToT+ACO | ACO − ToT-only [95% CI] |
|---|---|---|---|
| **`verified_last3` (headline)** | 57.4 | 59.3 | **+1.9** [+0.3, +3.6] |
| `verified_last2` | 57.1 | 59.5 | +2.4 [+0.8, +4.1] |
| `verified_vote_last3` | 57.2 | 59.3 | +2.1 [+0.4, +3.8] |
| `best_of_all` | 57.5 | 59.5 | +2.0 [+0.4, +3.7] |
| `early_stop` | 57.2 | 59.2 | +2.0 [+0.4, +3.7] |
| `best_of_last3` | 52.8 | 59.1 | +6.3 [+4.3, +8.3] |
| `best_of_last2` | 48.7 | 59.0 | +10.3 [+8.1, +12.7] |
| `last_iteration` | 38.6 | 58.0 | +19.4 [+16.4, +22.4] |
| `majority_vote` (no verifier) | 13.0 | 37.7 | +24.7 [+21.3, +28.0] |

![Figure 5](results/aggregate/analysis/figures/first_success_and_paths.png)
**Figure 5.** Cumulative over iterations: (a) share of tasks with a verified answer, (b) share of tasks where some walk equals the gold answer (oracle ceiling for any selection rule), (c) distinct paths explored per task.

**Finding 5: ACO's gain in solve rate is small and inconsistent.** Under the headline rule ACO is +1.9 points ahead (Table 2), significant in only 1 of 3 seeds (+3.0, +1.0, +1.75; McNemar p = 0.043, 0.62, 0.34). Under `best_of_all` the two modes are the same search by construction: nothing is deposited before a task's first verified answer, and that answer decides the result. The +2 points are sampling noise from the two modes drawing independent random paths: the gap is already +1.9 points after iteration 1, before any pheromone exists, and does not grow (Figure 5a). With an exact verifier the best answer is usually found before the colony has learned anything. We therefore claim that ACO influences the search (Findings 3 and 4), not that it beats ToT-only in accuracy.

**Finding 6: ACO makes late iterations reliable.** ToT+ACO stays at 58–60% under every verifier-based rule, while ToT-only falls from 57% to 39% as the rule looks at fewer, later iterations (Table 2). The large gaps for `best_of_last2`, `last_iteration` and `majority_vote` mostly show that ToT-only's late iterations are no better than its early ones, not that ACO is 19 points more accurate. The `majority_vote` row needs no verifier at selection time: ACO triples it (13% → 38%), so the colony converges on answers rather than the verifier merely filtering them.

**Finding 7: the search is near its ceiling, and ACO narrows it.** Most solvable tasks are solved in the first iterations (41–43% in iteration 1) and the curve flattens at 62% (ToT-only) and 64% (ToT+ACO) (Figure 5a). The oracle ceiling, where any of the 48 answers equals gold, is about 60% / 62% (Figure 5b), so the headline rule recovers almost everything the search found. About 36% of tasks never receive a verified answer from the 4B model. ACO explores fewer distinct paths than ToT-only (38.6 against 43.6 of 243), because agents revisit paths that worked (Figure 5c).

### 4.5 Per category

**Table 3. Solve rate (%) per category, mean over seeds.**

| Category | Baseline | Sampling control | ToT-only | ToT+ACO | Verifier-as-solver |
|---|---|---|---|---|---|
| 2p_1d | 40.0 | 40.0 | 72.5 | 75.0 | 80.0 |
| 2p_2d | 22.5 | 30.0 | 63.3 | 63.3 | 90.0 |
| 2p_3d | 14.2 | 19.2 | 47.5 | 44.2 | 92.5 |
| 2p_4d | 7.5 | 14.2 | 31.7 | 34.2 | 87.5 |
| 2p_5d | 2.5 | 8.3 | 23.3 | 25.8 | 97.5 |
| 3p_1d | 17.5 | 25.8 | 77.5 | 77.5 | 92.5 |
| 4p_1d | 21.7 | 27.5 | 53.3 | 57.5 | 100.0 |
| 5p_1d | 25.0 | 35.8 | 64.2 | 68.3 | 92.5 |
| 6p_1d | 31.7 | 33.3 | 69.2 | 71.7 | 100.0 |
| 7p_1d | 35.0 | 42.5 | 71.7 | 75.8 | 95.0 |

![Figure 6](results/aggregate/analysis/figures/accuracy_by_rule_and_category.png)
**Figure 6.** Solve rate by selection rule and category, including the sampling control.

**Finding 8: difficulty grows with the number of days.** The swarm roughly doubles to triples the baseline in every category. The hardest tasks are 2 people over 4–5 days (long calendars, many candidate slots, where the 4B model's slot arithmetic fails), although they are easy for the verifier, which just enumerates. ACO is ahead in 7 of 10 categories, equal in 2 and behind in 1 (Table 3), consistent with a small, uneven effect.

Tables and figures are generated from the shipped logs into `results/aggregate/analysis/`; the full report is `results/aggregate/main/report.txt`.

---

## 5. Installation

Requires Python ≥ 3.10 (developed with 3.12). Commands are for PowerShell, run from this folder; `scripts/run_all.sh` is the bash equivalent of the driver.

```powershell
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -e ".[dev,analysis]"
copy .env.example .env                       # then set OPENROUTER_API_KEY in .env
.venv\Scripts\python.exe -m pytest -q        # expect: 163 passed
```
Package versions are pinned in `requirements.lock`. An API key is needed only for paid runs; replay, evaluation, tables and figures need none.

## 6. Running experiments

Settings live in `configs/`, one YAML per configuration. Every run script accepts `--config configs/<name>.yaml`; command-line flags override the file.

| Config | Script | Runs |
|---|---|---|
| `configs/baseline.yaml` | `scripts/run_baseline.py` | single-call baseline |
| `configs/sampling_control.yaml` | `scripts/run_sampling_control.py` | 48-sample control |
| `configs/tot_only.yaml` | `scripts/run_experiment.py` | ToT-only |
| `configs/tot_aco.yaml` | `scripts/run_experiment.py` | ToT+ACO |
| `configs/verifier_solver.yaml` | `scripts/run_verifier_solver.py` | verifier-as-solver (free) |

**One run**
```powershell
.venv\Scripts\python.exe scripts\run_experiment.py --config configs\tot_aco.yaml --seed 0
```

**Full reproduction** (one step at a time; paid unless the cache already holds the calls)
```powershell
.\scripts\run_experiments.ps1 -Step all -DryRun       # only print the commands
.\scripts\run_experiments.ps1 -Step smoke             # tiny live test, about $0.02
.\scripts\run_experiments.ps1 -Step baseline          # then: tot_only, tot_aco, sampling, verifier
.\scripts\run_experiments.ps1 -Step tot_aco -Seeds 0  # a single seed
.\scripts\run_experiments.ps1 -Step evaluate          # derive every rule and aggregate (free)
```

**Tables, figures and evaluation** (free, offline)
```powershell
.venv\Scripts\python.exe scripts\make_tables.py              # -> results\aggregate\analysis\tables\
.venv\Scripts\python.exe scripts\make_figures.py             # -> results\aggregate\analysis\figures\
.venv\Scripts\python.exe scripts\investigate_aco_effect.py   # best-of-all investigation
.venv\Scripts\python.exe scripts\evaluate.py --data_path results\runs\tot_aco\seed_0\predictions.json
```

Run one process at a time (they share one cache file), never delete the cache, and agree on a budget before any paid run.

## 7. Replaying the results without API calls

With the shipped cache at `results/cache/llm_cache.sqlite`, any run can be replayed at zero cost. `--max_cost_usd 0` guarantees that nothing is paid: a cache miss stops the run.

```powershell
.venv\Scripts\python.exe scripts\run_experiment.py --config configs\tot_aco.yaml --seed 0 --max_cost_usd 0 --run_dir results\replay\tot_aco\seed_0
```
A replay of seed 0 for ToT-only and ToT+ACO (115,200 cache hits each, no paid call) reproduced the stored predictions exactly.

> **Cache archive (about 430 MB):** _link and SHA-256 checksum to be added_. The cache is not stored in git; place it at `results/cache/llm_cache.sqlite`.

## 8. Repository layout

```
configs/         one YAML per reported configuration
data/            curated_400.json (test), dev_100.json (dev), manifest.json (hashes),
                 verifier_known_exceptions.json
src/swarm_planner/
  tot/           tree definition (levels.py), prompts, walk logic (graph.py)
  aco/           branch probabilities (selection.py), pheromone update (pheromone.py)
  verifier/      task parser and scorer
  llm/           gateway, cache, retry logic
  solver.py      agents and iterations loop
  baseline.py    baseline, sampling control, verifier-as-solver
  selection_rules.py, derive.py, metrics.py, stats.py    selection rules, offline evaluation
scripts/         run_*.py, run_experiments.ps1, run_all.sh, evaluate*.py, make_tables.py,
                 make_figures.py, investigate_aco_effect.py, build_datasets.py,
                 audit_verifier.py, make_release_manifest.py, path-table scripts
tests/           163 tests
results/
  runs/<config>/seed_<s>/   per-run outputs (Section 9)
  aggregate/                main report, analysis tables and figures
  path_table/               all 243 paths of 20 dev tasks (design analysis)
  verifier_audit/           verifier checked against all 1,000 gold answers
  cache/                    LLM response cache (not in git)
```

## 9. Outputs and logs

Each run writes to `results/runs/<config>/seed_<s>/`:

| File | Content |
|---|---|
| `predictions.json` | the dataset with our answer per task (headline rule), readable by the official evaluator |
| `events.jsonl.gz` | full event log: resolved config, git commit, installed packages, dataset hash; per iteration the pheromone before and after the update, each agent's branch probabilities, path, answer and verifier result; one record per LLM call (request hash, tokens, cost, latency, provider, cache hit) |
| `summary.json` | totals: tasks, calls, cache hits, cost |
| `config.resolved.json` | every setting the run actually used |
| `derived/` | one prediction file per selection rule, `per_task.csv`, `selection_report.json` |

The aggregates in `results/aggregate/main/` (`report.txt`, `table_main.csv`, `per_category.csv`, `paired_tests.csv`) are computed from these logs. `scripts/make_release_manifest.py` writes a SHA-256 manifest (`results/MANIFEST.sha256`) for the release archive.

## 10. Cost

| Run (400 tasks) | LLM calls | Cost (cold cache) |
|---|---|---|
| Baseline | 400 | $0.05 |
| Sampling control | 19,200 | $2.20 |
| ToT-only | 115,200 | about $9.0 |
| ToT+ACO | 115,200 | about $8.0 |

All reported runs together (3 seeds, shared cache) cost about **$32.1** on DeepInfra ($0.05 per million input tokens, $0.10 per million output tokens).

## 11. Limitations

- **The verifier is effectively a solver.** It enumerates every valid slot and alone reaches 92.75%. The system is therefore verifier-guided generation (the SLMs propose, the verifier judges), and an exact verifier is a weak test of ACO's credit assignment. A learned reward model or a feasibility-only checker is future work.
- **Solve rate undercounts valid answers.** On the 166 tasks with several equally good answers, any slot other than the gold one counts as wrong, so no system can reach 100%.
- **ACO's gain in solve rate is small and inconsistent** (+1.9, significant in 1 of 3 seeds). The two modes draw independent random paths, so the comparison carries sampling noise; we did not re-run with common random numbers.
- **One model, one provider, temperature 0.** The cache fixes one realisation of the provider's slightly non-deterministic output. The sampling control was tested at temperature 0.7 only. The baseline is about 3 points below the first version's (21.75% vs 24.75%), due to provider, date and temperature-0 noise.
- **The model is the limit:** about 36% of tasks never get a verified answer from the 4B model in 48 walks.
- **Curated subset:** 400 of the 1,000 tasks. Design decisions rest on a dev analysis of only 20 tasks, so their intervals are wide.
- **The headline rule was chosen with ACO in mind.** It was fixed before the test runs, on dev evidence, and every alternative is reported (Table 2).

## 12. Citation

_Paper reference to be added._

NATURAL PLAN: Zheng et al., 2024, Google DeepMind, <https://github.com/google-deepmind/natural-plan>. The official evaluator in `scripts/evaluate.py` keeps its original Apache-2.0 license header.
