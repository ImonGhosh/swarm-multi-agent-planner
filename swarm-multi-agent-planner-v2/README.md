# Decentralized SLM Swarm Reasoning for Calendar Scheduling (v2)

Can a swarm of small language models plan together without a central manager, the way ants find good paths without a leader? This project explores that idea on a constrained planning task, calendar scheduling. Each agent reasons through a tree of alternative strategies, and Ant Colony Optimization (ACO) lets the swarm coordinate through shared pheromone: strategies that led to verified answers become more attractive for the agents that follow. The repository provides the full implementation, the experiments that test whether ACO really influences the search, and everything needed to reproduce them.

- **Paper:** _link to be added_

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

Large language models plan poorly on constrained tasks and are expensive to run at scale. This project studies whether a swarm of *small* models, with decentralized coordination through shared pheromone, can do better. The agents propose answers and a deterministic verifier judges them.

**Overall research question.** Can we merge the high-level semantic reasoning abilities of LLMs with the decentralised coordination principles of swarm intelligence to create a new form of collective semantic intelligence?

**Research sub-questions**
1. **Swarm:** does a swarm of SLM agents exploring alternative reasoning strategies outperform a single SLM?
2. **Structure:** is the swarm's gain over a single SLM due to its structured exploration, or simply due to more attempts?
3. **ACO and the search:** does ACO coordination, with no centralized manager agent, influence how the swarm searches?
4. **ACO and accuracy:** does ACO coordination improve the final solve rate compared with the same swarm without ACO?

---


## 2. Task and benchmark

**Source.** We use the **Calendar Scheduling** subset of **NATURAL PLAN** (Zheng et al., 2024, Google DeepMind), a benchmark of planning problems posed in natural language: <https://github.com/google-deepmind/natural-plan>.

**The task**
- Propose one meeting slot for 2 to 7 people, within work hours (9:00–17:00).
- The meeting lasts 30 or 60 minutes, and every person has busy intervals.
- Some tasks add preferences, such as meeting at the earliest availability or avoiding a time frame.
- The prompt contains everything the model needs, so no tools are used.
- The answer must follow a fixed format, for example:

> *Task:* Schedule one hour for Michelle, Steven and Jerry between 9:00 and 17:00 on Monday. Michelle is busy 11:00–12:00; Steven is busy 9:00–9:30, 11:30–12:00, 13:30–14:00, 15:30–16:00; Jerry is busy 9:00–9:30, 10:00–11:00, 11:30–12:30, 13:00–14:30, 15:30–16:00, 16:30–17:00.
> *Gold answer:* `Here is the proposed time: Monday, 14:30 - 15:30`

**Data**
- The 1,000 tasks form 10 categories of 100 tasks each: 2 to 7 people on one day (`2p_1d` … `7p_1d`), plus 2 people over 2 to 5 days (`2p_2d` … `2p_5d`).
- Each task comes as a 5-shot prompt, which the LLM sees, and as a 0-shot prompt, which the verifier parses.
- We build two subsets from the NATURAL PLAN source file :

| File | Tasks | Content | Use |
|---|---|---|---|
| `data/curated_400.json` | 400 | first 40 tasks of each category | **test set**: all reported results |
| `data/dev_100.json` | 100 | next 10 tasks of each category | design analysis only; no overlap with the test set |

**A note on the benchmark**
- The benchmark states that every task has a single solution.
- Checking all 1,000 tasks with our verifier, we observe 166 tasks with several equally good answers.
- The evaluator accepts only the gold answer, so no system can reach a 100% solve rate (see Section 11).

---


## 3. Method

### 3.1 The search loop

Every task is solved independently, and the pheromone is local to the task (reset at its start).

```
                                   ONE TASK
                                      |
                   pheromone table: every branch tau = 1.0
                                      |
                                      v
+-- ITERATION t = 1 ... 6 ---------------------------------------------------+
|                                                                            |
| Agent 1      Agent 2      Agent 3     ...     Agent 8     (in parallel)    |
|    |            |            |                   |                         |
|    v            v            v                   v                         |
| +--------------------------------------------------------------------+     |
| | WALK THE TREE: 5 levels, pick 1 of 3 branches at each level        |     |
| | TREE LEVELS: L1 parse -> L2 organise -> L3 availability ->         |     |
| |              L4 preferences -> L5 answer                           |     |
| |                                                                    |     |
| | In ToT-only mode: random branch selection with uniform probability |     |
| | With ACO enabled: branch selection probability ~ pheromone         |     |
| +--------------------------------------------------------------------+     |
|    |            |            |                   |                         |
|    v            v            v                   v                         |
| one proposed slot per agent                                                |
|    |                                                                       |
|    v                                                                       |
| VERIFIER scores every slot (0 ... 1.0)                                     |
|    |                                                                       |
|    v                                                                       |
| With ACO enabled: evaporate pheromone, then deposit on the branches of     |
| every walk the verifier scored 1.0                                         |
|                                                                            |
+----------------------------------------------------------------------------+
                                      |
                                      v
           48 scored answers (8 agents x 6 iterations), all logged
                                      |
                                      v
                       SELECTION RULE picks one answer
                                      |
                                      v
              "Here is the proposed time: Monday, 14:30 - 15:30"
```

- **Agent:** a single LLM agent, i.e. one instance of the SLM. Agents have no memory and do not talk to each other. With ACO enabled, they coordinate only indirectly, through the shared pheromone table (stigmergy, as ants do).
- **Agent trace/Walk:** the complete walk of one agent through the tree: its five branch choices, the intermediate outputs and the final answer (6 LLM calls).
- **Iteration:** one round of 8 agent traces run in parallel, followed by a pheromone update in ToT+ACO. Without ACO, the iterations are simply more random samples.
- **Budget:** 8 agents × 6 iterations = 48 agent traces = 288 LLM calls per task.
- **Caching:** identical LLM requests are cached, so agents that share a path prefix share calls.

### 3.2 Tree of Thoughts (`src/swarm_planner/tot/`)

Tree of Thoughts (ToT) breaks a problem into successive reasoning levels and offers alternative strategies, called branches, at each level. Ours is a fixed, hand-designed tree for calendar scheduling with 5 levels and 3 branches per level, which gives 3⁵ = 243 possible paths per task. An agent trace is one path through this tree. At every level, the agent receives the task and all earlier intermediate results and produces only the result for its chosen branch.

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

**Score**
```
hard-valid slot:   score = 0.5 + 0.5 × (preferences met / preferences total)     ->  0.5 ... 1.0
hard check failed: score = 0.49 × (hard checks passed / hard checks total)       ->  at most 0.39
```
Every valid answer therefore outranks every invalid one, and **verified** means a score of exactly 1.0.

The verifier is used for (a) scoring every answer, (b) deciding the pheromone deposit, and (c) the selection rule. Checked against all 1,000 gold answers, gold scores 1.0 and is a top-scoring slot in every task. Because the verifier enumerates every valid slot, it is also a strong solver on its own; we report that as a reference row (Section 4).

### 3.4 Ant Colony Optimization (`src/swarm_planner/aco/`)

Ant Colony Optimization (ACO; Dorigo, 1992) is a swarm-intelligence method inspired by how ants find short routes to food. Each ant knows nothing about the whole problem. It marks the route it took with pheromone, the pheromone evaporates over time, and later ants prefer routes with stronger marks. Good routes are thereby reinforced without any central control, a form of indirect coordination called stigmergy. Our adaptation follows Chari et al. (2025), who apply pheromone-based learning to reasoning paths of language models.

In our setting, the agents are the ants, a path through the tree is a route, and the verifier decides which paths deserve pheromone.

- **Pheromone table:** one value τ per branch (5 levels × 3 = 15 values), all starting at 1.0, so every branch initially has probability 1/3.
- **Branch choice:** at each level, an agent picks branch *j* with a probability proportional to its pheromone (*i* is the level, *k* runs over the three branches of that level).

  ![Branch selection probability](docs/images/aco_branch_probability.png)

- **Update after each iteration:** all pheromone evaporates by a fraction ρ, then the branches of every verified trace receive a deposit.

  ![Pheromone update](docs/images/aco_pheromone_update.png)

  ![Deposit rule](docs/images/aco_deposit_rule.png)

*Example* 
- Start with τ = (1, 1, 1). In iteration 1, two traces are verified and both used L1 Branch 1. After the update, τ = (0.9 + 2, 0.9, 0.9) = (2.9, 0.9, 0.9), so p ≈ (0.62, 0.19, 0.19) and about 62% of the agents start with this branch at L1 in iteration 2. 
- If no trace is verified, only evaporation applies; it scales all values equally, so the probabilities do not change.

### 3.5 Selection rules (`src/swarm_planner/selection_rules.py`)

After all 8 agents complete their walks for all 6 iterations, producing a total of (6 x 8)=48 walks, a selection rule picks the submitted answer. It changes the answer, not the search. Because all 48 answers are logged, every rule is computed offline from the same runs and all are reported. 

| Rule | What it picks |
|---|---|
| **`verified_last3` (headline)** | Among the answers of the **last 3 iterations** (4–6) that the verifier scores 1.0, the **earliest slot**. If there is none, the best answer of the whole run. |
| `verified_last2` | The same as above, but over the **last 2 iterations** (5–6). |
| `verified_vote_last3` | Among the verified answers of last 3 iterations, the **most frequent slot** (for tie-break: choose earliest). |
| `best_of_all` | The **best answer** of **all 48 walks**. |
| `best_of_last3` / `best_of_last2` | The **best answer** of the **last 3 / 2 iterations**. |
| `last_iteration` | The **best answer** of last iteration only (the rule of our first version). |
| `majority_vote` | The **most frequent answer** of **all 48**; the verifier is not used. |
| `early_stop` | The best answer up to the first iteration that contains a verified answer. |

Here, a "Best answer" is chosen by comparing the verifier scores, followed by the share of hard and soft preferences met.

We chose `verified_last3` as the headline selection rule for three reasons:
- **It reads the later iterations,** where the pheromone has had time to act, so it reflects what ACO's search produces. `best_of_all` would settle on the first verified answer and hide any effect of ACO.
- **It filters only verified results,** which keeps both swarm modes well above the baseline.
- A **dedicated dev-set only analysis** was used to finalize this as the main rule

### 3.6 Compared configurations

| Configuration | What it does | LLM calls per task |
|---|---|---|
| **Baseline** | one 5-shot call per task, temperature 0 | 1 |
| **Sampling control** | the same 5-shot prompt 48 times per task at temperature 0.7; the verifier picks the best answer | 48 |
| **ToT-only** | 8 × 6 walks, random branches selected at each level | 288 |
| **ToT+ACO** | 8 × 6 walks, pheromone-guided branch selection | 288 |

### 3.7 Evaluation: solve rate

We use the official NATURAL PLAN evaluator, unchanged (`scripts/evaluate.py`, Apache-2.0 header kept). The **solve rate** is the fraction of tasks whose answer, parsed into (day, start time, end time), matches the gold answer in all three components; the benchmark paper calls the same quantity exact match. A valid slot that differs from the gold slot counts as unsolved.

Statistics: mean ± SD over seeds 0, 1, 2; 95% bootstrap confidence intervals over tasks; paired exact McNemar tests per seed.

### 3.8 Setup and reproducibility

| Item | Value |
|---|---|
| Model | `google/gemma-3-4b-it` via OpenRouter, pinned to provider DeepInfra, no fallback |
| Generation | temperature 0, top_p 1, max 400 tokens |
| Seeds | 0, 1, 2; every random draw uses its own stream derived with `numpy.random.SeedSequence` from (seed, task, iteration, agent, level), so seeds are independent |
| LLM cache | SQLite file (`results/cache/llm_cache.sqlite`) storing each request and its answer once. Repeated requests return the stored answer, so runs are repeatable, resumable and replayable without API calls. |
| Cost cap | `--max_cost_usd` stops a run once it has paid that amount |

The model was chosen from five SLMs evaluated on the full 1,000 tasks: `gemma-3-4b-it` (4B) reached 22.9% against 25.5% for the best model, `gemma-2-9b-it` (9B), at less than half its size.

---

## 4. Results

All results use the 400 test tasks and report the solve rate as the mean over seeds 0, 1, 2. The swarm rows apply the headline selection rule `verified_last3`. The full results, including all selection rules and per-category tables, are in the paper: _link to be added_.

**Table 1. Solve rate.**

| Configuration | Solve rate (mean ± SD) |
|---|---|
| Baseline | **21.75% ± 0.4** |
| Sampling control | 27.7% ± 0.9 |
| ToT-only | **57.4% ± 0.3** |
| ToT+ACO | **59.3% ± 1.3** |

**Main findings**
1. The **swarm-based ToT and ToT+ACO configurations gain 36-38 points over the baseline** (Table 1)
2. The **tree structure carries the main gain** and it is not merely a result of repeated attempts (The Sampling control configuration reaches only 27.7%) (Table 1)
3. **ACO influences the search.** By iteration 6, 39.3% of ACO's walks produce verified results against 13.6% for ToT-only, which stays flat (Figure 1).
4. **The pheromone learns the right branches.** At the initial levels, ACO's favourite branch is the truly best one. At later levels, the choice matters less. (Figure 2)
5. **ACO's gain over ToT-only is small and inconsistent:** +1.9 points (95% CI [+0.3, +3.6]), significant in 1 of 3 seeds. So we claim that ACO influences the search, not that it beats ToT-only in accuracy.

![Figure 1](docs/images/verified_share_per_iteration.png)
**Figure 1.** Share of agent traces per iteration whose answer the verifier scores 1.0

![Figure 2](results/aggregate/analysis/figures/pheromone_vs_branch_quality.png)
**Figure 2.** ACO's pheromone against the true quality of each branch.

---


## 5. Installation

**Requirements**
- Python 3.10 or newer (developed with 3.12) and the [`uv`](https://docs.astral.sh/uv/) package manager.
- An OpenRouter API key, needed only for paid runs. Replaying runs, evaluation, tables and figures need no key.

**Setup.** Run these commands from this folder (the v2 project root), in PowerShell:

```powershell
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -e ".[dev,analysis]"
copy .env.example .env                       # then set OPENROUTER_API_KEY in .env
.venv\Scripts\python.exe -m pytest -q        # expect: 163 passed
```
- Package versions are pinned in `requirements.lock`.
- **Linux and macOS:** use `.venv/bin/python` and `cp` in these commands.

## 6. Running experiments

Settings live in `configs/`, one YAML per configuration. Every run script accepts `--config configs/<name>.yaml`; command-line flags override the file.

| Config | Script | Runs |
|---|---|---|
| `configs/baseline.yaml` | `scripts/run_baseline.py` | single-call baseline |
| `configs/sampling_control.yaml` | `scripts/run_sampling_control.py` | 48-sample control |
| `configs/tot_only.yaml` | `scripts/run_experiment.py` | ToT-only |
| `configs/tot_aco.yaml` | `scripts/run_experiment.py` | ToT+ACO |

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
.venv\Scripts\python.exe scripts\evaluate.py --data_path results\runs\tot_aco\seed_0\predictions.json  # official evaluator
```
**NOTES** :
- Run one process at a time (they share one cache file), never delete the cache, and agree on a budget before any paid run. 
- A new run overwrites the logs in its run folder; use `--run_dir <path>` to write elsewhere and keep the reported logs.

## 7. Replaying the results without API calls

With the LLM cache at `results/cache/llm_cache.sqlite`, any run can be replayed at zero cost. `--max_cost_usd 0` guarantees that nothing is paid: a cache miss stops the run.

```powershell
.venv\Scripts\python.exe scripts\run_experiment.py --config configs\tot_aco.yaml --seed 0 --max_cost_usd 0 --run_dir results\replay\tot_aco\seed_0
```

> **Getting the cache:** the cache file (about 570 MB) is too large for git and is shared on request. Place it at `results/cache/llm_cache.sqlite`.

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

Each run writes to `results/runs/<config>/seed_<s>/` (rerunning the same config and seed overwrites it):

| File | Content |
|---|---|
| `predictions.json` | the dataset with our answer per task (using headline selection rule), readable by the official evaluator |
| `events.jsonl.gz` | full event log: resolved config, git commit, installed packages, dataset hash; per iteration the pheromone before and after the update, each agent's branch probabilities, path, answer and verifier result; one record per LLM call (request hash, tokens, cost, latency, provider, cache hit) |
| `summary.json` | totals: tasks, calls, cache hits, cost |
| `config.resolved.json` | every setting the run actually used |
| `derived/` | one prediction file per selection rule, `per_task.csv`, `selection_report.json` |

The aggregates in `results/aggregate/main/` (`report.txt`, `table_main.csv`, `per_category.csv`, `paired_tests.csv`) are computed from these logs.

## 10. Cost

Money actually paid for all reported runs (400 tasks, 3 seeds each), on DeepInfra at $0.05 per million input tokens and $0.10 per million output tokens:

| Configuration | Runs | LLM calls per run | Paid in total |
|---|---|---|---|
| Baseline | 3 | 400 | $0.14 |
| Sampling control | 3 | 19,200 | $6.61 |
| ToT-only and ToT+ACO | 6 (3 seeds each) | 115,200 | $25.38 |
| **Total** | | | **$32.13** |

The six ToT runs share one cache, so identical requests were paid for only once: 176,394 distinct requests instead of 691,200 calls. Run alone on an empty cache, one ToT-only run costs about $9.0 and one ToT+ACO run about $8.0.

## 11. Limitations

- **The verifier is effectively a solver.** Our verifier is a near-perfect quality signal, which makes it a weak test of ACO's influence. A learned reward model is a better approach and can be future work.
- **Solve rate undercounts valid answers.** On the 166 tasks with several equally good answers, any slot other than the gold one counts as wrong, so no system can reach 100%.
- **ACO's gain in solve rate is small and inconsistent** (+1.9, significant in 1 of 3 seeds). So, we can only claim ACO influences the search process and is a valid decentralized approach.
- **One model, one provider, temperature 0.** The provider is not perfectly deterministic at temperature 0, so the cache keeps one answer per request.
- **The model is the limit:** about 36% of tasks never get a verified answer from the 4B model in 48 walks.
- **Curated subset & dev analysis:** We use a curated subset of only 400 tasks of the total 1,000. Also, design decisions rest on a dev analysis of only 20 tasks.
- **The headline selection rule was chosen with ACO in mind.** The rule was selected based on dev-set analysis since it reflected ACO's effect most clearly. For transparency, results for all alternative rules are reported parallelly.

## 12. Citation

_Paper reference to be added._

NATURAL PLAN: Zheng et al., 2024, Google DeepMind, <https://github.com/google-deepmind/natural-plan>. The official evaluator in `scripts/evaluate.py` keeps its original Apache-2.0 license header.
