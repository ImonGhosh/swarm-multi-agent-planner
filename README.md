# Decentralized SLM Swarm Reasoning for Constrained Planning

Can a decentralized swarm of small language models (SLMs) solve constrained planning tasks better than a single small model? This repository studies that question on the Calendar Scheduling task of NATURAL PLAN. Multiple agents of a 4B-parameter model explore a Tree of Thoughts of alternative reasoning strategies and coordinate through Ant Colony Optimization (ACO), without any manager agent.

## Versions

| Folder | Content |
|---|---|
| [`swarm-multi-agent-planner-v2/`](swarm-multi-agent-planner-v2/) | **Current version.** Full implementation, configurations, logged runs (3 seeds), analyses, reproduction steps and the [paper](swarm-multi-agent-planner-v2/paper/Decentralized%20SLM%20Swarm%20Reasoning%20for%20Constrained%20Planning.pdf). Start with its [README](swarm-multi-agent-planner-v2/README.md). |
| [`swarm-multi-agent-planner-v1/`](swarm-multi-agent-planner-v1/) | First version of the project and its paper, kept for reference. |
| [`docs/`](docs/) | Background material: the NATURAL PLAN paper, the project handbook and the SLM leaderboard used for model selection. |
