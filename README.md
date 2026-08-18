# Higher-Order Cooperation in Public-Goods Games

Research code for studying cooperation among rule-based and LLM agents in graph and higher-order public-goods games.

## Research question

How does the structure of repeated social interaction affect the emergence and persistence of cooperation? This project compares public-goods games played on pairwise graphs with games played in higher-order groups represented by hypergraphs. It supports controlled comparisons between rule-based agent populations and agents driven by locally hosted large language models (LLMs).

This is active code from an ongoing master's thesis. Experimental specifications, analyses, implementation details, and the broader research direction may change. Results are provisional. The repository is a focused code sample and does not include every thesis output, exploratory run, or work-in-progress analysis.

## Graph and higher-order interactions

In the graph condition, each edge defines a two-agent interaction group. In the hypergraph condition, each hyperedge directly represents a group of more than two agents. Both structures are regular in the current design: every agent participates in the same number of groups. The comparison holds the individual participation degree fixed while changing whether interaction is organized pairwise or as irreducible higher-order groups.

For a `d`-regular, `k`-uniform hypergraph, `N*d` must be divisible by `k`. Invalid combinations are mathematically infeasible under exact regularity and are rejected by the configuration checks.

## Agent types

The rule-based simulations include homogeneous conditional cooperators and heterogeneous populations of conditional cooperators, free-riders, and random/noisy contributors. A payoff-sensitive robustness variant adds a simple win-stay/lose-shift response to changes in payoff while retaining the heterogeneous population composition.

The LLM simulations use models served locally through Ollama. Each agent receives a structured description of its local situation and returns a contribution decision. Local hosting keeps model inference separate from external hosted APIs; no API credentials are required by this repository. LLM experiments require a running Ollama installation and a locally available model.

## Baseline configuration

- Population: `N = 24`
- Participation degree: `d = 3`
- Hyperedge size: `k = 4`
- Rounds: `T = 30`, with shorter-horizon checks
- Endowment: `E = 20`
- Marginal per-capita return: `alpha = 0.60`
- Cost convention: each agent makes one contribution per round, split across its incident groups
- Heterogeneous rule-based population: 50% conditional cooperators, 30% free-riders, and 20% random/noisy contributors

## Installation

Use a recent Python 3 installation from the repository root:

```bash
python -m venv .venv
```

Activate the environment on macOS or Linux:

```bash
source .venv/bin/activate
```

Or on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Then install the dependencies:

```bash
python -m pip install -r requirements.txt
```

## Minimal smoke test

The smallest built-in test checks graph and hypergraph generation and runs three rounds for each structure without contacting an LLM:

```bash
python scripts/test_smoke.py
```

A successful run prints `Smoke test passed.`

## Example rule-based runs

Run a small payoff-sensitive pilot:

```bash
python scripts/run_abm_horizons.py --runs 20 --horizons 30 --N 24 --d 3 --hyperedge-size 4 --architecture payoff_sensitive_heterogeneous --outdir outputs/payoff_sensitive_pilot
python scripts/summarize_abm.py --indir outputs/payoff_sensitive_pilot --combined
```

Run the baseline across multiple horizons:

```bash
python scripts/run_abm_horizons.py --runs 100 --horizons 30 15 10 --endowment 20 --architecture heterogeneous_behavioral --outdir outputs/heterogeneous_horizons
```

The hypergraph generator uses a randomized degree-preserving greedy construction. It enforces uniform hyperedge size, equal participation degree, distinct members within each hyperedge, and no duplicate hyperedges.

## Locally hosted LLM runs

Install and start Ollama separately, then make a compatible model available locally. For example:

```bash
ollama pull llama3.1:8b
python scripts/test_ollama.py --model llama3.1:8b
```

Run a tiny graph-versus-hypergraph LLM simulation before scaling up:

```bash
python scripts/run_llm_ollama.py --models llama3.1:8b --runs 1 --rounds 3 --N 8 --d 2 --hyperedge-size 4 --outdir outputs/llm_smoke
```

LLM runs can be substantially slower than rule-based simulations. See [README_LLM_OLLAMA.md](README_LLM_OLLAMA.md) for additional commands.

## Repository structure

```text
.
|-- src/cooppgg/             Core structures, environments, agents, metrics, and simulations
|-- scripts/                 Smoke tests, experiment runners, summaries, and plotting tools
|-- requirements.txt         Python dependencies
|-- README_LLM_OLLAMA.md     Additional instructions for local LLM experiments
`-- README.md                Project overview and quick start
```

Generated data and figures are written under `outputs/` by default and are intentionally excluded from version control.

## Research status and scope

This public repository contains the reusable simulation code needed to inspect and run the graph and hypergraph models. It intentionally excludes virtual environments, bulk generated outputs, thesis documents, private notes, and unfinished analyses. No claim of final empirical results should be inferred from the current defaults or examples.
