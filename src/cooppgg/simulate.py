from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict
from pathlib import Path
from typing import Literal

import pandas as pd

from .agents import (
    ConditionalCooperator,
    FreeRider,
    PayoffSensitiveConditionalCooperator,
    RandomContributor,
)
from .config import Config
from .env import PublicGoodsEnvironment
from .metrics import compute_round_metrics, summarize_run
from .structures import (
    generate_pairwise_graph_groups,
    generate_regular_uniform_hypergraph_groups,
)

StructureName = Literal["graph", "hypergraph"]
ArchitectureName = Literal[
    "homogeneous_conditional",
    "heterogeneous_behavioral",
    "payoff_sensitive_heterogeneous",
]


def structure_seed(base_seed: int, run_index: int, structure: str) -> int:
    offset = 10_000 if structure == "hypergraph" else 0
    return base_seed + offset + run_index


def agent_seed(base_seed: int, run_index: int, structure: str) -> int:
    offset = 20_000 if structure == "hypergraph" else 0
    return base_seed + offset + run_index


def generate_structure(cfg: Config, structure: StructureName, seed: int):
    if structure == "graph":
        groups = generate_pairwise_graph_groups(cfg, seed=seed)
        meta = {"generation_attempts": 1}
    elif structure == "hypergraph":
        groups, attempts = generate_regular_uniform_hypergraph_groups(cfg, seed=seed)
        meta = {"generation_attempts": attempts}
    else:
        raise ValueError(f"Unknown structure: {structure}")
    return groups, meta


def _composition_counts(cfg: Config) -> dict[str, int]:
    """Convert composition shares into integer counts that sum to N.

    Uses largest-remainder rounding so the requested proportions stay close even
    when N is not divisible by 10/20/etc.
    """
    raw = {
        "conditional_cooperator": cfg.conditional_share * cfg.N,
        "free_rider": cfg.free_rider_share * cfg.N,
        "random_contributor": cfg.random_share * cfg.N,
    }
    counts = {name: int(value) for name, value in raw.items()}
    remainder = cfg.N - sum(counts.values())
    if remainder > 0:
        order = sorted(raw, key=lambda name: raw[name] - counts[name], reverse=True)
        for name in order[:remainder]:
            counts[name] += 1
    return counts


def build_agents(
    cfg: Config,
    architecture: ArchitectureName,
    rng: random.Random,
) -> tuple[dict[int, object], dict[int, str]]:
    """Create ABM agents for a run.

    homogeneous_conditional:
        Every agent uses the conditional-cooperation rule.

    heterogeneous_behavioral:
        Behaviourally mixed population using cfg.conditional_share,
        cfg.free_rider_share, and cfg.random_share. Conditional agents use
        ordinary local-average conditional cooperation.

    payoff_sensitive_heterogeneous:
        Same 50/30/20-style population composition, but conditional agents use
        payoff-sensitive win-stay/lose-shift conditional cooperation. Free-rider
        and random/noisy agents remain unchanged.

        Default for N=24:
        - 12 conditional/payoff-sensitive conditional cooperators
        - 7 free-riders
        - 5 random contributors
    """
    if architecture == "homogeneous_conditional":
        agents = {
            agent_id: ConditionalCooperator(
                endowment=cfg.endowment,
                beta=cfg.beta,
                noise_probs=cfg.noise_probs,
            )
            for agent_id in range(cfg.N)
        }
        agent_types = {agent_id: "conditional_cooperator" for agent_id in range(cfg.N)}
        return agents, agent_types

    if architecture in {"heterogeneous_behavioral", "payoff_sensitive_heterogeneous"}:
        counts = _composition_counts(cfg)
        types = (
            ["conditional_cooperator"] * counts["conditional_cooperator"]
            + ["free_rider"] * counts["free_rider"]
            + ["random_contributor"] * counts["random_contributor"]
        )
        rng.shuffle(types)

        agents: dict[int, object] = {}
        agent_types: dict[int, str] = {}
        for agent_id, agent_type in enumerate(types):
            agent_types[agent_id] = agent_type
            if agent_type == "conditional_cooperator":
                if architecture == "payoff_sensitive_heterogeneous":
                    agents[agent_id] = PayoffSensitiveConditionalCooperator(
                        endowment=cfg.endowment,
                        beta=cfg.beta,
                        noise_probs=cfg.noise_probs,
                        payoff_step=cfg.payoff_step,
                        win_stay_weight=cfg.win_stay_weight,
                        lose_shift_weight=cfg.lose_shift_weight,
                    )
                    agent_types[agent_id] = "payoff_sensitive_conditional_cooperator"
                else:
                    agents[agent_id] = ConditionalCooperator(
                        endowment=cfg.endowment,
                        beta=cfg.beta,
                        noise_probs=cfg.noise_probs,
                    )
            elif agent_type == "free_rider":
                agents[agent_id] = FreeRider(endowment=cfg.endowment)
            elif agent_type == "random_contributor":
                agents[agent_id] = RandomContributor(endowment=cfg.endowment)
            else:
                raise RuntimeError(f"Unknown agent type: {agent_type}")
        return agents, agent_types

    raise ValueError(f"Unknown architecture: {architecture}")

def run_abm_once(
    cfg: Config,
    structure: StructureName,
    run_index: int,
    base_seed: int = 12345,
    architecture: ArchitectureName = "homogeneous_conditional",
) -> tuple[list[dict], list[dict], list[dict], dict]:
    """Run one ABM simulation and return logs.

    Returns:
        agent_log, group_log, structure_log, run_summary
    """
    cfg.validate()
    s_seed = structure_seed(base_seed, run_index, structure)
    a_seed = agent_seed(base_seed, run_index, structure)

    groups, structure_meta = generate_structure(cfg, structure, seed=s_seed)
    env = PublicGoodsEnvironment(cfg=cfg, groups=groups, structure=structure)
    rng = random.Random(a_seed)
    agents, agent_types = build_agents(cfg, architecture=architecture, rng=rng)

    run_id = f"{structure}_{architecture}_run{run_index:04d}"
    cfg_hash = hashlib.sha256(json.dumps(asdict(cfg), sort_keys=True).encode()).hexdigest()[:12]

    agent_log: list[dict] = []
    group_log: list[dict] = []
    structure_log: list[dict] = []

    for group_id, members in enumerate(groups):
        structure_log.append(
            {
                "run_id": run_id,
                "run_index": run_index,
                "structure": structure,
                "architecture": architecture,
                "group_id": group_id,
                "members": json.dumps(list(members)),
                "group_size": len(members),
                "structure_seed": s_seed,
                "agent_seed": a_seed,
                "generation_attempts": structure_meta["generation_attempts"],
                "config_hash": cfg_hash,
            }
        )

    previous_contributions: dict[int, int] | None = None
    previous_payoffs: dict[int, float] | None = None
    previous_previous_payoffs: dict[int, float] | None = None
    cumulative_payoffs = {agent_id: 0.0 for agent_id in range(cfg.N)}

    for round_id in range(1, cfg.rounds + 1):
        contributions: dict[int, int] = {}
        local_mean_prev_by_agent: dict[int, float | None] = {}
        decisions: dict[int, object] = {}

        for agent_id, agent in agents.items():
            prev_self = None if previous_contributions is None else previous_contributions[agent_id]
            prev_local_mean = env.local_mean(agent_id, previous_contributions)
            local_mean_prev_by_agent[agent_id] = prev_local_mean
            prev_payoff = None if previous_payoffs is None else previous_payoffs[agent_id]
            prev_prev_payoff = (
                None if previous_previous_payoffs is None else previous_previous_payoffs[agent_id]
            )
            decision = agent.decide(
                rng,
                prev_self=prev_self,
                prev_local_mean=prev_local_mean,
                prev_payoff=prev_payoff,
                prev_prev_payoff=prev_prev_payoff,
            )
            decisions[agent_id] = decision
            contributions[agent_id] = decision.contribution

        payoff_result = env.compute_payoffs(contributions)

        for agent_id in range(cfg.N):
            payoff = payoff_result.payoffs[agent_id]
            cumulative_payoffs[agent_id] += payoff
            decision = decisions[agent_id]
            agent_log.append(
                {
                    "run_id": run_id,
                    "run_index": run_index,
                    "round": round_id,
                    "agent_id": agent_id,
                    "structure": structure,
                    "architecture": architecture,
                    "agent_type": agent_types[agent_id],
                    "contribution": contributions[agent_id],
                    "contribution_rate": contributions[agent_id] / cfg.endowment,
                    "payoff": payoff,
                    "cumulative_payoff": cumulative_payoffs[agent_id],
                    "local_mean_prev": local_mean_prev_by_agent[agent_id],
                    "local_mean_prev_rate": None
                    if local_mean_prev_by_agent[agent_id] is None
                    else local_mean_prev_by_agent[agent_id] / cfg.endowment,
                    "prev_self_contribution": None
                    if previous_contributions is None
                    else previous_contributions[agent_id],
                    "prev_payoff": None if previous_payoffs is None else previous_payoffs[agent_id],
                    "prev_prev_payoff": None
                    if previous_previous_payoffs is None
                    else previous_previous_payoffs[agent_id],
                    "fallback_used": decision.fallback_used,
                    "reason": decision.reason,
                    "config_hash": cfg_hash,
                }
            )

        for group_id, members in enumerate(groups):
            member_contribs = {agent_id: contributions[agent_id] for agent_id in members}
            group_log.append(
                {
                    "run_id": run_id,
                    "run_index": run_index,
                    "round": round_id,
                    "group_id": group_id,
                    "structure": structure,
                    "architecture": architecture,
                    "members": json.dumps(list(members)),
                    "group_size": len(members),
                    "group_total": payoff_result.group_totals[group_id],
                    "group_bonus_per_member": payoff_result.group_bonus[group_id],
                    "mean_raw_contribution": sum(member_contribs.values()) / len(member_contribs),
                    "mean_contribution_rate": sum(member_contribs.values())
                    / (len(member_contribs) * cfg.endowment),
                    "member_contributions": json.dumps(member_contribs),
                    "config_hash": cfg_hash,
                }
            )

        previous_contributions = contributions
        previous_previous_payoffs = previous_payoffs
        previous_payoffs = payoff_result.payoffs

    run_summary = summarize_run(pd.DataFrame(agent_log), pd.DataFrame(group_log), cfg)
    run_summary.update(
        {
            "run_id": run_id,
            "run_index": run_index,
            "structure": structure,
            "architecture": architecture,
            "structure_seed": s_seed,
            "agent_seed": a_seed,
            "generation_attempts": structure_meta["generation_attempts"],
            "N": cfg.N,
            "d": cfg.d,
            "hyperedge_size": cfg.hyperedge_size,
            "endowment": cfg.endowment,
            "alpha": cfg.alpha,
            "beta": cfg.beta,
            "conditional_share": cfg.conditional_share,
            "free_rider_share": cfg.free_rider_share,
            "random_share": cfg.random_share,
            "payoff_step": cfg.payoff_step,
            "win_stay_weight": cfg.win_stay_weight,
            "lose_shift_weight": cfg.lose_shift_weight,
            "config_hash": cfg_hash,
        }
    )
    return agent_log, group_log, structure_log, run_summary


def run_abm_batch(
    cfg: Config,
    runs: int,
    structures: tuple[StructureName, ...] = ("graph", "hypergraph"),
    base_seed: int = 12345,
    outdir: str | Path = "outputs/abm_pilot",
    architecture: ArchitectureName = "homogeneous_conditional",
) -> dict[str, Path]:
    outpath = Path(outdir)
    outpath.mkdir(parents=True, exist_ok=True)

    all_agent_logs: list[dict] = []
    all_group_logs: list[dict] = []
    all_structure_logs: list[dict] = []
    all_run_summaries: list[dict] = []

    for structure in structures:
        for run_index in range(runs):
            agent_log, group_log, structure_log, run_summary = run_abm_once(
                cfg=cfg,
                structure=structure,
                run_index=run_index,
                base_seed=base_seed,
                architecture=architecture,
            )
            all_agent_logs.extend(agent_log)
            all_group_logs.extend(group_log)
            all_structure_logs.extend(structure_log)
            all_run_summaries.append(run_summary)

    agent_df = pd.DataFrame(all_agent_logs)
    group_df = pd.DataFrame(all_group_logs)
    structure_df = pd.DataFrame(all_structure_logs)
    summary_df = pd.DataFrame(all_run_summaries)
    round_metrics_df = compute_round_metrics(agent_df, cfg)

    files = {
        "agent_log": outpath / "agent_log.csv",
        "group_log": outpath / "group_log.csv",
        "structure_log": outpath / "structure_log.csv",
        "run_summary": outpath / "run_summary.csv",
        "round_metrics": outpath / "round_metrics.csv",
        "config": outpath / "config.json",
    }
    agent_df.to_csv(files["agent_log"], index=False)
    group_df.to_csv(files["group_log"], index=False)
    structure_df.to_csv(files["structure_log"], index=False)
    summary_df.to_csv(files["run_summary"], index=False)
    round_metrics_df.to_csv(files["round_metrics"], index=False)

    config_out = asdict(cfg)
    config_out["architecture"] = architecture
    config_out["agent_composition"] = (
        "100% conditional cooperators"
        if architecture == "homogeneous_conditional"
        else (
            f"{cfg.conditional_share:.2f} "
            f"{'payoff-sensitive conditional cooperators' if architecture == 'payoff_sensitive_heterogeneous' else 'conditional cooperators'}, "
            f"{cfg.free_rider_share:.2f} free-riders, "
            f"{cfg.random_share:.2f} random contributors"
        )
    )
    files["config"].write_text(json.dumps(config_out, indent=2), encoding="utf-8")
    return files
