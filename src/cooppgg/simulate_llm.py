from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from .config import Config
from .env import PublicGoodsEnvironment
from .llm_ollama import OllamaAgentConfig, build_user_prompt, ollama_decide
from .metrics import compute_round_metrics, summarize_run
from .simulate import StructureName, generate_structure, structure_seed


def _agent_own_groups(agent_id: int, groups: list[tuple[int, ...]], incident: dict[int, list[int]]) -> list[list[int]]:
    return [list(groups[group_id]) for group_id in incident[agent_id]]


def _recent_history_for_agent(
    agent_id: int,
    agent_log: list[dict],
    memory_len: int,
) -> list[dict]:
    rows = [r for r in agent_log if r["agent_id"] == agent_id]
    rows = rows[-memory_len:]
    keep = []
    for r in rows:
        keep.append(
            {
                "round": r["round"],
                "own_contribution": r["contribution"],
                "own_payoff": round(float(r["payoff"]), 3),
                "local_mean_prev": None
                if r.get("local_mean_prev") is None or pd.isna(r.get("local_mean_prev"))
                else round(float(r["local_mean_prev"]), 3),
            }
        )
    return keep


def run_llm_ollama_once(
    *,
    cfg: Config,
    structure: StructureName,
    run_index: int,
    model: str,
    base_seed: int = 12345,
    temperature: float = 0.2,
    top_p: float = 1.0,
    num_predict: int = 256,
    max_retries: int = 1,
    sleep_s: float = 0.0,
) -> tuple[list[dict], list[dict], list[dict], dict]:
    cfg.validate()
    s_seed = structure_seed(base_seed, run_index, structure)
    groups, structure_meta = generate_structure(cfg, structure, seed=s_seed)
    env = PublicGoodsEnvironment(cfg=cfg, groups=groups, structure=structure)

    architecture = "llm_ollama"
    safe_model = model.replace(":", "_").replace("/", "_")
    run_id = f"{structure}_{architecture}_{safe_model}_run{run_index:04d}"
    cfg_hash = hashlib.sha256(json.dumps(asdict(cfg), sort_keys=True).encode()).hexdigest()[:12]

    llm_cfg = OllamaAgentConfig(
        model=model,
        temperature=temperature,
        top_p=top_p,
        num_predict=num_predict,
        seed=base_seed + run_index,
        max_retries=max_retries,
        sleep_s=sleep_s,
    )

    agent_log: list[dict] = []
    group_log: list[dict] = []
    structure_log: list[dict] = []
    previous_contributions: dict[int, int] | None = None
    previous_payoffs: dict[int, float] | None = None
    cumulative_payoffs = {agent_id: 0.0 for agent_id in range(cfg.N)}

    for group_id, members in enumerate(groups):
        structure_log.append(
            {
                "run_id": run_id,
                "run_index": run_index,
                "structure": structure,
                "architecture": architecture,
                "model": model,
                "group_id": group_id,
                "members": json.dumps(list(members)),
                "group_size": len(members),
                "structure_seed": s_seed,
                "generation_attempts": structure_meta["generation_attempts"],
                "config_hash": cfg_hash,
            }
        )

    for round_id in range(1, cfg.rounds + 1):
        contributions: dict[int, int] = {}
        decision_meta: dict[int, dict] = {}
        local_mean_prev_by_agent: dict[int, float | None] = {}

        # Simultaneous action: every LLM sees only previous-round information.
        for agent_id in range(cfg.N):
            prev_self = None if previous_contributions is None else previous_contributions[agent_id]
            prev_local_mean = env.local_mean(agent_id, previous_contributions)
            prev_payoff = None if previous_payoffs is None else previous_payoffs[agent_id]
            local_mean_prev_by_agent[agent_id] = prev_local_mean
            prompt = build_user_prompt(
                agent_id=agent_id,
                round_id=round_id,
                total_rounds=cfg.rounds,
                endowment=cfg.endowment,
                alpha=cfg.alpha,
                structure=structure,
                own_groups=_agent_own_groups(agent_id, groups, env.incident),
                prev_self_contribution=prev_self,
                prev_local_mean=prev_local_mean,
                prev_payoff=prev_payoff,
                cumulative_payoff=cumulative_payoffs[agent_id],
                recent_history=_recent_history_for_agent(agent_id, agent_log, cfg.memory_len),
            )
            contribution, reason, fallback_used, raw_response, latency_s = ollama_decide(
                cfg=llm_cfg,
                prompt=prompt,
                endowment=cfg.endowment,
                prev_local_mean=prev_local_mean,
            )
            contributions[agent_id] = contribution
            decision_meta[agent_id] = {
                "reason": reason,
                "fallback_used": fallback_used,
                "raw_response": raw_response,
                "latency_s": latency_s,
            }

        payoff_result = env.compute_payoffs(contributions)

        for agent_id in range(cfg.N):
            payoff = payoff_result.payoffs[agent_id]
            cumulative_payoffs[agent_id] += payoff
            meta = decision_meta[agent_id]
            agent_log.append(
                {
                    "run_id": run_id,
                    "run_index": run_index,
                    "round": round_id,
                    "agent_id": agent_id,
                    "structure": structure,
                    "architecture": architecture,
                    "model": model,
                    "agent_type": "llm_ollama_agent",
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
                    "fallback_used": meta["fallback_used"],
                    "reason": meta["reason"],
                    "raw_response": meta["raw_response"],
                    "latency_s": meta["latency_s"],
                    "temperature": temperature,
                    "top_p": top_p,
                    "num_predict": num_predict,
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
                    "model": model,
                    "members": json.dumps(list(members)),
                    "group_size": len(members),
                    "group_total": payoff_result.group_totals[group_id],
                    "group_bonus_per_member": payoff_result.group_bonus[group_id],
                    "mean_raw_contribution": sum(member_contribs.values()) / len(member_contribs),
                    "mean_contribution_rate": sum(member_contribs.values()) / (len(member_contribs) * cfg.endowment),
                    "member_contributions": json.dumps(member_contribs),
                    "config_hash": cfg_hash,
                }
            )

        previous_contributions = contributions
        previous_payoffs = payoff_result.payoffs

    run_summary = summarize_run(pd.DataFrame(agent_log), pd.DataFrame(group_log), cfg)
    run_summary.update(
        {
            "run_id": run_id,
            "run_index": run_index,
            "structure": structure,
            "architecture": architecture,
            "model": model,
            "structure_seed": s_seed,
            "generation_attempts": structure_meta["generation_attempts"],
            "N": cfg.N,
            "d": cfg.d,
            "hyperedge_size": cfg.hyperedge_size,
            "endowment": cfg.endowment,
            "alpha": cfg.alpha,
            "temperature": temperature,
            "top_p": top_p,
            "num_predict": num_predict,
            "config_hash": cfg_hash,
        }
    )
    return agent_log, group_log, structure_log, run_summary


def run_llm_ollama_batch(
    *,
    cfg: Config,
    models: list[str],
    runs: int,
    structures: tuple[StructureName, ...] = ("graph", "hypergraph"),
    base_seed: int = 12345,
    outdir: str | Path = "outputs/llm_ollama_pilot",
    temperature: float = 0.2,
    top_p: float = 1.0,
    num_predict: int = 256,
    max_retries: int = 1,
    sleep_s: float = 0.0,
) -> dict[str, Path]:
    outpath = Path(outdir)
    outpath.mkdir(parents=True, exist_ok=True)

    all_agent_logs: list[dict] = []
    all_group_logs: list[dict] = []
    all_structure_logs: list[dict] = []
    all_run_summaries: list[dict] = []

    for model in models:
        for structure in structures:
            for run_index in range(runs):
                print(f"Running model={model}, structure={structure}, run={run_index}, T={cfg.rounds}")
                agent_log, group_log, structure_log, run_summary = run_llm_ollama_once(
                    cfg=cfg,
                    structure=structure,
                    run_index=run_index,
                    model=model,
                    base_seed=base_seed,
                    temperature=temperature,
                    top_p=top_p,
                    num_predict=num_predict,
                    max_retries=max_retries,
                    sleep_s=sleep_s,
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
    config_out.update(
        {
            "models": models,
            "architecture": "llm_ollama",
            "temperature": temperature,
            "top_p": top_p,
            "num_predict": num_predict,
            "max_retries": max_retries,
        }
    )
    files["config"].write_text(json.dumps(config_out, indent=2), encoding="utf-8")
    return files
