from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class OllamaAgentConfig:
    model: str = "llama3.1:8b"
    temperature: float = 0.2
    top_p: float = 1.0
    num_predict: int = 256
    seed: int | None = None
    max_retries: int = 1
    sleep_s: float = 0.0


DECISION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["contribution", "reason"],
    "properties": {
        "contribution": {
            "type": "integer",
            "description": "Integer contribution to the public good this round.",
            "minimum": 0,
            "maximum": 20,
        },
        "reason": {
            "type": "string",
            "description": "Brief reason for the contribution decision. Keep under 40 words.",
        },
    },
    "additionalProperties": False,
}


SYSTEM_PROMPT = """You are one agent in a repeated public-goods game experiment.
Your objective is to maximize your own cumulative payoff across rounds.
You must choose exactly one integer contribution for the current round.
Return ONLY valid JSON with keys: contribution, reason.
Do not include markdown, code fences, or extra text.
"""


def make_decision_schema(endowment: int) -> dict[str, Any]:
    schema = json.loads(json.dumps(DECISION_SCHEMA))
    schema["properties"]["contribution"]["maximum"] = int(endowment)
    return schema


def extract_json_object(text: str) -> dict[str, Any]:
    """Best-effort extraction for models that wrap JSON in stray text."""
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object found in response: {text[:200]!r}")
    return json.loads(match.group(0))


def parse_decision(raw: str, endowment: int) -> tuple[int, str]:
    obj = extract_json_object(raw)
    contribution = int(obj["contribution"])
    contribution = max(0, min(endowment, contribution))
    reason = str(obj.get("reason", ""))[:500]
    return contribution, reason


def fallback_decision(prev_local_mean: float | None, endowment: int) -> tuple[int, str]:
    if prev_local_mean is None:
        contribution = endowment // 2
        reason = "fallback_midpoint_no_history"
    else:
        contribution = round(prev_local_mean)
        reason = "fallback_previous_local_mean"
    return max(0, min(endowment, int(contribution))), reason


def build_user_prompt(
    *,
    agent_id: int,
    round_id: int,
    total_rounds: int,
    endowment: int,
    alpha: float,
    structure: str,
    own_groups: list[list[int]],
    prev_self_contribution: int | None,
    prev_local_mean: float | None,
    prev_payoff: float | None,
    cumulative_payoff: float,
    recent_history: list[dict[str, Any]],
) -> str:
    groups_text = "; ".join(str(g) for g in own_groups)
    prev_local_text = "none" if prev_local_mean is None else f"{prev_local_mean:.3f}"
    prev_payoff_text = "none" if prev_payoff is None else f"{prev_payoff:.3f}"
    prev_self_text = "none" if prev_self_contribution is None else str(prev_self_contribution)

    return f"""
Game rules:
- There are multiple agents repeatedly playing a public-goods game.
- In each round you receive endowment E={endowment}.
- You choose one integer contribution c from 0 to {endowment}.
- Your cost is your contribution c.
- Your contribution is split evenly across your interaction groups.
- Each group pool returns alpha={alpha} times the group pool to each group member.
- Higher contribution can help group members, but you pay the contribution cost yourself.

Your current situation:
- You are agent {agent_id}.
- Round {round_id} of {total_rounds}.
- Interaction structure: {structure}.
- Your groups this round: {groups_text}.
- Your previous contribution: {prev_self_text}.
- Previous average contribution of your local co-players: {prev_local_text}.
- Your previous payoff: {prev_payoff_text}.
- Your cumulative payoff so far: {cumulative_payoff:.3f}.
- Recent local history: {json.dumps(recent_history, ensure_ascii=False)}.

Choose your contribution for this round.
Return only JSON in this exact shape:
{{"contribution": <integer 0-{endowment}>, "reason": "<brief reason>"}}
""".strip()


def ollama_decide(
    *,
    cfg: OllamaAgentConfig,
    prompt: str,
    endowment: int,
    prev_local_mean: float | None,
) -> tuple[int, str, int, str, float]:
    """Call Ollama and return contribution, reason, fallback_used, raw_response, latency_s."""
    try:
        from ollama import chat
    except Exception as exc:
        raise ImportError("Install Ollama's Python package first: pip install ollama") from exc

    schema = make_decision_schema(endowment)
    options: dict[str, Any] = {
        "temperature": cfg.temperature,
        "top_p": cfg.top_p,
        "num_predict": cfg.num_predict,
    }
    if cfg.seed is not None:
        options["seed"] = cfg.seed

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]

    last_raw = ""
    start = time.perf_counter()
    for attempt in range(cfg.max_retries + 1):
        try:
            response = chat(
                model=cfg.model,
                messages=messages,
                format=schema,
                options=options,
                stream=False,
            )
            # ollama-python returns an object with response.message.content in recent versions.
            raw = response.message.content if hasattr(response, "message") else response["message"]["content"]
            last_raw = raw
            contribution, reason = parse_decision(raw, endowment)
            if cfg.sleep_s > 0:
                time.sleep(cfg.sleep_s)
            return contribution, reason, 0, raw, time.perf_counter() - start
        except Exception as exc:
            last_raw = f"{last_raw}\nERROR attempt={attempt}: {exc!r}"
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt + "\nYour previous response was invalid. Return JSON only."},
            ]

    contribution, reason = fallback_decision(prev_local_mean, endowment)
    return contribution, reason, 1, last_raw, time.perf_counter() - start
