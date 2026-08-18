from __future__ import annotations

import random
from collections import Counter, defaultdict
from typing import Iterable

import networkx as nx

from .config import Config

Group = tuple[int, ...]


def generate_pairwise_graph_groups(cfg: Config, seed: int) -> list[Group]:
    """Generate a simple random d-regular graph and return edges as 2-agent groups."""
    cfg.validate()
    graph = nx.random_regular_graph(d=cfg.d, n=cfg.N, seed=seed)
    groups = [tuple(sorted((int(u), int(v)))) for u, v in graph.edges()]
    groups = sorted(groups)
    validate_groups(groups, cfg.N, expected_degree=cfg.d, expected_size=2)
    return groups


def _weighted_sample_without_replacement(
    nodes: list[int],
    weights: list[int],
    k: int,
    rng: random.Random,
) -> list[int]:
    """Small dependency-free weighted sample without replacement."""
    selected: list[int] = []
    candidates = nodes[:]
    candidate_weights = weights[:]
    for _ in range(k):
        total = sum(candidate_weights)
        if total <= 0:
            raise ValueError("Cannot sample from zero total weight.")
        threshold = rng.random() * total
        cumulative = 0.0
        chosen_idx = 0
        for idx, weight in enumerate(candidate_weights):
            cumulative += weight
            if cumulative >= threshold:
                chosen_idx = idx
                break
        selected.append(candidates.pop(chosen_idx))
        candidate_weights.pop(chosen_idx)
    return selected


def generate_regular_uniform_hypergraph_groups(
    cfg: Config,
    seed: int,
    max_attempts: int = 100_000,
) -> tuple[list[Group], int]:
    """Generate a simple k-uniform d-regular hypergraph.

    The first version of the project used whole-configuration rejection sampling:
    create all node stubs, shuffle them, partition into k-sized groups, then reject
    the whole draw if any group contains a repeated node. That is fine for the
    baseline N=24,d=3,k=4 case, but it becomes inefficient for larger hyperedges
    such as N=50,d=4,k=8.

    This implementation uses a randomized degree-preserving greedy construction
    with restarts. Each candidate hyperedge samples k distinct nodes with
    probability proportional to remaining degree, then decrements those degrees.
    It still enforces the same hard constraints used by the thesis design:
    - every hyperedge has exactly k distinct members;
    - every node appears in exactly d hyperedges;
    - duplicate hyperedges are rejected;
    - N*d is divisible by k.

    Returns:
        (groups, attempts_used), where attempts_used is the number of full
        restarts required to obtain a valid hypergraph.
    """
    cfg.validate()
    n_groups = (cfg.N * cfg.d) // cfg.hyperedge_size
    master_rng = random.Random(seed)

    for attempt in range(1, max_attempts + 1):
        rng = random.Random(master_rng.randrange(0, 2**63 - 1))
        remaining = [cfg.d for _ in range(cfg.N)]
        groups: list[Group] = []
        seen_groups: set[Group] = set()
        failed = False

        for _group_id in range(n_groups):
            made_group = False

            # Local retries handle occasional duplicate hyperedges or awkward tails
            # without throwing away the whole construction too quickly.
            for _local_retry in range(1_000):
                available = [node for node, degree_left in enumerate(remaining) if degree_left > 0]
                if len(available) < cfg.hyperedge_size:
                    failed = True
                    break

                weights = [remaining[node] for node in available]
                chosen = _weighted_sample_without_replacement(
                    available,
                    weights,
                    cfg.hyperedge_size,
                    rng,
                )
                group = tuple(sorted(chosen))

                if group in seen_groups:
                    continue

                # Tentatively accept this group.
                seen_groups.add(group)
                groups.append(group)
                for node in group:
                    remaining[node] -= 1
                made_group = True
                break

            if failed or not made_group:
                failed = True
                break

        if failed:
            continue

        if all(degree_left == 0 for degree_left in remaining):
            groups = sorted(groups)
            validate_groups(
                groups,
                cfg.N,
                expected_degree=cfg.d,
                expected_size=cfg.hyperedge_size,
            )
            return groups, attempt

    raise RuntimeError(
        f"Could not generate valid {cfg.hyperedge_size}-uniform {cfg.d}-regular "
        f"hypergraph after {max_attempts} restarts. Consider using a different "
        f"N/d/k combination or increasing max_attempts."
    )


def degree_by_agent(groups: Iterable[Group], n_agents: int) -> dict[int, int]:
    counts: Counter[int] = Counter()
    for group in groups:
        for agent_id in group:
            counts[agent_id] += 1
    return {agent_id: counts[agent_id] for agent_id in range(n_agents)}


def incident_groups_by_agent(groups: list[Group], n_agents: int) -> dict[int, list[int]]:
    incident: dict[int, list[int]] = defaultdict(list)
    for group_id, members in enumerate(groups):
        for agent_id in members:
            incident[agent_id].append(group_id)
    return {agent_id: incident.get(agent_id, []) for agent_id in range(n_agents)}


def coplayers_multiset(agent_id: int, groups: list[Group], incident: dict[int, list[int]]) -> list[int]:
    """Return co-players across incident groups as a multiset.

    If the same co-player appears with agent_id in multiple groups, it appears multiple times.
    This follows the local-neighborhood-as-encounters interpretation.
    """
    peers: list[int] = []
    for group_id in incident[agent_id]:
        peers.extend([peer for peer in groups[group_id] if peer != agent_id])
    return peers


def validate_groups(
    groups: list[Group],
    n_agents: int,
    expected_degree: int | None = None,
    expected_size: int | None = None,
) -> None:
    if not groups:
        raise ValueError("groups cannot be empty.")

    all_agents = set(range(n_agents))
    seen_agents = set()
    for group in groups:
        if expected_size is not None and len(group) != expected_size:
            raise ValueError(f"Expected group size {expected_size}, got {group}.")
        if len(set(group)) != len(group):
            raise ValueError(f"Group has duplicate members: {group}.")
        if not set(group).issubset(all_agents):
            raise ValueError(f"Group contains unknown agent: {group}.")
        seen_agents.update(group)

    if seen_agents != all_agents:
        missing = sorted(all_agents - seen_agents)
        raise ValueError(f"Some agents are not in any group: {missing}.")

    if expected_degree is not None:
        deg = degree_by_agent(groups, n_agents)
        bad = {agent: d for agent, d in deg.items() if d != expected_degree}
        if bad:
            raise ValueError(f"Degree mismatch: {bad}")
