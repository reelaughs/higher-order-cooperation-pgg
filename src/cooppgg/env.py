from __future__ import annotations

from dataclasses import dataclass

from .config import Config
from .structures import Group, degree_by_agent, incident_groups_by_agent, coplayers_multiset


@dataclass
class PayoffResult:
    payoffs: dict[int, float]
    group_totals: dict[int, float]
    group_bonus: dict[int, float]


class PublicGoodsEnvironment:
    """Repeated public-goods environment with fixed-cost-per-individual accounting."""

    def __init__(self, cfg: Config, groups: list[Group], structure: str):
        cfg.validate()
        self.cfg = cfg
        self.groups = groups
        self.structure = structure
        self.degree = degree_by_agent(groups, cfg.N)
        self.incident = incident_groups_by_agent(groups, cfg.N)
        self.coplayers = {
            agent_id: coplayers_multiset(agent_id, groups, self.incident)
            for agent_id in range(cfg.N)
        }

    def local_mean(self, agent_id: int, contributions: dict[int, int] | None) -> float | None:
        if contributions is None:
            return None
        peers = self.coplayers[agent_id]
        if not peers:
            return None
        return sum(contributions[p] for p in peers) / len(peers)

    def compute_payoffs(self, contributions: dict[int, int]) -> PayoffResult:
        self._validate_contributions(contributions)

        group_totals: dict[int, float] = {}
        for group_id, members in enumerate(self.groups):
            group_totals[group_id] = sum(
                contributions[agent_id] / self.degree[agent_id]
                for agent_id in members
            )

        payoffs = {
            agent_id: float(self.cfg.endowment - contributions[agent_id])
            for agent_id in range(self.cfg.N)
        }
        group_bonus = {
            group_id: self.cfg.alpha * total
            for group_id, total in group_totals.items()
        }

        for group_id, members in enumerate(self.groups):
            bonus = group_bonus[group_id]
            for agent_id in members:
                payoffs[agent_id] += bonus

        return PayoffResult(payoffs=payoffs, group_totals=group_totals, group_bonus=group_bonus)

    def _validate_contributions(self, contributions: dict[int, int]) -> None:
        expected = set(range(self.cfg.N))
        got = set(contributions)
        if got != expected:
            raise ValueError(f"Contribution keys mismatch. Missing={expected-got}; extra={got-expected}")
        for agent_id, contribution in contributions.items():
            if not isinstance(contribution, int):
                raise TypeError(f"Contribution for agent {agent_id} is not int: {contribution!r}")
            if not (0 <= contribution <= self.cfg.endowment):
                raise ValueError(
                    f"Contribution for agent {agent_id}={contribution}; expected 0..{self.cfg.endowment}"
                )
