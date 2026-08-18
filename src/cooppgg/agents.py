from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass
class AgentDecision:
    contribution: int
    reason: str = ""
    fallback_used: int = 0
    raw_response: str = ""


class ConditionalCooperator:
    """Transparent conditional-cooperation ABM baseline.

    Decision rule:
        c_next = clip(round(beta * prev_local_mean + (1-beta) * prev_self + noise), 0, E)
    """

    def __init__(
        self,
        endowment: int,
        beta: float = 0.7,
        noise_probs: tuple[float, float, float] = (0.1, 0.8, 0.1),
    ):
        self.endowment = endowment
        self.beta = beta
        self.noise_probs = noise_probs

    def decide(
        self,
        rng: random.Random,
        prev_self: int | None,
        prev_local_mean: float | None,
        prev_payoff: float | None = None,
        prev_prev_payoff: float | None = None,
    ) -> AgentDecision:
        if prev_self is None or prev_local_mean is None:
            contribution = rng.randint(0, self.endowment)
            return AgentDecision(contribution=contribution, reason="initial_random")

        noise = rng.choices([-1, 0, 1], weights=self.noise_probs, k=1)[0]
        raw = round(self.beta * prev_local_mean + (1 - self.beta) * prev_self + noise)
        contribution = max(0, min(self.endowment, int(raw)))
        return AgentDecision(
            contribution=contribution,
            reason=f"conditional_cooperator(beta={self.beta}, noise={noise})",
        )


class FreeRider:
    def __init__(self, endowment: int):
        self.endowment = endowment

    def decide(
        self,
        rng: random.Random,
        prev_self: int | None,
        prev_local_mean: float | None,
        prev_payoff: float | None = None,
        prev_prev_payoff: float | None = None,
    ) -> AgentDecision:
        return AgentDecision(contribution=0, reason="free_rider")


class RandomContributor:
    def __init__(self, endowment: int):
        self.endowment = endowment

    def decide(
        self,
        rng: random.Random,
        prev_self: int | None,
        prev_local_mean: float | None,
        prev_payoff: float | None = None,
        prev_prev_payoff: float | None = None,
    ) -> AgentDecision:
        return AgentDecision(contribution=rng.randint(0, self.endowment), reason="random")


class PayoffSensitiveConditionalCooperator:
    """Conditional cooperator with simple payoff-sensitive adaptation.

    This is intended as a robustness/validation ABM variant, not as a hidden
    replacement for the primary heterogeneous baseline.

    Intuition:
    - In the first round, contribute randomly.
    - With contribution history but insufficient payoff history, behave like a
      standard conditional cooperator.
    - If payoff improved relative to the previous round, mostly keep the current
      contribution, while still moving mildly toward the local contribution norm.
    - If payoff worsened and the agent contributed more than local co-players,
      reduce contribution toward the local norm and by an additional step.
    - If payoff worsened but the agent contributed less than/equal to local peers,
      move toward the local norm without the extra punishment step.

    This makes contributions responsive to payoff feedback, unlike the purely
    contribution-following conditional cooperator.
    """

    def __init__(
        self,
        endowment: int,
        beta: float = 0.7,
        noise_probs: tuple[float, float, float] = (0.1, 0.8, 0.1),
        payoff_step: int = 2,
        win_stay_weight: float = 0.25,
        lose_shift_weight: float = 0.85,
    ):
        self.endowment = endowment
        self.beta = beta
        self.noise_probs = noise_probs
        self.payoff_step = payoff_step
        self.win_stay_weight = win_stay_weight
        self.lose_shift_weight = lose_shift_weight

    def decide(
        self,
        rng: random.Random,
        prev_self: int | None,
        prev_local_mean: float | None,
        prev_payoff: float | None = None,
        prev_prev_payoff: float | None = None,
    ) -> AgentDecision:
        if prev_self is None or prev_local_mean is None:
            contribution = rng.randint(0, self.endowment)
            return AgentDecision(contribution=contribution, reason="initial_random_payoff_sensitive")

        noise = rng.choices([-1, 0, 1], weights=self.noise_probs, k=1)[0]
        local_gap = prev_local_mean - prev_self

        # If there is not enough payoff history yet, fall back to ordinary
        # conditional cooperation for the first adaptive step.
        if prev_payoff is None or prev_prev_payoff is None:
            raw = round(self.beta * prev_local_mean + (1 - self.beta) * prev_self + noise)
            reason = f"payoff_sensitive_warmup_conditional(beta={self.beta}, noise={noise})"
        else:
            payoff_delta = prev_payoff - prev_prev_payoff
            if payoff_delta >= 0:
                # Win-stay: keep most of the previous contribution, with mild
                # adjustment toward the local norm.
                raw = round(prev_self + self.win_stay_weight * local_gap + noise)
                reason = (
                    "payoff_sensitive_win_stay("
                    f"payoff_delta={payoff_delta:.3f}, weight={self.win_stay_weight}, noise={noise})"
                )
            else:
                # Lose-shift: move strongly toward local norm. If the agent was
                # contributing above the local norm and payoff fell, also reduce
                # by a small step to model exploitation sensitivity.
                adjustment = self.lose_shift_weight * local_gap
                if prev_self > prev_local_mean:
                    adjustment -= self.payoff_step
                raw = round(prev_self + adjustment + noise)
                reason = (
                    "payoff_sensitive_lose_shift("
                    f"payoff_delta={payoff_delta:.3f}, weight={self.lose_shift_weight}, "
                    f"step={self.payoff_step}, noise={noise})"
                )

        contribution = max(0, min(self.endowment, int(raw)))
        return AgentDecision(contribution=contribution, reason=reason)
