from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    """Core simulation parameters.

    The defaults reproduce the current thesis baseline:
    N=24, d=3, hyperedge_size=4, T=30, E=20, alpha=0.60.
    """

    N: int = 24
    d: int = 3
    hyperedge_size: int = 4
    rounds: int = 30
    endowment: int = 20
    alpha: float = 0.60
    memory_len: int = 3
    final_window: int = 10
    convergence_epsilon: float = 0.05
    beta: float = 0.7
    noise_probs: tuple[float, float, float] = (0.1, 0.8, 0.1)

    # Heterogeneous ABM composition. Defaults approximate a 50/30/20 split.
    conditional_share: float = 0.50
    free_rider_share: float = 0.30
    random_share: float = 0.20

    # Payoff-sensitive ABM variant parameters. These only affect the
    # payoff_sensitive_heterogeneous architecture.
    payoff_step: int = 2
    win_stay_weight: float = 0.25
    lose_shift_weight: float = 0.85

    def validate(self) -> None:
        if self.N <= 0:
            raise ValueError("N must be positive.")
        if self.d <= 0:
            raise ValueError("d must be positive.")
        if self.hyperedge_size <= 1:
            raise ValueError("hyperedge_size must be at least 2.")
        if self.d >= self.N:
            raise ValueError("d must be smaller than N for a simple regular graph.")
        if (self.N * self.d) % 2 != 0:
            raise ValueError("N*d must be even for d-regular graph generation.")
        if (self.N * self.d) % self.hyperedge_size != 0:
            raise ValueError(
                "N*d must be divisible by hyperedge_size for regular hypergraph generation. "
                f"Got N={self.N}, d={self.d}, k={self.hyperedge_size}, N*d={self.N * self.d}."
            )
        if not (0 < self.alpha < 1):
            raise ValueError("alpha should be between 0 and 1 for an individual-level social dilemma.")
        if self.endowment <= 0:
            raise ValueError("endowment must be positive.")
        if self.rounds <= 0:
            raise ValueError("rounds must be positive.")
        if self.final_window <= 0 or self.final_window > self.rounds:
            raise ValueError("final_window must be between 1 and rounds.")

        if self.payoff_step < 0:
            raise ValueError("payoff_step must be non-negative.")
        if not (0 <= self.win_stay_weight <= 1):
            raise ValueError("win_stay_weight must be between 0 and 1.")
        if not (0 <= self.lose_shift_weight <= 1):
            raise ValueError("lose_shift_weight must be between 0 and 1.")

        shares = [self.conditional_share, self.free_rider_share, self.random_share]
        if any(x < 0 for x in shares):
            raise ValueError("Agent composition shares must be non-negative.")
        total_share = sum(shares)
        if abs(total_share - 1.0) > 1e-6:
            raise ValueError(
                "Agent composition shares must sum to 1.0. "
                f"Got {total_share:.6f}."
            )
