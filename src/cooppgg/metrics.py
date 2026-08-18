from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config


def compute_round_metrics(agent_df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    grouped = (
        agent_df.groupby(["run_id", "run_index", "structure", "architecture", "round"], as_index=False)
        .agg(
            cooperation_rate=("contribution_rate", "mean"),
            mean_contribution=("contribution", "mean"),
            sd_contribution=("contribution", "std"),
            var_contribution=("contribution", "var"),
            mean_payoff=("payoff", "mean"),
            sd_payoff=("payoff", "std"),
            mean_cumulative_payoff=("cumulative_payoff", "mean"),
        )
        .sort_values(["structure", "run_index", "round"])
    )
    grouped["sd_contribution_rate"] = grouped["sd_contribution"] / cfg.endowment
    grouped["var_contribution_rate"] = grouped["var_contribution"] / (cfg.endowment**2)
    return grouped


def compute_group_fragmentation(group_df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Round-level dispersion of group mean contributions within each run.

    If groups within the same run/round have very different mean contribution rates,
    fragmentation is high. If all groups are behaving similarly, it is low.
    """
    if group_df is None or group_df.empty:
        return pd.DataFrame()
    return (
        group_df.groupby(["run_id", "run_index", "structure", "architecture", "round"], as_index=False)
        .agg(
            group_fragmentation_sd=(
                "mean_contribution_rate",
                lambda x: float(x.std(ddof=1)) if len(x) > 1 else 0.0,
            ),
            group_mean_contribution_rate=("mean_contribution_rate", "mean"),
        )
        .sort_values(["structure", "run_index", "round"])
    )


def summarize_run(agent_df: pd.DataFrame, group_df: pd.DataFrame | None, cfg: Config) -> dict:
    if agent_df.empty:
        raise ValueError("Cannot summarize empty agent log.")

    round_df = compute_round_metrics(agent_df, cfg)
    final_start = max(1, cfg.rounds - cfg.final_window + 1)
    final_rounds = round_df[round_df["round"] >= final_start]

    cr_series = round_df.sort_values("round")["cooperation_rate"].to_numpy()
    final_cr = float(final_rounds["cooperation_rate"].mean())
    stability = float(final_rounds["cooperation_rate"].std(ddof=1)) if len(final_rounds) > 1 else 0.0
    convergence_time = compute_convergence_time(cr_series, final_cr, cfg.convergence_epsilon)

    final_group_fragmentation = None
    if group_df is not None and not group_df.empty:
        frag_df = compute_group_fragmentation(group_df, cfg)
        final_frag = frag_df[frag_df["round"] >= final_start]
        final_group_fragmentation = float(final_frag["group_fragmentation_sd"].mean())

    return {
        "final_window_cooperation_rate": final_cr,
        "final_window_mean_payoff": float(final_rounds["mean_payoff"].mean()),
        "late_stability_sd": stability,
        "final_window_contribution_sd": float(final_rounds["sd_contribution"].mean()),
        "final_window_contribution_rate_sd": float(final_rounds["sd_contribution_rate"].mean()),
        "final_window_contribution_variance": float(final_rounds["var_contribution"].mean()),
        "final_window_contribution_rate_variance": float(final_rounds["var_contribution_rate"].mean()),
        "final_window_group_fragmentation": final_group_fragmentation,
        "overall_mean_cooperation_rate": float(round_df["cooperation_rate"].mean()),
        "overall_mean_payoff": float(round_df["mean_payoff"].mean()),
        "first_round_cooperation_rate": float(cr_series[0]),
        "last_round_cooperation_rate": float(cr_series[-1]),
        "convergence_time_epsilon": convergence_time,
        "epsilon": cfg.convergence_epsilon,
        "final_window": cfg.final_window,
    }


def compute_convergence_time(
    cooperation_rates: np.ndarray,
    final_value: float,
    epsilon: float,
) -> int | None:
    """Earliest 1-indexed round after which CR stays within epsilon of final value."""
    for idx in range(len(cooperation_rates)):
        tail = cooperation_rates[idx:]
        if np.all(np.abs(tail - final_value) <= epsilon):
            return int(idx + 1)
    return None


def bootstrap_ci(values: np.ndarray, n_boot: int = 5000, seed: int = 42, alpha: float = 0.05) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    vals = np.asarray(values, dtype=float)
    if len(vals) == 0:
        raise ValueError("Cannot bootstrap empty array.")
    boots = [rng.choice(vals, size=len(vals), replace=True).mean() for _ in range(n_boot)]
    lo = float(np.quantile(boots, alpha / 2))
    hi = float(np.quantile(boots, 1 - alpha / 2))
    return lo, hi
