from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def _shorten_scenario(name: str) -> str:
    return (
        name.replace("baseline_", "")
        .replace("scale_", "")
        .replace("large_group_", "")
        .replace("prof_", "")
        .replace("_", "\n")
    )


def bar_for_horizon(df: pd.DataFrame, metric_col: str, horizon: int, title: str, ylabel: str, outpath: Path) -> None:
    sub = df[df["horizon"] == horizon].copy()
    if sub.empty:
        print(f"Skipping {outpath.name}: no rows for horizon {horizon}.")
        return
    if metric_col not in sub.columns:
        print(f"Skipping {outpath.name}: missing column {metric_col}.")
        return
    sub = sub.sort_values("scenario")
    labels = [_shorten_scenario(x) for x in sub["scenario"].astype(str)]
    values = sub[metric_col].astype(float)

    fig_width = max(8, len(labels) * 1.5)
    fig, ax = plt.subplots(figsize=(fig_width, 5))
    ax.bar(labels, values)
    ax.axhline(0, linewidth=1)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Scenario")
    ax.tick_params(axis="x", labelrotation=0)
    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)
    print(f"Wrote {outpath}")


def line_across_horizons(df: pd.DataFrame, metric_col: str, title: str, ylabel: str, outpath: Path) -> None:
    if metric_col not in df.columns:
        print(f"Skipping {outpath.name}: missing column {metric_col}.")
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    for scenario, sub in df.groupby("scenario"):
        sub = sub.sort_values("horizon")
        ax.plot(sub["horizon"], sub[metric_col], marker="o", label=str(scenario))
    ax.axhline(0, linewidth=1)
    ax.set_title(title)
    ax.set_xlabel("Horizon")
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)
    print(f"Wrote {outpath}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot parameter-sweep summary figures from sweep_hypergraph_minus_graph.csv.")
    parser.add_argument("--indir", type=str, default="outputs/parameter_sweep_pilot")
    parser.add_argument("--horizon", type=int, default=30, help="Horizon for bar-chart summaries, usually 30.")
    args = parser.parse_args()

    indir = Path(args.indir)
    delta_path = indir / "sweep_hypergraph_minus_graph.csv"
    if not delta_path.exists():
        raise FileNotFoundError(
            f"Missing {delta_path}. Run `python scripts/summarize_sweep.py --indir {indir}` first."
        )

    df = pd.read_csv(delta_path)

    coop_col = "delta_hypergraph_minus_graph_final_window_cooperation_rate"
    frag_col = "delta_hypergraph_minus_graph_final_window_group_fragmentation"
    hetero_col = "delta_hypergraph_minus_graph_final_window_contribution_rate_sd"
    payoff_col = "delta_hypergraph_minus_graph_final_window_mean_payoff"

    bar_for_horizon(
        df,
        coop_col,
        args.horizon,
        f"Hypergraph minus graph cooperation difference, T={args.horizon}",
        "Delta final-window cooperation rate",
        indir / f"sweep_delta_cooperation_T{args.horizon}.png",
    )
    bar_for_horizon(
        df,
        frag_col,
        args.horizon,
        f"Hypergraph minus graph fragmentation difference, T={args.horizon}",
        "Delta group fragmentation",
        indir / f"sweep_delta_fragmentation_T{args.horizon}.png",
    )
    bar_for_horizon(
        df,
        hetero_col,
        args.horizon,
        f"Hypergraph minus graph contribution heterogeneity difference, T={args.horizon}",
        "Delta contribution-rate SD",
        indir / f"sweep_delta_contribution_heterogeneity_T{args.horizon}.png",
    )
    bar_for_horizon(
        df,
        payoff_col,
        args.horizon,
        f"Hypergraph minus graph payoff difference, T={args.horizon}",
        "Delta mean payoff",
        indir / f"sweep_delta_payoff_T{args.horizon}.png",
    )

    line_across_horizons(
        df,
        coop_col,
        "Cooperation difference across horizons",
        "Delta final-window cooperation rate",
        indir / "sweep_delta_cooperation_by_horizon.png",
    )
    line_across_horizons(
        df,
        frag_col,
        "Fragmentation difference across horizons",
        "Delta group fragmentation",
        indir / "sweep_delta_fragmentation_by_horizon.png",
    )


if __name__ == "__main__":
    main()
