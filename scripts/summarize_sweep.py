from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

METRICS = [
    "final_window_cooperation_rate",
    "final_window_mean_payoff",
    "late_stability_sd",
    "final_window_contribution_rate_sd",
    "final_window_contribution_rate_variance",
    "final_window_group_fragmentation",
    "convergence_time_epsilon",
]


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    group_cols = [
        col
        for col in [
            "scenario",
            "horizon",
            "architecture",
            "N",
            "d",
            "hyperedge_size",
            "structure",
        ]
        if col in df.columns
    ]
    available_metrics = [m for m in METRICS if m in df.columns]
    out = df.groupby(group_cols, as_index=False)[available_metrics].agg(["mean", "std", "count"])
    out.columns = [
        "_".join([str(x) for x in col if str(x) != ""]).strip("_")
        for col in out.columns.to_flat_index()
    ]
    return out


def deltas(df: pd.DataFrame) -> pd.DataFrame:
    group_cols = [
        col
        for col in ["scenario", "horizon", "architecture", "N", "d", "hyperedge_size"]
        if col in df.columns
    ]
    available_metrics = [m for m in METRICS if m in df.columns]
    means = df.groupby(group_cols + ["structure"], as_index=False)[available_metrics].mean()
    rows = []
    for keys, sub in means.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        graph = sub[sub["structure"] == "graph"]
        hyper = sub[sub["structure"] == "hypergraph"]
        if graph.empty or hyper.empty:
            continue
        row = {col: val for col, val in zip(group_cols, keys)}
        for metric in available_metrics:
            row[f"delta_hypergraph_minus_graph_{metric}"] = float(hyper[metric].iloc[0]) - float(graph[metric].iloc[0])
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize parameter-sweep outputs.")
    parser.add_argument("--indir", type=str, default="outputs/parameter_sweep")
    args = parser.parse_args()

    indir = Path(args.indir)
    df = pd.read_csv(indir / "all_run_summary.csv")

    summary = summarize(df)
    comparison = deltas(df)

    summary_path = indir / "sweep_summary_by_structure.csv"
    delta_path = indir / "sweep_hypergraph_minus_graph.csv"
    summary.to_csv(summary_path, index=False)
    comparison.to_csv(delta_path, index=False)

    print("\nSweep hypergraph-minus-graph deltas:")
    display_cols = [
        c
        for c in [
            "scenario",
            "horizon",
            "N",
            "d",
            "hyperedge_size",
            "delta_hypergraph_minus_graph_final_window_cooperation_rate",
            "delta_hypergraph_minus_graph_final_window_group_fragmentation",
            "delta_hypergraph_minus_graph_final_window_contribution_rate_sd",
            "delta_hypergraph_minus_graph_final_window_mean_payoff",
        ]
        if c in comparison.columns
    ]
    print(comparison[display_cols].to_string(index=False))
    print(f"\nWrote: {summary_path}")
    print(f"Wrote: {delta_path}")


if __name__ == "__main__":
    main()
