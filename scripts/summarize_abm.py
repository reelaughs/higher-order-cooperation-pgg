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
    group_cols = []
    for col in ["horizon", "architecture", "structure"]:
        if col in df.columns:
            group_cols.append(col)

    available_metrics = [m for m in METRICS if m in df.columns]
    summary = (
        df.groupby(group_cols, as_index=False)[available_metrics]
        .agg(["mean", "std", "count"])
    )

    # Flatten multi-index columns.
    summary.columns = [
        "_".join([str(x) for x in col if str(x) != ""]).strip("_")
        for col in summary.columns.to_flat_index()
    ]
    return summary


def compare_hypergraph_minus_graph(df: pd.DataFrame) -> pd.DataFrame:
    group_cols = []
    for col in ["horizon", "architecture"]:
        if col in df.columns:
            group_cols.append(col)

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
            row[f"delta_hypergraph_minus_graph_{metric}"] = (
                float(hyper[metric].iloc[0]) - float(graph[metric].iloc[0])
            )
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize ABM run outputs by structure.")
    parser.add_argument("--indir", type=str, required=True)
    parser.add_argument("--combined", action="store_true", help="Use combined_run_summary.csv instead of run_summary.csv")
    args = parser.parse_args()

    indir = Path(args.indir)
    filename = "combined_run_summary.csv" if args.combined else "run_summary.csv"
    df = pd.read_csv(indir / filename)

    summary = summarize(df)
    comparison = compare_hypergraph_minus_graph(df)

    summary_path = indir / "summary_by_structure.csv"
    comparison_path = indir / "hypergraph_minus_graph_summary.csv"

    summary.to_csv(summary_path, index=False)
    comparison.to_csv(comparison_path, index=False)

    print("\nSummary by structure:")
    print(summary.to_string(index=False))
    print("\nHypergraph minus graph comparison:")
    print(comparison.to_string(index=False))
    print(f"\nWrote: {summary_path}")
    print(f"Wrote: {comparison_path}")


if __name__ == "__main__":
    main()
