from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def _se(x: pd.Series) -> float:
    return x.std(ddof=1) / (len(x) ** 0.5) if len(x) > 1 else 0.0


def plot_trajectories(round_df: pd.DataFrame, outpath: Path) -> None:
    plt.figure(figsize=(8, 5))
    for structure, sub in round_df.groupby("structure"):
        summary = sub.groupby("round", as_index=False).agg(
            mean_cr=("cooperation_rate", "mean"),
            se_cr=("cooperation_rate", _se),
        )
        x = summary["round"]
        y = summary["mean_cr"]
        se = summary["se_cr"]
        plt.plot(x, y, label=structure)
        plt.fill_between(x, y - 1.96 * se, y + 1.96 * se, alpha=0.2)
    plt.xlabel("Round")
    plt.ylabel("Mean cooperation rate")
    plt.ylim(0, 1)
    plt.title("ABM cooperation trajectories")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()


def plot_individual_runs_by_structure(round_df: pd.DataFrame, outdir: Path) -> None:
    """Plot individual run trajectories separately for graph and hypergraph.

    Thin lines = individual simulation runs.
    Thick line = mean trajectory across runs.
    """
    for structure, sub in round_df.groupby("structure"):
        plt.figure(figsize=(8, 5))
        for _, run_sub in sub.groupby("run_id"):
            run_sub = run_sub.sort_values("round")
            plt.plot(run_sub["round"], run_sub["cooperation_rate"], alpha=0.18, linewidth=0.8)

        mean_line = sub.groupby("round", as_index=False).agg(
            mean_cr=("cooperation_rate", "mean"),
        )
        plt.plot(mean_line["round"], mean_line["mean_cr"], linewidth=2.8, label="mean")
        plt.xlabel("Round")
        plt.ylabel("Cooperation rate")
        plt.ylim(0, 1)
        plt.title(f"Individual ABM cooperation trajectories: {structure}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(outdir / f"individual_trajectories_{structure}.png", dpi=200)
        plt.close()


def plot_welfare_trajectories(round_df: pd.DataFrame, outpath: Path) -> None:
    plt.figure(figsize=(8, 5))
    for structure, sub in round_df.groupby("structure"):
        summary = sub.groupby("round", as_index=False).agg(
            mean_welfare=("mean_payoff", "mean"),
            se_welfare=("mean_payoff", _se),
        )
        x = summary["round"]
        y = summary["mean_welfare"]
        se = summary["se_welfare"]
        plt.plot(x, y, label=structure)
        plt.fill_between(x, y - 1.96 * se, y + 1.96 * se, alpha=0.2)
    plt.xlabel("Round")
    plt.ylabel("Mean payoff / welfare")
    plt.title("ABM welfare trajectories")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()


def plot_final_window(summary_df: pd.DataFrame, outpath: Path) -> None:
    structures = list(summary_df["structure"].drop_duplicates())
    data = [
        summary_df.loc[summary_df["structure"] == s, "final_window_cooperation_rate"]
        for s in structures
    ]
    plt.figure(figsize=(7, 5))
    plt.boxplot(data, tick_labels=structures)
    plt.ylabel("Final-window cooperation rate")
    plt.ylim(0, 1)
    plt.title("Final-window cooperation by structure")
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()


def plot_metric_boxplot(summary_df: pd.DataFrame, metric: str, ylabel: str, outpath: Path) -> None:
    structures = list(summary_df["structure"].drop_duplicates())
    data = [summary_df.loc[summary_df["structure"] == s, metric].dropna() for s in structures]
    plt.figure(figsize=(7, 5))
    plt.boxplot(data, tick_labels=structures)
    plt.ylabel(ylabel)
    plt.title(f"{ylabel} by structure")
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot ABM public-goods outputs.")
    parser.add_argument("--indir", type=str, default="outputs/abm_pilot")
    args = parser.parse_args()
    indir = Path(args.indir)
    round_df = pd.read_csv(indir / "round_metrics.csv")
    summary_df = pd.read_csv(indir / "run_summary.csv")

    plot_trajectories(round_df, indir / "cooperation_trajectories.png")
    plot_individual_runs_by_structure(round_df, indir)
    plot_welfare_trajectories(round_df, indir / "welfare_trajectories.png")
    plot_final_window(summary_df, indir / "final_window_boxplot.png")

    if "final_window_mean_payoff" in summary_df.columns:
        plot_metric_boxplot(
            summary_df,
            metric="final_window_mean_payoff",
            ylabel="Final-window mean payoff",
            outpath=indir / "final_window_payoff_boxplot.png",
        )
    if "final_window_group_fragmentation" in summary_df.columns:
        plot_metric_boxplot(
            summary_df,
            metric="final_window_group_fragmentation",
            ylabel="Final-window group fragmentation",
            outpath=indir / "group_fragmentation_boxplot.png",
        )

    print(f"Wrote plots to {indir}")


if __name__ == "__main__":
    main()
