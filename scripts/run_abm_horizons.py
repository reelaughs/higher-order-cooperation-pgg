from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cooppgg.config import Config
from cooppgg.simulate import run_abm_batch


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ABM simulations for multiple time horizons.")
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--horizons", type=int, nargs="+", default=[30, 15, 10])
    parser.add_argument("--N", type=int, default=24)
    parser.add_argument("--d", type=int, default=3)
    parser.add_argument("--hyperedge-size", type=int, default=4)
    parser.add_argument("--endowment", type=int, default=20)
    parser.add_argument("--alpha", type=float, default=0.60)
    parser.add_argument("--beta", type=float, default=0.70)
    parser.add_argument("--payoff-step", type=int, default=2)
    parser.add_argument("--win-stay-weight", type=float, default=0.25)
    parser.add_argument("--lose-shift-weight", type=float, default=0.85)
    parser.add_argument("--conditional-share", type=float, default=0.50)
    parser.add_argument("--free-rider-share", type=float, default=0.30)
    parser.add_argument("--random-share", type=float, default=0.20)
    parser.add_argument("--final-window", type=int, default=None)
    parser.add_argument("--base-seed", type=int, default=12345)
    parser.add_argument(
        "--architecture",
        type=str,
        default="homogeneous_conditional",
        choices=["homogeneous_conditional", "heterogeneous_behavioral", "payoff_sensitive_heterogeneous"],
    )
    parser.add_argument("--outdir", type=str, default="outputs/abm_horizons")
    args = parser.parse_args()

    base_out = Path(args.outdir)
    base_out.mkdir(parents=True, exist_ok=True)

    combined_summaries = []
    combined_round_metrics = []

    for horizon in args.horizons:
        final_window = args.final_window if args.final_window is not None else min(10, horizon)
        cfg = Config(
            N=args.N,
            d=args.d,
            hyperedge_size=args.hyperedge_size,
            rounds=horizon,
            endowment=args.endowment,
            alpha=args.alpha,
            beta=args.beta,
            conditional_share=args.conditional_share,
            free_rider_share=args.free_rider_share,
            random_share=args.random_share,
            payoff_step=args.payoff_step,
            win_stay_weight=args.win_stay_weight,
            lose_shift_weight=args.lose_shift_weight,
            final_window=final_window,
        )
        cfg.validate()
        outdir = base_out / f"T{horizon}"
        print(
            f"\n=== Running N={args.N}, d={args.d}, k={args.hyperedge_size}, "
            f"T={horizon}, final_window={final_window}, architecture={args.architecture}, "
            f"payoff_step={args.payoff_step}, win_stay_weight={args.win_stay_weight}, "
            f"lose_shift_weight={args.lose_shift_weight} ==="
        )
        run_abm_batch(
            cfg=cfg,
            runs=args.runs,
            base_seed=args.base_seed,
            outdir=outdir,
            architecture=args.architecture,
        )

        summary = pd.read_csv(outdir / "run_summary.csv")
        summary.insert(0, "horizon", horizon)
        combined_summaries.append(summary)

        round_metrics = pd.read_csv(outdir / "round_metrics.csv")
        round_metrics.insert(0, "horizon", horizon)
        combined_round_metrics.append(round_metrics)

    combined_summary_df = pd.concat(combined_summaries, ignore_index=True)
    combined_round_df = pd.concat(combined_round_metrics, ignore_index=True)

    combined_summary_df.to_csv(base_out / "combined_run_summary.csv", index=False)
    combined_round_df.to_csv(base_out / "combined_round_metrics.csv", index=False)

    print("\nWrote combined outputs:")
    print(f"  {base_out / 'combined_run_summary.csv'}")
    print(f"  {base_out / 'combined_round_metrics.csv'}")


if __name__ == "__main__":
    main()
