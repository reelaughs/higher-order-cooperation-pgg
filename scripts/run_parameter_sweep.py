from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cooppgg.config import Config
from cooppgg.simulate import run_abm_batch


# Recommended exploratory scenarios.
# Notes:
# - With d=3 and k=4, N*d must be divisible by 4. N=48/96 are clean scale-ups.
# - With d=3 and k=8, N must be divisible by 8. N=96 is the clean scale-up.
# - If the supervisor specifically wants N=50 or N=100 with k=8, use d=4; otherwise the
#   regular hypergraph is not mathematically feasible.
SCENARIOS: dict[str, dict[str, int]] = {
    "baseline_N24_d3_k4": {"N": 24, "d": 3, "hyperedge_size": 4},
    "scale_N48_d3_k4": {"N": 48, "d": 3, "hyperedge_size": 4},
    "scale_N96_d3_k4": {"N": 96, "d": 3, "hyperedge_size": 4},
    "large_group_N96_d3_k8": {"N": 96, "d": 3, "hyperedge_size": 8},
    "prof_N50_d4_k4": {"N": 50, "d": 4, "hyperedge_size": 4},
    "prof_N50_d4_k8": {"N": 50, "d": 4, "hyperedge_size": 8},
    "prof_N100_d4_k4": {"N": 100, "d": 4, "hyperedge_size": 4},
    "prof_N100_d4_k8": {"N": 100, "d": 4, "hyperedge_size": 8},
}

DEFAULT_SCENARIOS = [
    "baseline_N24_d3_k4",
    "scale_N48_d3_k4",
    "scale_N96_d3_k4",
    "large_group_N96_d3_k8",
]


def safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a controlled ABM parameter sweep.")
    parser.add_argument("--runs", type=int, default=20, help="Use 10-20 for exploration, then 100 for selected final checks.")
    parser.add_argument("--horizons", type=int, nargs="+", default=[30, 15, 10])
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=DEFAULT_SCENARIOS,
        choices=sorted(SCENARIOS.keys()),
        help="Named parameter scenarios to run.",
    )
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
        default="heterogeneous_behavioral",
        choices=["homogeneous_conditional", "heterogeneous_behavioral", "payoff_sensitive_heterogeneous"],
    )
    parser.add_argument("--outdir", type=str, default="outputs/parameter_sweep")
    args = parser.parse_args()

    base_out = Path(args.outdir)
    base_out.mkdir(parents=True, exist_ok=True)

    all_summaries: list[pd.DataFrame] = []
    manifest: list[dict] = []

    for scenario_name in args.scenarios:
        params = SCENARIOS[scenario_name]
        scenario_out = base_out / safe_name(scenario_name)
        scenario_out.mkdir(parents=True, exist_ok=True)
        print(f"\n######## Scenario: {scenario_name} {params} ########")

        scenario_summaries: list[pd.DataFrame] = []
        scenario_rounds: list[pd.DataFrame] = []

        for horizon in args.horizons:
            final_window = args.final_window if args.final_window is not None else min(10, horizon)
            cfg = Config(
                N=params["N"],
                d=params["d"],
                hyperedge_size=params["hyperedge_size"],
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

            outdir = scenario_out / f"T{horizon}"
            print(
                f"\n=== Running {scenario_name}: N={cfg.N}, d={cfg.d}, k={cfg.hyperedge_size}, "
                f"T={horizon}, runs={args.runs}, final_window={final_window}, "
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
            summary.insert(0, "scenario", scenario_name)
            summary.insert(1, "horizon", horizon)
            scenario_summaries.append(summary)

            round_metrics = pd.read_csv(outdir / "round_metrics.csv")
            round_metrics.insert(0, "scenario", scenario_name)
            round_metrics.insert(1, "horizon", horizon)
            scenario_rounds.append(round_metrics)

        scenario_summary_df = pd.concat(scenario_summaries, ignore_index=True)
        scenario_round_df = pd.concat(scenario_rounds, ignore_index=True)
        scenario_summary_df.to_csv(scenario_out / "combined_run_summary.csv", index=False)
        scenario_round_df.to_csv(scenario_out / "combined_round_metrics.csv", index=False)

        scenario_meta = {
            "scenario": scenario_name,
            "runs": args.runs,
            "horizons": args.horizons,
            "architecture": args.architecture,
            "config_base": asdict(cfg),
            "description": params,
        }
        (scenario_out / "scenario_config.json").write_text(json.dumps(scenario_meta, indent=2), encoding="utf-8")
        manifest.append(scenario_meta)
        all_summaries.append(scenario_summary_df)

    all_summary_df = pd.concat(all_summaries, ignore_index=True)
    all_summary_df.to_csv(base_out / "all_run_summary.csv", index=False)
    (base_out / "sweep_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\nWrote parameter sweep outputs:")
    print(f"  {base_out / 'all_run_summary.csv'}")
    print(f"  {base_out / 'sweep_manifest.json'}")
    print("\nNext: python scripts/summarize_sweep.py --indir", base_out)


if __name__ == "__main__":
    main()
