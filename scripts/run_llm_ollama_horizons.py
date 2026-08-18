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
from cooppgg.simulate_llm import run_llm_ollama_batch


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Ollama LLM simulations across multiple horizons.")
    parser.add_argument("--models", nargs="+", default=["llama3.1:8b"])
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--horizons", type=int, nargs="+", default=[10])
    parser.add_argument("--N", type=int, default=24)
    parser.add_argument("--d", type=int, default=3)
    parser.add_argument("--hyperedge-size", type=int, default=4)
    parser.add_argument("--endowment", type=int, default=20)
    parser.add_argument("--alpha", type=float, default=0.60)
    parser.add_argument("--final-window", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--num-predict", type=int, default=256)
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--sleep-s", type=float, default=0.0)
    parser.add_argument("--base-seed", type=int, default=12345)
    parser.add_argument("--outdir", type=str, default="outputs/llm_ollama_horizons")
    args = parser.parse_args()

    base_out = Path(args.outdir)
    base_out.mkdir(parents=True, exist_ok=True)
    combined_summaries = []
    combined_rounds = []

    for horizon in args.horizons:
        final_window = args.final_window if args.final_window is not None else min(10, horizon)
        cfg = Config(
            N=args.N,
            d=args.d,
            hyperedge_size=args.hyperedge_size,
            rounds=horizon,
            endowment=args.endowment,
            alpha=args.alpha,
            final_window=final_window,
        )
        cfg.validate()
        outdir = base_out / f"T{horizon}"
        run_llm_ollama_batch(
            cfg=cfg,
            models=args.models,
            runs=args.runs,
            base_seed=args.base_seed,
            outdir=outdir,
            temperature=args.temperature,
            top_p=args.top_p,
            num_predict=args.num_predict,
            max_retries=args.max_retries,
            sleep_s=args.sleep_s,
        )
        summary = pd.read_csv(outdir / "run_summary.csv")
        summary.insert(0, "horizon", horizon)
        combined_summaries.append(summary)
        rounds = pd.read_csv(outdir / "round_metrics.csv")
        rounds.insert(0, "horizon", horizon)
        combined_rounds.append(rounds)

    pd.concat(combined_summaries, ignore_index=True).to_csv(base_out / "combined_run_summary.csv", index=False)
    pd.concat(combined_rounds, ignore_index=True).to_csv(base_out / "combined_round_metrics.csv", index=False)
    print("Wrote combined outputs:")
    print(base_out / "combined_run_summary.csv")
    print(base_out / "combined_round_metrics.csv")


if __name__ == "__main__":
    main()
