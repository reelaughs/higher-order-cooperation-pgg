from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cooppgg.llm_ollama import OllamaAgentConfig, ollama_decide


def main() -> None:
    parser = argparse.ArgumentParser(description="Test Ollama structured-output decision call.")
    parser.add_argument("--model", type=str, default="llama3.1:8b")
    args = parser.parse_args()

    prompt = """
You are agent 0 in round 1 of 10. Endowment is 20. Choose one contribution.
Return only JSON: {"contribution": <integer 0-20>, "reason": "<brief reason>"}
""".strip()
    contribution, reason, fallback_used, raw, latency = ollama_decide(
        cfg=OllamaAgentConfig(model=args.model, temperature=0.2, top_p=1.0, max_retries=1),
        prompt=prompt,
        endowment=20,
        prev_local_mean=None,
    )
    print("contribution:", contribution)
    print("reason:", reason)
    print("fallback_used:", fallback_used)
    print("latency_s:", round(latency, 3))
    print("raw_response:", raw[:500])


if __name__ == "__main__":
    main()
