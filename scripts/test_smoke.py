from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cooppgg.config import Config
from cooppgg.simulate import run_abm_once
from cooppgg.structures import degree_by_agent, generate_pairwise_graph_groups, generate_regular_uniform_hypergraph_groups


def main() -> None:
    cfg = Config(rounds=3, endowment=20, final_window=3)

    graph_groups = generate_pairwise_graph_groups(cfg, seed=1)
    graph_deg = degree_by_agent(graph_groups, cfg.N)
    assert all(v == cfg.d for v in graph_deg.values())
    assert all(len(g) == 2 for g in graph_groups)

    hyper_groups, attempts = generate_regular_uniform_hypergraph_groups(cfg, seed=2)
    hyper_deg = degree_by_agent(hyper_groups, cfg.N)
    assert attempts >= 1
    assert all(v == cfg.d for v in hyper_deg.values())
    assert all(len(g) == cfg.hyperedge_size for g in hyper_groups)

    for structure in ["graph", "hypergraph"]:
        agent_log, group_log, structure_log, run_summary = run_abm_once(
            cfg=cfg,
            structure=structure,  # type: ignore[arg-type]
            run_index=0,
        )
        assert len(agent_log) == cfg.N * cfg.rounds
        assert len(group_log) > 0
        assert len(structure_log) > 0
        assert 0 <= run_summary["final_window_cooperation_rate"] <= 1

    print("Smoke test passed.")


if __name__ == "__main__":
    main()
