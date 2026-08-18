# Local Ollama LLM experiments

The Ollama integration is already included in this repository:

- `src/cooppgg/llm_ollama.py`
- `src/cooppgg/simulate_llm.py`
- `scripts/test_ollama.py`
- `scripts/run_llm_ollama.py`
- `scripts/run_llm_ollama_horizons.py`

Install the Python dependencies from `requirements.txt`. Install and run Ollama separately, then pull a model:

```bash
ollama pull llama3.1:8b
```

An optional second model is `qwen2.5:7b`.

Test one structured-output decision:

```bash
python scripts/test_ollama.py --model llama3.1:8b
```

Run a tiny LLM smoke simulation first:

```bash
python scripts/run_llm_ollama.py --models llama3.1:8b --runs 1 --rounds 3 --N 8 --d 2 --hyperedge-size 4 --outdir outputs/llm_smoke_N8_T3
python scripts/plot_abm.py --indir outputs/llm_smoke_N8_T3
```

Run a larger pilot only after the smoke run succeeds:

```bash
python scripts/run_llm_ollama.py --models llama3.1:8b --runs 1 --rounds 10 --N 24 --d 3 --hyperedge-size 4 --temperature 0.2 --top-p 1.0 --outdir outputs/llm_pilot_N24_T10
python scripts/plot_abm.py --indir outputs/llm_pilot_N24_T10
python scripts/summarize_abm.py --indir outputs/llm_pilot_N24_T10
```

Local LLM runs can be slow. Start with one model, a small population, and a short horizon before scaling the experiment.
