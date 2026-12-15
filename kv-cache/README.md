# KV Cache, Measured

Code behind the KV cache article. Every number is either calculated from a model's config or measured on the laptop below.

## Notebooks

| # | Notebook | What it measures |
|---|----------|------------------|
| 00 | `00_generation_loop.ipynb` | The generation loop without a cache |
| 01 | `01_with_vs_without_cache.ipynb` | Speed with and without the cache |
| 02 | `02_prefill_vs_decode.ipynb` | Prefill vs decode speed |
| 03 | `03_memory_vs_context.ipynb` | Cache memory vs context length and cache type |
| 04 | `04_what_you_can_change.ipynb` | Quantized cache, and reusing the cache between chat turns |
| 05 | `05_architecture_comparison.ipynb` | Cache size across attention designs (calculated) |
| 06 | `06_past_the_trained_window.ipynb` | Setting the context above the trained window |

00 and 01 need a running `llama-server` (command at the top of 00). The others start their own tools, so stop the server first.

`kvcalc.py` has the cache size formula and model configs. `attention_by_hand.py` works through attention for one short sentence in NumPy.

## Test machine

- Intel Core i7-12650H, 16 GB RAM
- NVIDIA RTX 3050 Laptop GPU, 4 GB
- Windows 11, llama.cpp `b13101`
- OLMoE-1B-7B-0125-Instruct, Q4_K_M

Your numbers will differ; the comparisons should hold.

## Run

```powershell
# from the repo root
.\scripts\setup.ps1
python -m venv .venv; .\.venv\Scripts\pip install -r requirements.txt
.\.venv\Scripts\jupyter lab kv-cache\notebooks
```

`results/raw/` has the CSVs from my runs.
