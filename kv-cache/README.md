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
| 07 | `07_continuous_batching.ipynb` | Total and per-chat speed, 1 to 64 chats at once |
| 08 | `08_paging_vs_reserving.ipynb` | Reserved slots vs one shared pool vs paged blocks |
| 09 | `09_preemption_cost.ipynb` | Which chats get preempted, and what it costs them |
| 10 | `10_batch_repeatability.ipynb` | Whether batched output repeats, default vs batch-invariant |
| 11 | `11_kv_offload.ipynb` | Keeping the cache in system RAM |
| 12 | `12_context_shift.ipynb` | What context shift forgets when the window fills |
| 13 | `13_host_cache.ipynb` | Parking a user's cache in system RAM between turns |
| 14 | `14_prefix_caching.ipynb` | Many users sharing one system prompt |
| 15 | `15_prefix_timestamp.ipynb` | Where a changing line sits in the prompt |
| 16 | `16_users_that_fit.ipynb` | How many users fit, from the formula and measured |
| 17 | `17_ollama_parallel.ipynb` | What `OLLAMA_NUM_PARALLEL` reserves |
| 18 | `18_fixed_vs_continuous.ipynb` | Fixed vs continuous batching, all chats at once |
| 19 | `19_batching_with_arrivals.ipynb` | The same, with users arriving over time |

00 and 01 need a running `llama-server` (command at the top of 00), and 07 a running vLLM server (`bash scripts/vllm_serve_qwen3.sh` inside WSL). The others start their own tools, so stop any server first.

07 to 19 use Qwen3-0.6B: 8-bit GGUF in llama.cpp and Ollama, 16-bit in vLLM. vLLM runs inside WSL2 from `~/vllm-lab/.venv` (`python -m venv .venv && pip install vllm`).

`kvcalc.py` has the cache size formula and model configs. `attention_by_hand.py` works through attention for one short sentence in NumPy.

## Test machine

- Intel Core i7-12650H, 16 GB RAM
- NVIDIA RTX 3050 Laptop GPU, 4 GB
- Windows 11, llama.cpp `b13101`, Ollama 0.40.25, vLLM 0.35.0 in WSL2
- OLMoE-1B-7B-0125-Instruct Q4_K_M (00 to 06), Qwen3-0.6B (07 to 19)

Your numbers will differ; the comparisons should hold.

## Run

```powershell
# from the repo root
.\scripts\setup.ps1
python -m venv .venv; .\.venv\Scripts\pip install -r requirements.txt
.\.venv\Scripts\jupyter lab kv-cache\notebooks
```

`results/raw/` has the CSVs from my runs.
