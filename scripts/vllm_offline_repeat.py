"""Offline batch repeatability: all 48 chats handed to vLLM in one call, so they join the batch together.

Run inside WSL with the vLLM venv, from the repo folder:
    ~/vllm-lab/.venv/bin/python scripts/vllm_offline_repeat.py [--invariant]
Writes kv-cache/results/raw/10_offline_batch[_invariant].csv. Same engine settings as vllm_serve_qwen3.sh.
"""
import csv, os, random, sys, time
from pathlib import Path

INVARIANT = "--invariant" in sys.argv
if INVARIANT:
    os.environ["VLLM_BATCH_INVARIANT"] = "1"   # must be set before vLLM is imported

from vllm import LLM, SamplingParams

N_CHATS, SEED = 48, 0   # same workload as notebooks 08 to 10
rng = random.Random(SEED)
LENGTHS = [rng.randint(100, 1100) for _ in range(N_CHATS)]
PROMPTS = [f"Note {i}: write a long, detailed story about a lighthouse keeper and the sea." for i in range(N_CHATS)]

def main():
    llm = LLM(model="Qwen/Qwen3-0.6B", gpu_memory_utilization=0.77, kv_cache_memory_bytes=1797373830,
              max_num_seqs=64, max_num_batched_tokens=2048, enforce_eager=True, max_model_len=4096)

    def run(order):
        params = [SamplingParams(temperature=0, max_tokens=LENGTHS[i], ignore_eos=True) for i in order]
        t0 = time.perf_counter()
        outs = llm.generate([PROMPTS[i] for i in order], params, use_tqdm=False)
        dt = time.perf_counter() - t0
        return {i: list(o.outputs[0].token_ids) for i, o in zip(order, outs)}, sum(LENGTHS) / dt

    def first_diff(a, b):
        return next((k for k, (x, y) in enumerate(zip(a, b)) if x != y), None if len(a) == len(b) else min(len(a), len(b)))

    shuffled = list(range(N_CHATS)); random.Random(1).shuffle(shuffled)
    (a, sa), (b, sb), (c, sc) = run(range(N_CHATS)), run(range(N_CHATS)), run(shuffled)

    mode = "batch-invariant" if INVARIANT else "default"
    rows = []
    for name, x, y in [("offline batch vs same batch", a, b), ("offline batch vs shuffled batch", a, c)]:
        for i in range(N_CHATS):
            d = first_diff(x[i], y[i])
            rows.append({"mode": mode, "comparison": name, "chat": i, "identical": d is None, "first_different_token": d})
    out = Path(__file__).resolve().parent.parent / "kv-cache" / "results" / "raw" / f"10_offline_batch{'_invariant' if INVARIANT else ''}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

    for name in ["offline batch vs same batch", "offline batch vs shuffled batch"]:
        r = [x for x in rows if x["comparison"] == name]
        print(f"{mode} | {name}: {sum(x['identical'] for x in r)} of {len(r)} identical")
    print(f"{mode} | tokens/s: run1 {sa:.0f}, run2 {sb:.0f}, shuffled {sc:.0f}")


if __name__ == "__main__":   # vLLM starts a worker process, which re-imports this file
    main()
