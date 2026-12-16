"""bytes = 2 (K and V) x layers x kv_heads x head_dim x tokens x bytes_per_element"""
from dataclasses import dataclass

KiB = 1024
GiB = 1024 ** 3


@dataclass(frozen=True)
class Arch:
    name: str
    layers: int
    q_heads: int
    kv_heads: int
    head_dim: int
    swa_layers: int = 0          # layers that use a sliding window
    window: int | None = None    # sliding-window size in tokens
    mla_latent_dim: int | None = None  # MLA: compressed KV dim + decoupled RoPE dim
    source: str = ""

    @property
    def attention(self) -> str:
        if self.mla_latent_dim:
            return "MLA"
        if self.kv_heads == self.q_heads:
            return "MHA"
        if self.kv_heads == 1:
            return "MQA"
        return "GQA"


def kv_bytes(a: Arch, tokens: int, bytes_per_el: float = 2.0) -> float:
    """Total KV cache bytes for one sequence of `tokens` tokens."""
    if a.mla_latent_dim:
        # one latent vector per token per layer (not split into K and V)
        return a.layers * a.mla_latent_dim * tokens * bytes_per_el
    per_layer_token = 2 * a.kv_heads * a.head_dim * bytes_per_el
    full_layers = a.layers - a.swa_layers
    swa_tokens = min(tokens, a.window) if a.window else tokens
    return per_layer_token * (full_layers * tokens + a.swa_layers * swa_tokens)


def kv_bytes_per_token(a: Arch, tokens: int = 1, bytes_per_el: float = 2.0) -> float:
    """Average bytes per token at a given context length."""
    return kv_bytes(a, tokens, bytes_per_el) / tokens


MODELS = {
    "OLMoE-1B-7B": Arch(
        "OLMoE-1B-7B", layers=16, q_heads=16, kv_heads=16, head_dim=128,
        source="https://huggingface.co/allenai/OLMoE-1B-7B-0125 (config.json; head_dim = 2048/16)",
    ),
    "gpt-oss-20b": Arch(
        "gpt-oss-20b", layers=24, q_heads=64, kv_heads=8, head_dim=64,
        swa_layers=12, window=128,
        source="https://arxiv.org/abs/2508.10925 (alternating dense / 128-token banded layers)",
    ),
    "Llama-3.2-3B": Arch(
        "Llama-3.2-3B", layers=28, q_heads=24, kv_heads=8, head_dim=128,
        source="Llama-3.2-3B config.json",
    ),
    "Llama-3.1-8B": Arch(
        "Llama-3.1-8B", layers=32, q_heads=32, kv_heads=8, head_dim=128,
        source="meta-llama/Llama-3.1-8B config.json (hidden 4096 / 32 heads = 128)",
    ),
    "Phi-3.5-mini": Arch(
        "Phi-3.5-mini", layers=32, q_heads=32, kv_heads=32, head_dim=96,
        source="microsoft/Phi-3.5-mini-instruct config.json (hidden 3072 / 32 heads = 96, window 131072)",
    ),
    "DeepSeek-V2-Lite": Arch(
        "DeepSeek-V2-Lite", layers=27, q_heads=16, kv_heads=16, head_dim=128,
        mla_latent_dim=512 + 64,
        source="https://arxiv.org/abs/2405.04434 appendix B (kv_lora_rank 512, rope dim 64)",
    ),
}


if __name__ == "__main__":
    for ctx in (4096, 32768):
        print(f"\ncontext = {ctx} tokens, 16-bit")
        for m in MODELS.values():
            print(f"  {m.name:18s} {m.attention:4s} "
                  f"{kv_bytes_per_token(m, ctx)/KiB:7.1f} KiB/token  "
                  f"{kv_bytes(m, ctx)/GiB:6.3f} GiB")
