import argparse
import math
import time
import tracemalloc
import torch
import torch.nn.functional as F
from datasets import load_dataset

from model import load_gpt2, load_tinyllama, model_config, config_only
from kv_cache import KVCache, SlidingWindowCache, StreamingKVCache


def load_model(name, device):
    if name == "gpt2":
        return load_gpt2(device=device)
    if name == "tinyllama":
        return load_tinyllama(device=device)
    raise ValueError(f"unknown model: {name}")


def trim_window(past, W):
    return tuple((k[:, :, -W:, :], v[:, :, -W:, :]) for k, v in past)


def trim_streaming(past, W, num_sinks):
    recent_keep = W - num_sinks
    out = []
    for k, v in past:
        if k.shape[2] <= W:
            out.append((k, v))
            continue
        sink_k, sink_v = k[:, :, :num_sinks, :], v[:, :, :num_sinks, :]
        rec_k, rec_v  = k[:, :, -recent_keep:, :], v[:, :, -recent_keep:, :]
        out.append((torch.cat([sink_k, rec_k], dim=2),
                    torch.cat([sink_v, rec_v], dim=2)))
    return tuple(out)


@torch.no_grad()
def perplexity_with_cache(model, tokenizer, text, cache_type="full",
                          W=512, num_sinks=4, device="cuda", max_tokens=None):
    input_ids = tokenizer(text, return_tensors="pt").input_ids.to(device)
    if max_tokens is not None:
        input_ids = input_ids[:, :max_tokens]
    total = input_ids.size(1)

    past = None
    nlls = []

    for i in range(total - 1):
        tok = input_ids[:, i:i+1]
        tgt = input_ids[0, i+1]

        # for bounded caches, remap pos to current cache length to stay within learned embeddings
        if past is None or cache_type == "full":
            pos = torch.tensor([[i]], device=device)
        else:
            cur_len = past[0][0].shape[2]
            pos = torch.tensor([[cur_len]], device=device)

        out = model(tok, past_key_values=past, use_cache=True, position_ids=pos)
        past = out.past_key_values

        if cache_type == "window":
            past = trim_window(past, W)
        elif cache_type == "streaming":
            past = trim_streaming(past, W, num_sinks)

        logits = out.logits[0, -1, :]
        nll = F.cross_entropy(logits.unsqueeze(0), tgt.unsqueeze(0))
        nlls.append(nll.item())

    return math.exp(sum(nlls) / len(nlls))


def measure_memory(cache_factory, num_tokens=4096, num_layers=12,
                   num_heads=12, head_dim=64):
    tracemalloc.start()
    cache = cache_factory()
    for _ in range(num_tokens):
        dummy_k = torch.randn(1, num_heads, 1, head_dim)
        dummy_v = torch.randn_like(dummy_k)
        for layer in range(num_layers):
            cache.update(layer, dummy_k, dummy_v)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak / 1024 / 1024


def benchmark_throughput(generate_fn, model, prompt_ids, n_tokens=200, n_runs=3):
    times = []
    for _ in range(n_runs):
        start = time.perf_counter()
        generate_fn(model, prompt_ids, max_new_tokens=n_tokens)
        times.append(n_tokens / (time.perf_counter() - start))
    return sum(times) / len(times)


def run_memory_sweep(model_name="gpt2", num_tokens=4096):
    # TinyLlama uses GQA (4 KV heads, not 32) — that's why we use nkv here
    nl, _, hd, nkv, _ = model_config(config_only(model_name))
    W = 512
    configs = {
        f"Full cache ({num_tokens} tok)":  lambda: KVCache(nl, nkv, hd),
        f"Sliding window (W={W})":         lambda: SlidingWindowCache(nl, nkv, hd, window_size=W),
        f"StreamingLLM (4+{W-4})":         lambda: StreamingKVCache(nl, nkv, hd, num_sinks=4, window_size=W-4),
    }
    print(f"\n=== MEMORY SWEEP [{model_name}] (layers={nl}, kv_heads={nkv}, head_dim={hd}) ===")
    for name, factory in configs.items():
        mb = measure_memory(factory, num_tokens=num_tokens,
                            num_layers=nl, num_heads=nkv, head_dim=hd)
        print(f"  {name:<32s} {mb:>7.1f} MB")


def run_perplexity_sweep(model_name="gpt2", device="cuda"):
    model, tok = load_model(model_name, device=device)
    _, _, _, _, max_ctx = model_config(model)
    wiki = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")["text"]
    long_text = " ".join(wiki[:500])

    full_cap = max_ctx - 24

    print(f"\n=== PERPLEXITY SWEEP [{model_name}] (max_ctx={max_ctx}) ===")
    print(f"{'length':>7} | {'full':>8} | {'window':>8} | {'stream':>8}")
    for length in [512, 1024, 2048, 4096]:
        chunk = " ".join(long_text.split()[:length])

        if length <= full_cap:
            ppl_full = perplexity_with_cache(model, tok, chunk, "full", device=device)
        else:
            ppl_full = float("nan")

        ppl_win = perplexity_with_cache(model, tok, chunk, "window", W=512, device=device)
        ppl_str = perplexity_with_cache(model, tok, chunk, "streaming", W=512, num_sinks=4, device=device)
        print(f"{length:>7} | {ppl_full:>8.2f} | {ppl_win:>8.2f} | {ppl_str:>8.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["gpt2", "tinyllama"], default="gpt2")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--skip-memory", action="store_true")
    parser.add_argument("--skip-perplexity", action="store_true")
    args = parser.parse_args()

    if not args.skip_memory:
        run_memory_sweep(model_name=args.model)
    if not args.skip_perplexity:
        run_perplexity_sweep(model_name=args.model, device=args.device)
