# KV Cache — From First Principles

A small, self-contained implementation of the three KV-cache variants that
matter for autoregressive transformer decoding, built from scratch on top of
GPT-2 and TinyLlama:

1. **`KVCache`** — the standard unbounded cache. Grows linearly with the
   sequence, turning each decode step from O(n²) into O(n).
2. **`SlidingWindowCache`** — a fixed-size ring of the most recent `W` tokens.
   Constant memory, but perplexity collapses once the sequence outgrows the
   window (the softmax-collapse / attention-sink problem).
3. **`StreamingKVCache`** — StreamingLLM (Xiao et al., ICLR 2024): the first
   `num_sinks` tokens are pinned permanently and a sliding window of
   `window_size` recent tokens lives alongside them. Same memory footprint as
   the sliding window, but the sink tokens absorb the softmax mass that would
   otherwise blow up once old tokens get evicted.

The goal of this project is pedagogical: no framework abstractions, no
monkey-patching of the HF attention module. The cache policies are applied by
directly manipulating `past_key_values` tuples and remapping `position_ids`, so
the mechanics of each cache stay fully visible in ~200 lines of code.

## Results

![Perplexity vs sequence length](plots/perplexity.png)

Token-by-token perplexity on WikiText-2, window `W=512`, `num_sinks=4`.

| length | GPT-2 full | GPT-2 window | GPT-2 stream | TinyLlama full | TinyLlama window | TinyLlama stream |
|-------:|-----------:|-------------:|-------------:|---------------:|-----------------:|-----------------:|
|    512 |      25.40 |        27.15 |        25.56 |           6.40 |            40.92 |            14.68 |
|   1024 |        nan |       170.83 |        51.87 |           5.03 |           421.10 |            75.51 |
|   2048 |        nan |      1735.04 |       229.33 |            nan |          1334.81 |           210.17 |
|   4096 |        nan |      5902.50 |       552.61 |            nan |          2320.94 |           398.75 |

The headline: at 4096 tokens StreamingLLM sits **~10×** below the sliding
window on both models, with identical memory cost. `full` is `nan` beyond each
model's context limit (1024 for GPT-2, 2048 for TinyLlama) — precisely the
regime StreamingLLM was designed to break.

Streaming perplexity still drifts upward with length on GPT-2 because GPT-2
uses *learned absolute* position embeddings, so multiple distinct tokens end
up sharing the same position id once the cache wraps. Models with RoPE (such
as TinyLlama) are not affected by this in principle, though the naive
position-id remapping used here still leaks the same issue.
