import torch
from transformers import (
    GPT2LMHeadModel, GPT2Tokenizer,
    AutoConfig, AutoModelForCausalLM, AutoTokenizer,
)

TINYLLAMA_ID = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"


def load_gpt2(device="cpu"):
    model = GPT2LMHeadModel.from_pretrained("gpt2").eval().to(device)
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    return model, tokenizer


def load_tinyllama(device="cuda"):
    # fp16 on GPU fits in 4GB; CPU fp16 matmul is slow/unsupported
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        TINYLLAMA_ID, torch_dtype=dtype,
    ).eval().to(device)
    tokenizer = AutoTokenizer.from_pretrained(TINYLLAMA_ID)
    return model, tokenizer


def config_only(model_name):
    name = {"gpt2": "gpt2", "tinyllama": TINYLLAMA_ID}[model_name]
    cfg = AutoConfig.from_pretrained(name)
    class _Stub:
        pass
    stub = _Stub()
    stub.config = cfg
    return stub


def model_config(model):
    cfg = model.config
    num_layers = getattr(cfg, "n_layer", None) or cfg.num_hidden_layers
    num_heads = getattr(cfg, "n_head", None) or cfg.num_attention_heads
    hidden = getattr(cfg, "n_embd", None) or cfg.hidden_size
    head_dim = hidden // num_heads
    num_kv_heads = getattr(cfg, "num_key_value_heads", None) or num_heads
    max_ctx = getattr(cfg, "n_positions", None) or getattr(cfg, "max_position_embeddings", 2048)
    return num_layers, num_heads, head_dim, num_kv_heads, max_ctx
