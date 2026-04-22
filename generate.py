import torch


@torch.no_grad()
def generate_naive(model, input_ids, max_new_tokens=200):
    for _ in range(max_new_tokens):
        out = model(input_ids)
        next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        input_ids = torch.cat([input_ids, next_token], dim=1)
    return input_ids


@torch.no_grad()
def generate_with_cache(model, input_ids, cache, max_new_tokens=200):
    out = model(input_ids, use_cache=True)
    past = out.past_key_values
    next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    generated = [next_token]
    for _ in range(max_new_tokens - 1):
        out = model(next_token, past_key_values=past, use_cache=True)
        past = out.past_key_values
        next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        generated.append(next_token)
    return torch.cat([input_ids] + generated, dim=1)


@torch.no_grad()
def generate_streaming(model, input_ids, cache, max_new_tokens=200):
    out = model(input_ids, past_key_values=None, use_cache=True,
                position_ids=torch.arange(input_ids.size(1)).unsqueeze(0))
    next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    generated = [next_token]

    for _ in range(max_new_tokens - 1):
        pos = cache.position_ids().unsqueeze(0)
        out = model(next_token, use_cache=True, position_ids=pos)
        next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        generated.append(next_token)

    return torch.cat([input_ids] + generated, dim=1)
