import torch


class KVCache:
    def __init__(self, num_layers, num_heads, head_dim, dtype=torch.float32, device="cpu"):
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.keys = [None] * num_layers
        self.values = [None] * num_layers

    def update(self, layer_idx, new_key, new_value):
        if self.keys[layer_idx] is None:
            self.keys[layer_idx] = new_key
            self.values[layer_idx] = new_value
        else:
            self.keys[layer_idx] = torch.cat([self.keys[layer_idx], new_key], dim=2)
            self.values[layer_idx] = torch.cat([self.values[layer_idx], new_value], dim=2)
        return self.keys[layer_idx], self.values[layer_idx]

    def seq_len(self, layer_idx=0):
        if self.keys[layer_idx] is None:
            return 0
        return self.keys[layer_idx].shape[2]

    @property
    def memory_bytes(self):
        total = 0
        for k, v in zip(self.keys, self.values):
            if k is not None:
                total += k.element_size() * k.numel()
                total += v.element_size() * v.numel()
        return total


class SlidingWindowCache:
    def __init__(self, num_layers, num_heads, head_dim, window_size=512, dtype=torch.float32, device="cpu"):
        self.window_size = window_size
        self.num_layers = num_layers
        self.k_cache = torch.zeros(num_layers, 1, num_heads, window_size, head_dim, dtype=dtype, device=device)
        self.v_cache = torch.zeros_like(self.k_cache)
        self.current_len = 0

    def update(self, layer_idx, new_key, new_value):
        if self.current_len < self.window_size:
            self.k_cache[layer_idx, :, :, self.current_len:self.current_len+1, :] = new_key
            self.v_cache[layer_idx, :, :, self.current_len:self.current_len+1, :] = new_value
            if layer_idx == self.num_layers - 1:
                self.current_len += 1
        else:
            # shift left then write new token at the end; clone avoids in-place aliasing
            self.k_cache[layer_idx, :, :, :-1, :] = self.k_cache[layer_idx, :, :, 1:, :].clone()
            self.v_cache[layer_idx, :, :, :-1, :] = self.v_cache[layer_idx, :, :, 1:, :].clone()
            self.k_cache[layer_idx, :, :, -1:, :] = new_key
            self.v_cache[layer_idx, :, :, -1:, :] = new_value

        valid_len = min(self.current_len, self.window_size)
        return self.k_cache[layer_idx, :, :, :valid_len, :], self.v_cache[layer_idx, :, :, :valid_len, :]

    @property
    def memory_bytes(self):
        return (self.k_cache.element_size() * self.k_cache.numel()
                + self.v_cache.element_size() * self.v_cache.numel())


class StreamingKVCache:
    def __init__(self, num_layers, num_heads, head_dim, num_sinks=4, window_size=508,
                 dtype=torch.float32, device="cpu"):
        self.num_sinks = num_sinks
        self.window_size = window_size
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.total_capacity = num_sinks + window_size

        self.sink_k = [None] * num_layers
        self.sink_v = [None] * num_layers
        self.num_sinks_stored = 0

        self.recent_k = torch.zeros(num_layers, 1, num_heads, window_size, head_dim, dtype=dtype, device=device)
        self.recent_v = torch.zeros_like(self.recent_k)
        self.recent_ptr = 0
        self.recent_filled = 0

        self.total_seen = 0

    def update(self, layer_idx, new_key, new_value):
        if self.num_sinks_stored < self.num_sinks:
            if self.sink_k[layer_idx] is None:
                self.sink_k[layer_idx] = new_key
                self.sink_v[layer_idx] = new_value
            else:
                self.sink_k[layer_idx] = torch.cat([self.sink_k[layer_idx], new_key], dim=2)
                self.sink_v[layer_idx] = torch.cat([self.sink_v[layer_idx], new_value], dim=2)
            if layer_idx == self.num_layers - 1:
                self.num_sinks_stored += 1
                self.total_seen += 1
        else:
            self.recent_k[layer_idx, 0, :, self.recent_ptr, :] = new_key[0, :, 0, :]
            self.recent_v[layer_idx, 0, :, self.recent_ptr, :] = new_value[0, :, 0, :]
            if layer_idx == self.num_layers - 1:
                self.recent_ptr = (self.recent_ptr + 1) % self.window_size
                self.recent_filled = min(self.recent_filled + 1, self.window_size)
                self.total_seen += 1

            sink_k = self.sink_k[layer_idx]
            sink_v = self.sink_v[layer_idx]

            if self.recent_filled == 0:
                return sink_k, sink_v

            if self.recent_filled < self.window_size:
                rec_k = self.recent_k[layer_idx, :, :, :self.recent_filled, :]
                rec_v = self.recent_v[layer_idx, :, :, :self.recent_filled, :]
            else:
                idx = (self.recent_ptr + torch.arange(self.window_size, device=self.recent_k.device)) % self.window_size
                rec_k = self.recent_k[layer_idx, :, :, idx, :]
                rec_v = self.recent_v[layer_idx, :, :, idx, :]

            full_k = torch.cat([sink_k, rec_k], dim=2)
            full_v = torch.cat([sink_v, rec_v], dim=2)
            return full_k, full_v

    def position_ids(self):
        # positions must reflect actual token positions, not cache slots
        sink_pos = torch.arange(self.num_sinks_stored)
        if self.recent_filled == 0:
            return sink_pos
        start = self.total_seen - self.recent_filled
        recent_pos = torch.arange(start, self.total_seen)
        return torch.cat([sink_pos, recent_pos])

    @property
    def memory_bytes(self):
        sink_bytes = 0
        for k, v in zip(self.sink_k, self.sink_v):
            if k is not None:
                sink_bytes += k.element_size() * k.numel()
                sink_bytes += v.element_size() * v.numel()
        recent_bytes = (self.recent_k.element_size() * self.recent_k.numel()
                        + self.recent_v.element_size() * self.recent_v.numel())
        return sink_bytes + recent_bytes

    def save(self, path):
        torch.save({
            "sink_k": self.sink_k, "sink_v": self.sink_v,
            "recent_k": self.recent_k, "recent_v": self.recent_v,
            "recent_ptr": self.recent_ptr, "recent_filled": self.recent_filled,
            "num_sinks_stored": self.num_sinks_stored,
            "total_seen": self.total_seen,
        }, path)

    def load(self, path):
        state = torch.load(path)
        self.sink_k = state["sink_k"]
        self.sink_v = state["sink_v"]
        self.recent_k = state["recent_k"]
        self.recent_v = state["recent_v"]
        self.recent_ptr = state["recent_ptr"]
        self.recent_filled = state["recent_filled"]
        self.num_sinks_stored = state["num_sinks_stored"]
        self.total_seen = state["total_seen"]
