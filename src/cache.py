# src/cache.py
import torch
from src.config import LlamaConfig

class NaiveKVCache:
    def __init__(self, config: LlamaConfig, max_batch_size: int, max_seq_len: int = 512):
        self.max_batch_size = max_batch_size
        self.max_seq_len = max_seq_len
        self.num_layers = config.num_hidden_layers
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.hidden_size // config.num_attention_heads

        device = "cuda" if torch.cuda.is_available() else "cpu"
        # Allocate flat, contiguous buffers for Keys and Values across all layers
        # Shape: (num_layers, max_batch_size, num_kv_heads, max_seq_len, head_dim)
        self.key_buffer = torch.zeros(
            (self.num_layers, max_batch_size, self.num_kv_heads, max_seq_len, self.head_dim),
            device=device, dtype=torch.float16
        )
        self.value_buffer = torch.zeros(
            (self.num_layers, max_batch_size, self.num_kv_heads, max_seq_len, self.head_dim),
            device=device, dtype=torch.float16
        )
        
    def update_layer(self, layer_idx: int, batch_slot: int, start_idx: int, keys: torch.Tensor, values: torch.Tensor):
        """
        Injects new keys/values into a specific request's allocated batch slot.
        keys/values shape: (num_kv_heads, num_new_tokens, head_dim)
        """
        num_new_tokens = keys.shape[1]
        end_idx = start_idx + num_new_tokens

        # Prevent invalid writes when start_idx is negative or beyond the buffer.
        if end_idx <= 0 or start_idx >= self.max_seq_len:
            return

        dest_start = max(0, start_idx)
        src_start = 0 if start_idx >= 0 else -start_idx
        dest_end = min(self.max_seq_len, end_idx)
        src_end = src_start + (dest_end - dest_start)

        self.key_buffer[layer_idx, batch_slot, :, dest_start:dest_end, :] = keys[:, src_start:src_end, :]
        self.value_buffer[layer_idx, batch_slot, :, dest_start:dest_end, :] = values[:, src_start:src_end, :]
        
    def get_layer_history(self, layer_idx: int, batch_slots: list, current_lengths: list):
        """
        Retrieves the accumulated historical KV matrices for the active items in the batch.
        """
        max_len = max(current_lengths)
        # Extract slices up to the longest running sequence length in the current iteration
        k_past = self.key_buffer[layer_idx, batch_slots, :, :max_len, :]
        v_past = self.value_buffer[layer_idx, batch_slots, :, :max_len, :]
        return k_past, v_past