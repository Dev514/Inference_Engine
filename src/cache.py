import torch
from src.config import LlamaConfig

class NaiveKVCache:
    def __init__(self, config:LlamaConfig, max_batch_size: int, max_seq_len: int = 512 ):
        self.config = config
        self.max_batch_size = max_batch_size
        self.max_seq_len = max_seq_len
        self.num_layers = config.num_hidden_layers
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.hidden_size // config.num_attention_heads

        self.key_buffer = torch.zeros(
            (self.num_layers, self.max_batch_size, self.max_seq_len, self.head_dim),
            device="cuda", dtype=torch.float16
        )

        self.value_buffer = torch.zeros(
            (self.num_layers, self.max_batch_size, self.max_seq_len, self.head_dim),
            device="cuda", dtype=torch.float16
        )
    
    def update_layer(self, layer_idx: int, batch_slot: int, start_idx: int, keys: torch.Tensor, values: torch.Tensor):
        """
        Injects new keys/values into a specific request's allocated batch slot.
        keys/values shape: (num_kv_heads, num_new_tokens, head_dim)
        """
        num_new_tokens = keys.shape[1]
        end_idx = start_idx + num_new_tokens

        self.key_buffer[layer_idx, batch_slot, :, start_idx:end_idx, :] = keys
        self.value_buffer[layer_idx, batch_slot, :, start_idx:end_idx, :] = values
    

    def get_layer_history(self, layer_idx: int, batch_slot: int, current_lengths: list):
        """
        Retrieves the accumulated historical KV matrices for the active items in the batch.
        """

        max_len = max(current_lengths)
        k_past = self.key_buffer[layer_idx, batch_slot, :, :max_len, :]
        v_past = self.value_buffer[layer_idx, batch_slot, :, :max_len, :]

        return k_past, v_past
