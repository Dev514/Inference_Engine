# src/model.py
import torch
import torch.nn as nn
import math
from src.config import LlamaConfig

class LlamaRotaryEmbedding(nn.Module):
    def __init__(self, dim, max_position_embeddings=2048, base=10000, device=None):
        super().__init__()
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        # Calculate base frequencies strictly in FP32 to prevent phase collapse
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2, dtype=torch.float32, device=device) / self.dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x, seq_len=None):
        t = torch.arange(seq_len, device=x.device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos(), emb.sin()

def rotate_half(x):
    x1 = x[..., :x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)

def apply_rotary_pos_emb(q, k, cos, sin, position_ids):
    # Dynamic slicing based on active request positions
    cos = cos[position_ids].unsqueeze(1) # [B, 1, S, D]
    sin = sin[position_ids].unsqueeze(1) # [B, 1, S, D]
    
    q_embed = ((q * cos) + (rotate_half(q) * sin)).to(q.dtype)
    k_embed = ((k * cos) + (rotate_half(k) * sin)).to(k.dtype)
    return q_embed, k_embed

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        # Force variance math to run in float32 to prevent FP16 underflow zeros
        orig_dtype = x.dtype
        x_f32 = x.to(torch.float32)
        variance = x_f32.pow(2).mean(-1, keepdim=True)
        x_norm = x_f32 * torch.rsqrt(variance + self.eps)
        return (x_norm.to(orig_dtype)) * self.weight

class LlamaMLP(nn.Module):
    def __init__(self, config: LlamaConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

class LlamaAttention(nn.Module):
    def __init__(self, config: LlamaConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.num_kv_heads = config.num_key_value_heads
        
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)
        
        self.rotary_emb = LlamaRotaryEmbedding(self.head_dim, config.max_position_embeddings)
        self.scale = 1.0 / math.sqrt(self.head_dim)

    def forward(self, x, position_ids, cache=None, batch_slots=None, current_lengths=None):
        B, S, _ = x.shape
        
        q = self.q_proj(x).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)

        max_pos = position_ids.max().item() + 1
        cos, sin = self.rotary_emb(q, seq_len=max_pos)
        
        cos = cos.to(q.dtype)
        sin = sin.to(q.dtype)
        
        q, k = apply_rotary_pos_emb(q, k, cos, sin, position_ids)

        if cache is not None and batch_slots is not None:
            for idx, slot in enumerate(batch_slots):
                start_idx = current_lengths[idx] - S
                cache.update_layer(self.layer_idx, slot, start_idx, k[idx], v[idx])
            
            k, v = cache.get_layer_history(self.layer_idx, batch_slots, current_lengths)

        num_queries_per_kv = self.num_heads // self.num_kv_heads
        if num_queries_per_kv > 1:
            k = k.repeat_interleave(num_queries_per_kv, dim=1)
            v = v.repeat_interleave(num_queries_per_kv, dim=1)

        total_seq_len = k.shape[-2] 
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        
        # Robust Upper-Triangular Masking Matrix block
        mask = torch.full((S, total_seq_len), float("-inf"), device=x.device, dtype=x.dtype)
        if S > 1:
            # Prefill mask: block future context items cleanly
            mask = torch.full((S, total_seq_len), float("-inf"), device=x.device, dtype=x.dtype).triu(1)
        else:
            # Decode mask: Allow looking at all past items up to current length step
            mask.fill_(0.0)
            
        scores = scores + mask
        attention_probs = torch.softmax(scores, dim=-1)
        output = torch.matmul(attention_probs, v)
        
        output = output.transpose(1, 2).contiguous().view(B, S, -1)
        return self.o_proj(output)

class LlamaDecoderLayer(nn.Module):
    def __init__(self, config: LlamaConfig, layer_idx: int):
        super().__init__()
        self.self_attn = LlamaAttention(config, layer_idx)
        self.mlp = LlamaMLP(config)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, x, position_ids, cache=None, batch_slots=None, current_lengths=None):
        x = x + self.self_attn(self.input_layernorm(x), position_ids, cache, batch_slots, current_lengths)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x

class LlamaModel(nn.Module):
    def __init__(self, config: LlamaConfig):
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([LlamaDecoderLayer(config, idx) for idx in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(self, input_ids, position_ids, cache=None, batch_slots=None, current_lengths=None):
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            x = layer(x, position_ids, cache, batch_slots, current_lengths)
        x = self.norm(x)
        return self.lm_head(x)