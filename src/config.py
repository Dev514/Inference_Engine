# src/config.py
import json
import os

class LlamaConfig:
    def __init__(self, config_json_path: str):
        if not os.path.exists(config_json_path):
            raise FileNotFoundError(f"Could not find config.json at {config_json_path}")
            
        with open(config_json_path, "r") as f:
            config_data = json.load(f)
            
        # Dynamically read and map properties from the official config.json
        self.vocab_size = config_data.get("vocab_size", 32000)
        self.hidden_size = config_data.get("hidden_size", 2048)
        self.intermediate_size = config_data.get("intermediate_size", 5632)
        self.num_hidden_layers = config_data.get("num_hidden_layers", 22)
        self.num_attention_heads = config_data.get("num_attention_heads", 32)
        self.eos_token_id = config_data.get("eos_token_id", 2)
        # Handle structural variations (some models use different key names)
        self.num_key_value_heads = config_data.get(
            "num_key_value_heads", 
            config_data.get("num_attention_heads", 32) # Fallback to standard MHA if GQA keys don't exist
        )
        
        self.rms_norm_eps = float(config_data.get("rms_norm_eps", 1e-5))
        self.max_position_embeddings = config_data.get("max_position_embeddings", 2048)
        
        print(f"Successfully loaded configuration for model architecture: {config_data.get('model_type', 'unknown')}")