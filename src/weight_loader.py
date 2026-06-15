# src/weight_loader.py
from safetensors.torch import load_file
import torch

def load_weights(model, safetensors_path):
    print(f"\n==========================================")
    print(f"🔄 LOADING WEIGHTS FROM: {safetensors_path}")
    print(f"==========================================")
    
    state_dict = load_file(safetensors_path)
    model_state_dict = model.state_dict()
    custom_state_dict = {}
    
    matched_keys = 0
    
    for hf_key, tensor in state_dict.items():
        # Map Hugging Face keys directly to our custom model architecture keys
        custom_key = hf_key
        
        # 1. Strip top-level model prefix if it exists
        if custom_key.startswith("model."):
            custom_key = custom_key.replace("model.", "", 1)
            
        # 2. Check for direct match
        if custom_key in model_state_dict:
            if tensor.shape == model_state_dict[custom_key].shape:
                custom_state_dict[custom_key] = tensor
                matched_keys += 1
                continue
                
        # 3. Fallback: If it still doesn't match, let's print it to see what's wrong
        # This prevents silent failures!
        print(f"⚠️ Unmatched weight in file: '{hf_key}' -> tried target name: '{custom_key}'")

    # If the checkpoint uses tied embeddings and lacks an explicit lm_head, share embed_tokens into lm_head.
    if "lm_head.weight" not in custom_state_dict and "embed_tokens.weight" in custom_state_dict:
        custom_state_dict["lm_head.weight"] = custom_state_dict["embed_tokens.weight"]
        matched_keys += 1
        print("ℹ️ Tied lm_head.weight to embed_tokens.weight because lm_head was missing from the checkpoint.")

    # Force inject into model
    info = model.load_state_dict(custom_state_dict, strict=False)
    
    print(f"\n🎯 Weight Loading Summary:")
    print(f"   - Successfully matched & loaded: {matched_keys} tensors.")
    print(f"   - Target weights in your model:  {len(model_state_dict)} tensors.")
    
    if len(info.missing_keys) > 0:
        print(f"\n🚨 CRITICAL WARNING: {len(info.missing_keys)} layers were left UNINITIALIZED!")
        print(f"   First 5 missing layers: {info.missing_keys[:5]}")
        print(f"==========================================\n")
    else:
        print(f"🎉 All weights matched perfectly with no missing layers!")
        print(f"==========================================\n")
        
    return model