# test_step1.py
import torch
from src.config import LlamaConfig
from src.model import LlamaModel
from src.weight_loader import load_weights

def run_sanity_check():
    # 1. Direct the paths to your downloaded files
    config_path = "./model_weights/TinyLlama-1.1B/config.json"
    safetensors_file = "./model_weights/TinyLlama-1.1B/model.safetensors"
    
    # 2. Automatically parse configuration variables from json
    config = LlamaConfig(config_path)
    model = LlamaModel(config)
    
    # 3. Load and transition layers to CUDA
    model = load_weights(model, safetensors_file)
    model.eval()
    
    # Mock Batch Pass
    dummy_input = torch.tensor([[1, 400, 203, 10], [1, 512, 1044, 88]], device="cuda")
    
    with torch.no_grad():
        logits = model(dummy_input)
        
    print("\n--- SANITY CHECK RESULT ---")
    print("Expected Output Shape (Batch, Tokens, Vocab): [2, 4, 32000]")
    print(f"Actual Engine Output Shape:                  {list(logits.shape)}")
    
    if logits.shape == (2, 4, 32000):
        print("\n🎉 Step 1 Complete! The backbone model functions perfectly.")
    else:
        print("\n❌ Dimension error. Check structural config specifications.")


if __name__ == "__main__":
    run_sanity_check()