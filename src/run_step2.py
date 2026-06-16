# run_step2.py
import torch
from src.config import LlamaConfig
from src.model import LlamaModel
from src.weight_loader import load_weights
from src.engine import SimpleInferenceEngine, PagedInferenceEngine

def main():
    config_path = "./model_weights/TinyLlama-1.1B/config.json"
    safetensors_file = "./model_weights/TinyLlama-1.1B/model.safetensors"
    tokenizer_path = "./model_weights/TinyLlama-1.1B/tokenizer.json"  # Path to your browser download
    
    # Initialize Core Components
    config = LlamaConfig(config_path)
    model = LlamaModel(config)
    model = load_weights(model, safetensors_file)
    model = model.half().eval().to("cuda")
    
    # Instantiate the engine with the tokenizer linked
    # engine = SimpleInferenceEngine(config, model, tokenizer_path, max_batch_size=2)
    engine = PagedInferenceEngine(config, model, tokenizer_path, max_batch_size=2, num_blocks=500, block_size=4)
    # Give it real text commands!
    print("\nQueueing text commands...")
    engine.add_request("The capital of France is ?", max_tokens=6)
    engine.add_request("Deep learning is a subset of", max_tokens=15)
    engine.add_request("To build a house, you need", max_tokens=12)
    
    # Run the continuous engine
    engine.generate()

if __name__ == "__main__":
    main()