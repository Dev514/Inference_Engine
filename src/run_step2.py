import torch
from src.config import LlamaConfig
from src.model import LlamaModel
from src.weight_loader import load_weights
from src.engine import SimpleInferenceEngine

def main():
    config_path = "./model_weights/TinyLlama-1.1B/config.json"
    safetensors_file = "./model_weights/TinyLlama-1.1B/model.safetensors"

    config = LlamaConfig(config_path)
    model = LlamaModel(config)
    model = load_weights(model, safetensors_file)

    engine = SimpleInferenceEngine(config, model, max_batch_size=2)

    print("Adding requests to the inference engine...")
    engine.add_request(prompt_tokens=[1, 45, 230, 11, 89], max_tokens=15)  # Short job
    engine.add_request(prompt_tokens=[1, 901, 12, 4], max_tokens=40)       # Long job
    engine.add_request(prompt_tokens=[1, 33], max_tokens=10)              # Waiting job

    engine.generate()

if __name__ == "__main__":
    main()