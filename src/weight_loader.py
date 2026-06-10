from safetensors.torch import load_file
import torch

def load_weights(model, weight_path):
    print(f"Loading weights from {weight_path}...")
    state_dict = load_file(weight_path)
    custom_state_dict = {}

    for hf_key, tensor in state_dict.items():
        custom_key = hf_key.replace("model.", "")
        custom_state_dict[custom_key] = tensor

    model.load_state_dict(custom_state_dict, strict=False)
    print("Weights loaded successfully.")
    return model.to("cuda" if torch.cuda.is_available() else "cpu")