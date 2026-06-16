# src/benchmark.py
import os
import sys
import time
import torch

# Fix the import resolution path so Python can find the 'src' directory
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(CURRENT_DIR)
if PARENT_DIR not in sys.path:
    sys.path.insert(0, PARENT_DIR)

from src.config import LlamaConfig
from src.model import LlamaModel
from src.weight_loader import load_weights
from src.engine import SimpleInferenceEngine, PagedInferenceEngine

# Controlled Test Parameters
PROMPTS = [
    "The capital of France is",
    "Deep learning is a subset of",
    "To build a house, you need",
    "Artificial intelligence will shape the future of healthcare by"
]
MAX_TOKENS = 32
MODEL_DIR = "./model_weights/TinyLlama-1.1B"

def benchmark_custom_engine(engine_class, name, config, model):
    # Initialize engine wrapper configuration exactly as it is right now
    if name == "Custom Paged":
        engine = engine_class(config, model, f"{MODEL_DIR}/tokenizer.json", max_batch_size=4, num_blocks=500, block_size=4)
    else:
        engine = engine_class(config, model, f"{MODEL_DIR}/tokenizer.json", max_batch_size=4)
    
    # 1. Capture and keep a permanent local reference to the requests 
    # before the engine starts processing and popping them!
    tracked_requests = []
    for p in PROMPTS:
        engine.add_request(p, max_tokens=MAX_TOKENS)
    
    # SimpleInferenceEngine and PagedInferenceEngine hold requests in waiting_queue initially
    tracked_requests = list(engine.waiting_queue)
        
    # Warm up CUDA kernels to ensure accurate hardware timing benchmarks
    torch.cuda.synchronize()
    
    start_time = time.perf_counter()
    engine.generate()
    torch.cuda.synchronize()
    total_time = time.perf_counter() - start_time
    
    # 2. NO-COUNTER FIX: Compute the total generated tokens by summing 
    # the length of the token list inside our locally kept references!
    total_tokens = sum(len(req.generated_tokens) for req in tracked_requests)
    
    tokens_per_second = total_tokens / total_time if total_time > 0 else 0
    return tokens_per_second, total_time, total_tokens

def benchmark_vllm():
    # Mute verbose framework setup infrastructure logs
    os.environ["VLLM_LOGGING_LEVEL"] = "WARNING"
    from vllm import LLM, SamplingParams
    
    # MEMORY FIX: enforce_eager skips heavy CUDA graphs, 
    # gpu_memory_utilization safely limits the memory pool footprint to 40%
    llm = LLM(
        model=MODEL_DIR, 
        tensor_parallel_size=1, 
        dtype="float16", 
        enforce_eager=True, 
        gpu_memory_utilization=0.4
    )
    sampling_params = SamplingParams(max_tokens=MAX_TOKENS, temperature=0.0)
    
    torch.cuda.synchronize()
    start_time = time.perf_counter()
    outputs = llm.generate(PROMPTS, sampling_params)
    torch.cuda.synchronize()
    
    total_time = time.perf_counter() - start_time
    total_generated_tokens = sum(len(out.outputs[0].token_ids) for out in outputs)
    
    tokens_per_second = total_generated_tokens / total_time
    return tokens_per_second, total_time, total_generated_tokens

def main():
    print("⏳ Initializing unified engine models and configurations...")
    config = LlamaConfig(f"{MODEL_DIR}/config.json")
    
    print("\n🚀 Starting Live Benchmarking Suite...\n" + "="*65)
    
    # --- TEST 1: Naive Continuous Batching ---
    print("[TEST 1/3] Running Naive Continuous Batching Engine...")
    model_naive = LlamaModel(config).half().eval().to("cuda")
    model_naive = load_weights(model_naive, f"{MODEL_DIR}/model.safetensors")
    
    naive_tps, naive_time, naive_tokens = benchmark_custom_engine(SimpleInferenceEngine, "Naive", config, model_naive)
    
    # Clean up memory allocations before the next run
    del model_naive
    torch.cuda.empty_cache()
    
    # --- TEST 2: Your Custom Paged Attention Engine ---
    print("\n[TEST 2/3] Running Custom Paged Engine...")
    model_paged = LlamaModel(config).half().eval().to("cuda")
    model_paged = load_weights(model_paged, f"{MODEL_DIR}/model.safetensors")
    
    paged_tps, paged_time, paged_tokens = benchmark_custom_engine(PagedInferenceEngine, "Custom Paged", config, model_paged)
    
    # Clear custom engine footprints to provide a clear runway for vLLM
    del model_paged
    torch.cuda.empty_cache()
    
    # --- TEST 3: Production vLLM Engine ---
    print("\n[TEST 3/3] Running Production vLLM Framework...")
    vllm_tps, vllm_time, vllm_tokens = benchmark_vllm()
    torch.cuda.empty_cache()
    
    # --- FINAL COMPARATIVE METRICS REPORT ---
    print("\n" + "="*65)
    print("📊 FINAL INFERENCE ENGINE PERFORMANCE REPORT")
    print("="*65)
    print(f"1. Naive Engine:       {naive_tps:7.2f} tok/s | Time: {naive_time:6.3f}s | Tokens: {naive_tokens}")
    print(f"2. Your Paged Engine:  {paged_tps:7.2f} tok/s | Time: {paged_time:6.3f}s | Tokens: {paged_tokens}")
    print(f"3. Production vLLM:    {vllm_tps:7.2f} tok/s | Time: {vllm_time:6.3f}s | Tokens: {vllm_tokens}")
    print("="*65)
    
    if vllm_tps > 0:
        efficiency = (paged_tps / vllm_tps) * 100
        print(f"🎯 Your engine achieved {efficiency:.1f}% of production vLLM's baseline speed!")
    print("="*65 + "\n")

if __name__ == "__main__":
    main()