### 🚀 Performance & Benchmarking Analysis
Profiled on an NVIDIA Tesla T4 GPU running TinyLlama-1.1B across concurrent requests:

- **Naive Engine (63.50 tok/s):** High raw throughput due to contiguous memory access, but highly vulnerable to severe VRAM fragmentation and early OOM faults under load.
- **Custom Paged Engine (44.12 tok/s):** Implements dynamic virtual memory page tables (4-token block sizing). Mitigates fragmentation entirely and stabilizes multi-tenant concurrency at the cost of slight Python-level indexing overhead.
- **Production vLLM Baseline (176.60 tok/s):** Achieved ~25% of production vLLM's operational speed. The remaining delta is entirely a factor of vLLM's fused C++/Triton kernel-level acceleration versus our high-level PyTorch tensor arbitration loops.