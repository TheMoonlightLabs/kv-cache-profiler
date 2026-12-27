# System Architecture & Guidelines for kv-cache-profiler Agents

This repository provides tools for ML engineers and infrastructure teams to evaluate memory hierarchy requirements for LLM serving engines (vLLM, SGLang, TensorRT-LLM, LightLLM).

## Key Directives
- Prefer vectorized analytical formulas over ad-hoc guessing.
- When evaluating multi-turn agentic traces, distinguish clearly between the inclusive write-through regime and non-inclusive write-back with fixed-length compression (ZipBack).
- MLA (Multi-head Latent Attention) decouples query heads from KV cache size via low-rank projection (kv_lora_rank + qk_rope_dim), yielding ~576 elements per layer instead of 16k+.
