# KV-Cache Serving & Memory Hierarchy Profiler (`kv-cache-profiler`)

[![Tests](https://img.shields.io/badge/tests-passing-brightgreen)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)

An analytical and empirical profiler for modern Large Language Model (LLM) serving systems. Helps ML engineers and infrastructure teams quantify the KV-cache bottleneck across memory hierarchies (GPU HBM, Host DRAM, NVMe SSD), compare attention architectures (MHA, GQA, and DeepSeek MLA), and evaluate state-of-the-art compression techniques (FP8, INT4, DEFECT 2.13-bit codebooks, ZipBack write-back).

## Key Features

1. **Architecture & Attention Support:**
   - **GQA / MQA:** Meta-Llama-3-8B/70B, Mistral-7B, Qwen-2.5-72B
   - **MLA (Multi-head Latent Attention):** DeepSeek-V3 / R1 (576 effective elements/token vs 16,384 in traditional MHA)
2. **Quantization & Compression Modeling:**
   - FP16/BF16 baseline (16 bits/elem)
   - FP8 (8 bits/elem)
   - INT4 (4 bits/elem)
   - DEFECT (2.13 bits/elem pre-RoPE pair codebook from arXiv:2612.22714)
   - StateTier recurrent state quantization (arXiv:2612.07603)
3. **Agentic Memory Hierarchy Simulation:**
   - Simulates multi-turn context accumulation (SWE-bench / coding agents)
   - Models the transition from the *reuse regime* to the catastrophic *recompute regime*
   - Benchmarks write-through caching vs ZipBack lossless write-back (arXiv:2612.34404)
4. **Interactive Dashboard & Dual Audience Specs:**
   - Web explorer hosted via GitHub Pages (`docs/index.html`)
   - Machine-readable `/openapi.json`, `/SKILL.md`, `/AGENTS.md`, and `/llms.txt`

## Installation & CLI Usage

```bash
git clone https://github.com/TheMoonlightLabs/kv-cache-profiler.git
cd kv-cache-profiler

# Run tests
python3 -m unittest kvcache_profiler/tests/test_profiler.py

# Inspect memory footprint & concurrency ceilings
python3 -m kvcache_profiler.cli --model llama-3-8b --hw single-h100-sxm --context-len 8192 --batch-size 16

# Compare the compression Pareto frontier
python3 -m kvcache_profiler.cli --model deepseek-v3-mla --mode pareto

# Simulate multi-turn agentic SWE-bench context explosion
python3 -m kvcache_profiler.cli --model llama-3-70b --mode agentic-trace
```

## Verification Evidence
- **Browser-Use Cloud Automated Verification**: Verified DOM interaction, model dropdown ('DeepSeek-V3/R1 MLA'), reactive metric updates (68.6 KB/token, 119 max H100 sessions), and table updates (DEFECT 7.51x compression ratio).
- **E2B Sandbox Benchmark**: Independent sandbox run confirming 128k context stream footprints: Llama 3 70B (40.0 GB BF16 / 20.0 GB FP8) vs DeepSeek V3 MLA (8.58 GB BF16 / 4.29 GB FP8) yielding a 4.66x memory compression factor.

## References & arXiv Grounding
- **ZipBack:** *Agentic LLM Serving with Lossless KV Compression and Write-Back* (Moon et al., 2026, cs.DC, arXiv:2612.34404)
- **DEFECT:** *Query-Calibrated Mixed-Precision KV Cache Compression for Long-Context LLM Serving* (Su et al., 2026, cs.CL, arXiv:2612.22714)
- **StateTier:** *Run Exact, Rest Compressed: Slot-Efficient Recurrent State Caching for Hybrid LLM Serving* (Li et al., 2026, cs.LG, arXiv:2612.07603)
- **DeepSeek-V3:** Multi-head Latent Attention (MLA) architectural specifications
