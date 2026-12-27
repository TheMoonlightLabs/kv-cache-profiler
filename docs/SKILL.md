# SKILL: kv-cache-profiler

Run analytical and empirical LLM serving memory and KV-cache bottleneck profiling.

## Usage

```bash
# Calculate Pareto frontier for DeepSeek-V3 MLA architecture
python3 -m kvcache_profiler.cli --model deepseek-v3-mla --mode pareto --json

# Calculate maximum concurrent streams for Llama 3 70B on 8x H100
python3 -m kvcache_profiler.cli --model llama-3-70b --hw 8x-h100-node --context-len 16384 --batch-size 32

# Simulate multi-turn agentic SWE-bench context explosion (ZipBack comparison)
python3 -m kvcache_profiler.cli --model llama-3-8b --mode agentic-trace --json
```

## Supported Models
- `llama-3-8b` (Meta-Llama-3-8B)
- `llama-3-70b` (Meta-Llama-3-70B)
- `deepseek-v3-mla` (DeepSeek-V3/R1 Multi-head Latent Attention)
- `mistral-7b` (Mistral-7B-v0.3)
- `qwen-2.5-72b` (Qwen-2.5-72B)

## Precision Rails
- `bf16`, `fp16` (16-bit)
- `fp8` (8-bit)
- `int4` (4-bit)
- `defect_2bit` (2.13-bit query-calibrated codebook)
- `statetier_int8` (8-bit recurrent state)
