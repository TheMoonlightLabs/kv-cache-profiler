"""Unit and functional tests for KVCacheProfiler."""

import unittest
from kvcache_profiler.profiler import KVCacheProfiler, MODELS, HARDWARE_PRESETS, PRECISION_BITS


class TestKVCacheProfiler(unittest.TestCase):

    def test_llama3_8b_bytes_per_token(self):
        # Llama 3 8B: 32 layers, 8 kv heads, head_dim 128.
        # effective_kv_dim = 2 * 8 * 128 = 2048 elements/layer.
        # 32 layers * 2048 = 65536 elements per token across all layers.
        # BF16 = 2 bytes/element -> 131,072 bytes/token = 128 KB/token.
        profiler = KVCacheProfiler("llama-3-8b", "single-h100-sxm")
        bpt_bf16 = profiler.bytes_per_token("bf16")
        self.assertEqual(bpt_bf16, 131072.0)

        # FP8 = 1 byte/element -> 65,536 bytes/token = 64 KB/token.
        bpt_fp8 = profiler.bytes_per_token("fp8")
        self.assertEqual(bpt_fp8, 65536.0)

        # DEFECT 2.13-bit = (2.13 / 8) * 65536 = 17,448.96 bytes/token (~7.5x compression vs BF16)
        bpt_defect = profiler.bytes_per_token("defect_2bit")
        self.assertAlmostEqual(bpt_defect, 65536 * (2.13 / 8.0), places=2)

    def test_deepseek_mla_compression(self):
        # DeepSeek-V3/R1 Multi-head Latent Attention (MLA)
        # 61 layers, kv_lora_rank 512, qk_rope_dim 64 -> 576 elements per layer.
        # vs standard MHA (128 heads * 128 = 16384) -> MLA is >28x smaller KV representation!
        profiler = KVCacheProfiler("deepseek-v3-mla", "8x-h100-node")
        bpt_mla = profiler.bytes_per_token("bf16")
        # 61 * 576 * 2 bytes = 70,272 bytes per token
        self.assertEqual(bpt_mla, 61 * 576 * 2.0)

    def test_concurrency_calculation(self):
        profiler = KVCacheProfiler("llama-3-8b", "single-h100-sxm")
        # H100 80GB, reserved 16GB weights -> 64GB available for KV.
        # 64GB / (131072 bytes * 8192 tokens) = 64 * 1024^3 / 1073741824 = 64 sessions
        concurrency = profiler.max_concurrent_context(
            reserved_model_weights_gb=16.0,
            context_len=8192,
            precision="bf16",
            tier="hbm",
        )
        self.assertEqual(concurrency, 64)

    def test_pareto_evaluation(self):
        profiler = KVCacheProfiler("llama-3-8b", "single-h100-sxm")
        pareto = profiler.evaluate_compression_pareto(context_len=4096, batch_size=8)
        self.assertEqual(len(pareto), len(PRECISION_BITS))
        # Ensure compression ratio ordering
        fp16_row = next(r for r in pareto if r["precision"] == "fp16")
        defect_row = next(r for r in pareto if r["precision"] == "defect_2bit")
        self.assertGreater(defect_row["compression_ratio"], fp16_row["compression_ratio"])
        self.assertLess(defect_row["memory_gb"], fp16_row["memory_gb"])

    def test_agentic_trace_simulation(self):
        profiler = KVCacheProfiler("llama-3-8b", "single-h100-sxm")
        trace = profiler.simulate_agentic_trace(
            num_turns=6,
            tokens_per_turn=2048,
            batch_size=16,
            reserved_weights_gb=20.0,
            tiering_policy="zipback_writeback",
            precision="fp8",
        )
        self.assertEqual(len(trace["turns"]), 6)
        self.assertEqual(trace["policy"], "zipback_writeback")


if __name__ == "__main__":
    unittest.main()
