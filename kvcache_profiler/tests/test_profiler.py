import unittest
from kvcache_profiler.profiler import KVCacheProfiler, MODELS, HARDWARE_PRESETS


class TestKVCacheProfiler(unittest.TestCase):
    def test_llama3_bytes_per_token(self):
        # Llama 3 8B: 32 layers, num_kv_heads=8, head_dim=128
        # effective_kv_dim = 2 * 8 * 128 = 2048
        # In BF16 (2 bytes): 32 * 2048 * 2 = 131,072 bytes per token
        profiler = KVCacheProfiler("llama-3-8b", "single-h100-sxm")
        bpt_bf16 = profiler.bytes_per_token("bf16")
        self.assertEqual(bpt_bf16, 131072.0)

        # In FP8 (1 byte): 32 * 2048 * 1 = 65,536 bytes
        bpt_fp8 = profiler.bytes_per_token("fp8")
        self.assertEqual(bpt_fp8, 65536.0)

    def test_deepseek_mla_efficiency(self):
        # DeepSeek V3 MLA: effective_kv_dim = 512 + 64 = 576
        # 61 layers * 576 * 2 bytes = 70,272 bytes per token
        # Compare with non-MLA: standard 128 heads would be 2 * 128 * 128 = 32,768 dim per layer!
        profiler = KVCacheProfiler("deepseek-v3", "single-h100-sxm")
        bpt_bf16 = profiler.bytes_per_token("bf16")
        self.assertEqual(bpt_bf16, 70272.0)

        # MLA saves >5x memory compared to full MHA across 61 layers
        full_mha_dim = 2 * 128 * 128
        full_mha_bpt = 61 * full_mha_dim * 2
        self.assertLess(bpt_bf16, full_mha_bpt / 4)

    def test_max_context_calculation(self):
        profiler = KVCacheProfiler("llama-3-8b", "single-h100-sxm")
        # 80GB HBM * 0.9 = 72GB - 16GB weights = 56GB available for KV cache
        # 56GB / 65536 bytes (FP8) ≈ 917,504 tokens
        max_tokens = profiler.max_concurrent_context(
            reserved_weights_gb=16.0, precision="fp8", max_hbm_utilization=0.90
        )
        self.assertGreater(max_tokens, 800000)
        self.assertLess(max_tokens, 1000000)

    def test_compression_pareto(self):
        profiler = KVCacheProfiler("llama-3-8b", "single-h100-sxm")
        pareto = profiler.evaluate_compression_pareto(context_len=8192, batch_size=16)
        self.assertEqual(len(pareto), 5)

        defect_row = [r for r in pareto if r["precision"] == "defect-2.13bit"][0]
        fp16_row = [r for r in pareto if r["precision"] == "fp16"][0]

        # DEFECT 2.13-bit should show >7x compression vs FP16
        self.assertGreater(defect_row["compression_ratio"], 7.0)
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

    def test_batch_simulate_context_sweep(self):
        profiler = KVCacheProfiler("llama-3-8b", "single-h100-sxm")
        res = profiler.batch_simulate_context_sweep(batch_size=8, context_window_steps=[1024, 4096, 16384])
        self.assertEqual(len(res), 3)
        self.assertLess(res[0]["kv_cache_gib"], res[1]["kv_cache_gib"])
        self.assertLess(res[1]["kv_cache_gib"], res[2]["kv_cache_gib"])


if __name__ == "__main__":
    unittest.main()
