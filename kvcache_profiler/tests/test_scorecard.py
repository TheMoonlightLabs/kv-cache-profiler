"""Tests for the serving scorecard generator."""

import unittest
from kvcache_profiler.scorecard import ServingEngineFlags, ScorecardGenerator


class TestScorecardGenerator(unittest.TestCase):

    def test_scorecard_generation(self):
        flags = ServingEngineFlags(
            engine="vllm",
            context_window=16384,
            batch_size=16,
            kv_quant="fp8",
            flash_attention=True,
            tensor_parallel=1,
        )
        card = ScorecardGenerator.generate_scorecard(
            model="Meta-Llama-3-8B",
            flags=flags,
            effective_throughput_tok_s=245.8,
            first_token_latency_ms=18.4,
        )
        self.assertTrue(card.scorecard_id.startswith("sc_"))
        self.assertGreater(card.hbm_used_gb, 0.0)
        self.assertIn(card.recompute_risk_level, ["LOW", "MODERATE", "CRITICAL"])
        self.assertEqual(len(card.digest_sha256), 64)


if __name__ == "__main__":
    unittest.main()
