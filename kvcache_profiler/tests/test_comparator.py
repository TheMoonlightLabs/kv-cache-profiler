"""Tests for ScorecardComparator."""

import unittest
from kvcache_profiler.scorecard import ServingEngineFlags, ScorecardGenerator
from kvcache_profiler.scorecard_comparator import ScorecardComparator


class TestScorecardComparator(unittest.TestCase):

    def test_comparator_matrix_and_pareto(self):
        f1 = ServingEngineFlags("vllm", 16384, 8, "fp8", True)
        f2 = ServingEngineFlags("llama.cpp", 16384, 8, "q4_0", True)
        f3 = ServingEngineFlags("sglang", 16384, 8, "none", True)

        sc1 = ScorecardGenerator.generate_scorecard("Meta-Llama-3-8B", f1, 320.0, 16.0)
        sc2 = ScorecardGenerator.generate_scorecard("Meta-Llama-3-8B", f2, 180.0, 24.0)
        sc3 = ScorecardGenerator.generate_scorecard("Meta-Llama-3-8B", f3, 340.0, 15.0)

        res = ScorecardComparator.compare([sc1, sc2, sc3])
        self.assertEqual(res["count"], 3)
        self.assertEqual(res["best_throughput"]["scorecard_id"], sc3.scorecard_id)
        self.assertEqual(res["best_memory"]["scorecard_id"], sc2.scorecard_id)
        self.assertIn(sc2.scorecard_id, res["pareto_optimal_ids"])
        self.assertIn(sc3.scorecard_id, res["pareto_optimal_ids"])


if __name__ == "__main__":
    unittest.main()
