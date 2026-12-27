"""
Comparative Scorecard Matrix & Pareto Optimization Engine.
Compares serving scorecards across engines (vLLM, llama.cpp, SGLang) and quant modes.
Calculates memory-efficiency delta, speedup factors, and Pareto optimal configurations.
"""

from typing import List, Dict, Any
from .scorecard import BenchmarkScorecard


class ScorecardComparator:
    """Compares multiple BenchmarkScorecard instances and identifies Pareto frontiers."""

    @staticmethod
    def compare(scorecards: List[BenchmarkScorecard]) -> Dict[str, Any]:
        if not scorecards:
            return {"count": 0, "matrix": [], "best_throughput": None, "best_memory": None}

        sorted_by_throughput = sorted(
            scorecards, key=lambda s: s.effective_throughput_tok_s, reverse=True
        )
        sorted_by_memory = sorted(
            scorecards, key=lambda s: (s.hbm_used_gb + s.host_dram_used_gb)
        )

        matrix = []
        for sc in scorecards:
            total_mem = round(sc.hbm_used_gb + sc.host_dram_used_gb, 2)
            matrix.append({
                "scorecard_id": sc.scorecard_id,
                "engine": sc.flags.engine,
                "kv_quant": sc.flags.kv_quant,
                "context_window": sc.flags.context_window,
                "batch_size": sc.flags.batch_size,
                "total_mem_gb": total_mem,
                "throughput_tok_s": sc.effective_throughput_tok_s,
                "ttft_ms": sc.first_token_latency_ms,
                "risk": sc.recompute_risk_level,
            })

        # Calculate Pareto frontier (maximize throughput, minimize total memory)
        pareto_optimal = []
        for candidate in scorecards:
            cand_mem = candidate.hbm_used_gb + candidate.host_dram_used_gb
            cand_tps = candidate.effective_throughput_tok_s
            dominated = False
            for other in scorecards:
                if other.scorecard_id == candidate.scorecard_id:
                    continue
                other_mem = other.hbm_used_gb + other.host_dram_used_gb
                other_tps = other.effective_throughput_tok_s
                if (other_mem <= cand_mem and other_tps >= cand_tps) and (other_mem < cand_mem or other_tps > cand_tps):
                    dominated = True
                    break
            if not dominated:
                pareto_optimal.append(candidate.scorecard_id)

        return {
            "count": len(scorecards),
            "best_throughput": {
                "scorecard_id": sorted_by_throughput[0].scorecard_id,
                "engine": sorted_by_throughput[0].flags.engine,
                "throughput_tok_s": sorted_by_throughput[0].effective_throughput_tok_s,
            },
            "best_memory": {
                "scorecard_id": sorted_by_memory[0].scorecard_id,
                "engine": sorted_by_memory[0].flags.engine,
                "total_mem_gb": round(sorted_by_memory[0].hbm_used_gb + sorted_by_memory[0].host_dram_used_gb, 2),
            },
            "pareto_optimal_ids": pareto_optimal,
            "matrix": matrix,
        }
