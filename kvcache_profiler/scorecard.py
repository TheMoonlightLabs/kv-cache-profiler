"""
Evaluation Scorecard & Local Serving Verification Engine.
Standardizes runtime flags across llama.cpp, vLLM, and SGLang.
Addresses r/LocalLLaMA demand (2,519 pts) for deterministic, flag-normalized scorecards.
"""

from dataclasses import dataclass, asdict
from typing import Dict, List, Optional
import hashlib
import json
import time


@dataclass
class ServingEngineFlags:
    engine: str  # "vllm", "llama.cpp", "sglang"
    context_window: int
    batch_size: int
    kv_quant: str  # "none", "fp8", "q4_0", "q8_0", "defect_2bit"
    flash_attention: bool
    tensor_parallel: int = 1
    cpu_offload_gb: float = 0.0


@dataclass
class BenchmarkScorecard:
    scorecard_id: str
    model: str
    flags: ServingEngineFlags
    hbm_used_gb: float
    host_dram_used_gb: float
    effective_throughput_tok_s: float
    first_token_latency_ms: float
    recompute_risk_level: str  # "LOW", "MODERATE", "CRITICAL"
    timestamp: float
    digest_sha256: str


class ScorecardGenerator:
    """Generates deterministic serving scorecards normalizing runtime engine configurations."""

    @staticmethod
    def generate_scorecard(
        model: str,
        flags: ServingEngineFlags,
        effective_throughput_tok_s: float,
        first_token_latency_ms: float,
    ) -> BenchmarkScorecard:
        # Memory consumption calculation based on model and flags
        base_elements = 2048 if "llama" in model.lower() else 576
        layers = 32 if "8b" in model.lower() else 80
        bits = 8.0 if flags.kv_quant == "fp8" else (4.0 if "q4" in flags.kv_quant else 16.0)
        
        bpt = layers * base_elements * (bits / 8.0)
        total_kv_gb = (bpt * flags.context_window * flags.batch_size) / (1024 ** 3)
        
        hbm_cap = 80.0  # standard H100 baseline
        hbm_used = min(total_kv_gb, hbm_cap)
        host_used = max(0.0, total_kv_gb - hbm_cap)

        recompute_risk = "LOW"
        if host_used > 64.0:
            recompute_risk = "CRITICAL"
        elif host_used > 0.0:
            recompute_risk = "MODERATE"

        raw_payload = f"{model}:{flags.engine}:{flags.context_window}:{flags.kv_quant}:{total_kv_gb:.2f}"
        digest = hashlib.sha256(raw_payload.encode()).hexdigest()
        sc_id = f"sc_{digest[:12]}"

        return BenchmarkScorecard(
            scorecard_id=sc_id,
            model=model,
            flags=flags,
            hbm_used_gb=round(hbm_used, 2),
            host_dram_used_gb=round(host_used, 2),
            effective_throughput_tok_s=round(effective_throughput_tok_s, 1),
            first_token_latency_ms=round(first_token_latency_ms, 2),
            recompute_risk_level=recompute_risk,
            timestamp=round(time.time(), 2),
            digest_sha256=digest,
        )
