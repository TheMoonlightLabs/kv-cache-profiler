"""
KV-Cache Memory & Serving Bottleneck Profiler
Implements analytical models and empirical simulation of KV-cache consumption,
memory hierarchy tiering (HBM -> Host DRAM -> SSD), compression strategies (FP16, FP8, INT4, DEFECT 2.13-bit, ZipBack write-back),
and throughput/latency ceilings for modern LLM architectures (Llama 3 8B/70B, DeepSeek V3/R1 MLA, Mistral, Qwen).
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional
import math


@dataclass
class ModelConfig:
    name: str
    num_layers: int
    num_heads: int  # Query heads
    num_kv_heads: int  # GQA/MQA kv heads
    hidden_size: int
    head_dim: int
    vocab_size: int = 128256
    is_mla: bool = False  # Multi-head Latent Attention (DeepSeek)
    kv_lora_rank: int = 512
    qk_rope_dim: int = 64

    @property
    def effective_kv_dim(self) -> int:
        if self.is_mla:
            return self.kv_lora_rank + self.qk_rope_dim
        return 2 * self.num_kv_heads * self.head_dim


# Standard frontier open models
MODELS: Dict[str, ModelConfig] = {
    "llama-3-8b": ModelConfig(
        name="Meta-Llama-3-8B",
        num_layers=32,
        num_heads=32,
        num_kv_heads=8,
        hidden_size=4096,
        head_dim=128,
    ),
    "llama-3-70b": ModelConfig(
        name="Meta-Llama-3-70B",
        num_layers=80,
        num_heads=64,
        num_kv_heads=8,
        hidden_size=8192,
        head_dim=128,
    ),
    "deepseek-v3": ModelConfig(
        name="DeepSeek-V3/R1 (MLA)",
        num_layers=61,
        num_heads=128,
        num_kv_heads=128,
        hidden_size=7168,
        head_dim=128,
        is_mla=True,
        kv_lora_rank=512,
        qk_rope_dim=64,
    ),
    "mistral-7b": ModelConfig(
        name="Mistral-7B-v0.3",
        num_layers=32,
        num_heads=32,
        num_kv_heads=8,
        hidden_size=4096,
        head_dim=128,
    ),
    "qwen-2.5-72b": ModelConfig(
        name="Qwen-2.5-72B",
        num_layers=80,
        num_heads=64,
        num_kv_heads=8,
        hidden_size=8192,
        head_dim=128,
    ),
}


@dataclass
class HardwareSpecs:
    name: str
    gpu_hbm_gb: float
    gpu_mem_bw_tb_s: float  # TB/sec
    host_dram_gb: float
    pcie_bw_gb_s: float  # host <-> GPU GB/sec (e.g. PCIe Gen5 x16 = 64 GB/s)
    ssd_read_bw_gb_s: float = 7.0  # NVMe


HARDWARE_PRESETS: Dict[str, HardwareSpecs] = {
    "single-h100-sxm": HardwareSpecs(
        name="NVIDIA H100 SXM5 80GB",
        gpu_hbm_gb=80.0,
        gpu_mem_bw_tb_s=3.35,
        host_dram_gb=512.0,
        pcie_bw_gb_s=64.0,
    ),
    "8x-h100-sxm": HardwareSpecs(
        name="8x NVIDIA H100 SXM5 (Node)",
        gpu_hbm_gb=640.0,
        gpu_mem_bw_tb_s=26.8,
        host_dram_gb=2048.0,
        pcie_bw_gb_s=512.0,
    ),
    "single-a100-80gb": HardwareSpecs(
        name="NVIDIA A100 SXM4 80GB",
        gpu_hbm_gb=80.0,
        gpu_mem_bw_tb_s=2.039,
        host_dram_gb=512.0,
        pcie_bw_gb_s=32.0,
    ),
    "apple-m3-max-128gb": HardwareSpecs(
        name="Apple M3 Max (Unified 128GB)",
        gpu_hbm_gb=128.0,
        gpu_mem_bw_tb_s=0.400,
        host_dram_gb=0.0,
        pcie_bw_gb_s=400.0,
    ),
}

# Precision bits per parameter/activation
PRECISION_BITS: Dict[str, float] = {
    "fp16": 16.0,
    "bf16": 16.0,
    "fp8": 8.0,
    "int4": 4.0,
    "defect-2.13bit": 2.13,  # DEFECT (Zhai et al. 2026) 2.13-bit ultra-low quantization
}


class KVCacheProfiler:
    """Analytical profiler for LLM KV cache memory and tiering latency."""

    def __init__(self, model_key: str = "llama-3-8b", hw_key: str = "single-h100-sxm"):
        if model_key not in MODELS:
            raise ValueError(f"Unknown model: {model_key}. Options: {list(MODELS.keys())}")
        if hw_key not in HARDWARE_PRESETS:
            raise ValueError(f"Unknown hardware: {hw_key}. Options: {list(HARDWARE_PRESETS.keys())}")

        self.model = MODELS[model_key]
        self.hw = HARDWARE_PRESETS[hw_key]

    def bytes_per_token(self, precision: str = "bf16") -> float:
        """Calculates bytes stored in KV cache per sequence token across all layers."""
        bits = PRECISION_BITS.get(precision, 16.0)
        bytes_per_elem = bits / 8.0
        return self.model.num_layers * self.model.effective_kv_dim * bytes_per_elem

    def token_memory_mb(self, num_tokens: int, precision: str = "bf16") -> float:
        return (self.bytes_per_token(precision) * num_tokens) / (1024**2)

    def max_concurrent_context(
        self,
        reserved_weights_gb: float = 16.0,
        precision: str = "fp8",
        max_hbm_utilization: float = 0.90,
    ) -> int:
        """Calculates theoretical maximum tokens that can fit simultaneously in HBM."""
        avail_hbm_gb = (self.hw.gpu_hbm_gb * max_hbm_utilization) - reserved_weights_gb
        if avail_hbm_gb <= 0:
            return 0
        bpt = self.bytes_per_token(precision)
        return int((avail_hbm_gb * (1024**3)) / bpt)

    def simulate_agentic_trace(
        self,
        num_turns: int = 5,
        tokens_per_turn: int = 4096,
        batch_size: int = 16,
        reserved_weights_gb: float = 16.0,
        tiering_policy: str = "zipback_writeback",  # "write_through" | "zipback_writeback"
        precision: str = "fp8",
    ) -> Dict:
        """
        Simulates multi-turn agent execution memory footprints.
        ZipBack (Moon et al. 2026) uses non-inclusive write-back eviction to host memory
        with zero-recompute GPU paging, eliminating duplicate HBM storage.
        """
        gpu_hbm_capacity_gb = max(0.0, self.hw.gpu_hbm_gb - reserved_weights_gb)
        host_capacity_gb = self.hw.host_dram_gb
        bpt = self.bytes_per_token(precision)

        turn_profiles = []
        accumulated_tokens = 0
        hbm_exhausted_at_turn = None
        recompute_events = 0

        # ZipBack (Moon et al. 2026) employs fixed-length GPU compression (1.4x-2.9x capacity gain) & non-inclusive write-back
        compression_ratio = 1.0
        if tiering_policy == "zipback_writeback":
            compression_ratio = 1.6  # typical ZipBack lossless fixed-length gain on host tier

        effective_host_capacity_gb = host_capacity_gb * compression_ratio

        for turn in range(1, num_turns + 1):
            accumulated_tokens += tokens_per_turn
            total_active_tokens = accumulated_tokens * batch_size
            total_kv_bytes = total_active_tokens * bpt
            total_kv_gb = total_kv_bytes / (1024**3)

            in_gpu_gb = min(total_kv_gb, gpu_hbm_capacity_gb)
            spill_gb = max(0.0, total_kv_gb - gpu_hbm_capacity_gb)

            if tiering_policy == "write_through":
                # In write-through, host tier is inclusive of GPU tier
                host_stored_gb = total_kv_gb
            else:
                # In write-back, only evicted/spilled tokens occupy host DRAM
                host_stored_gb = spill_gb

            is_oom = host_stored_gb > effective_host_capacity_gb
            if is_oom:
                recompute_events += 1

            if in_gpu_gb >= gpu_hbm_capacity_gb and hbm_exhausted_at_turn is None:
                hbm_exhausted_at_turn = turn

            turn_profiles.append({
                "turn": turn,
                "context_per_session": accumulated_tokens,
                "total_kv_gb": round(total_kv_gb, 3),
                "in_gpu_hbm_gb": round(in_gpu_gb, 3),
                "host_stored_gb": round(host_stored_gb, 3),
                "hbm_full": total_kv_gb > gpu_hbm_capacity_gb,
                "recomputing": is_oom,
            })

        return {
            "model": self.model.name,
            "hardware": self.hw.name,
            "policy": tiering_policy,
            "precision": precision,
            "bytes_per_token": round(bpt, 2),
            "hbm_exhausted_at_turn": hbm_exhausted_at_turn,
            "recompute_events": recompute_events,
            "turns": turn_profiles,
        }

    def evaluate_compression_pareto(self, context_len: int = 16384, batch_size: int = 32) -> List[Dict]:
        """Compares precision levels and modern algorithms (FP16, FP8, INT4, DEFECT 2.13-bit)."""
        results = []
        baseline_bpt = self.bytes_per_token("fp16")

        for prec_key, bits in PRECISION_BITS.items():
            bpt = self.bytes_per_token(prec_key)
            total_mem_gb = (bpt * context_len * batch_size) / (1024**3)
            compression_ratio = baseline_bpt / bpt
            
            # Theoretical decode bandwidth ceiling:
            # Memory bandwidth determines max tokens/sec during decode: BW / (model_weights + kv_per_token)
            bw_bytes_sec = self.hw.gpu_mem_bw_tb_s * (10**12)
            # Assuming a standard 8B model (~16GB weights in fp16, or 8GB in fp8)
            est_weight_bytes = 16.0 * (1024**3) if prec_key in ["fp16", "bf16"] else 8.0 * (1024**3)
            bytes_read_per_step = est_weight_bytes + (total_mem_gb * (1024**3))
            tokens_per_sec_bound = (bw_bytes_sec / bytes_read_per_step) * batch_size

            results.append({
                "precision": prec_key,
                "bits_per_param": bits,
                "bytes_per_token": round(bpt, 2),
                "memory_gb": round(total_mem_gb, 2),
                "compression_ratio": round(compression_ratio, 2),
                "theoretical_decode_tokens_sec": round(tokens_per_sec_bound, 1),
            })

        return results

    def batch_simulate_context_sweep(
        self,
        batch_size: int,
        context_window_steps: List[int],
        precision: str = "fp16",
    ) -> List[Dict[str, float]]:
        """Fast sweep across context windows for high-throughput Pareto and capacity planning."""
        bpt = self.bytes_per_token(precision)
        hbm_cap = self.hw.gpu_hbm_gb
        results = []
        for ctx in context_window_steps:
            total_tokens = ctx * batch_size
            total_bytes = total_tokens * bpt
            kv_gb = total_bytes / (1024**3)
            fits = kv_gb <= hbm_cap
            occupancy = min(100.0, (kv_gb / hbm_cap) * 100.0) if hbm_cap > 0 else 0.0
            results.append({
                "context_length": ctx,
                "kv_cache_gib": round(kv_gb, 4),
                "fits_in_hbm": fits,
                "hbm_occupancy_pct": round(occupancy, 2),
            })
        return results
