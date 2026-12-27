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
    "deepseek-v3-mla": ModelConfig(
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

# Precision bits per parameter/element
PRECISION_BITS = {
    "fp16": 16.0,
    "bf16": 16.0,
    "fp8": 8.0,
    "int4": 4.0,
    "defect_2bit": 2.13,  # Su et al. arXiv:2612.22714
    "statetier_int8": 8.0,  # Li et al. arXiv:2612.07603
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
    "single-a100-80gb": HardwareSpecs(
        name="NVIDIA A100 SXM4 80GB",
        gpu_hbm_gb=80.0,
        gpu_mem_bw_tb_s=2.039,
        host_dram_gb=512.0,
        pcie_bw_gb_s=32.0,
    ),
    "8x-h100-node": HardwareSpecs(
        name="8x H100 Node (640GB aggregate HBM)",
        gpu_hbm_gb=640.0,
        gpu_mem_bw_tb_s=26.8,
        host_dram_gb=2048.0,
        pcie_bw_gb_s=512.0,
    ),
    "edge-rtx4090": HardwareSpecs(
        name="NVIDIA RTX 4090 24GB",
        gpu_hbm_gb=24.0,
        gpu_mem_bw_tb_s=1.008,
        host_dram_gb=64.0,
        pcie_bw_gb_s=32.0,
    ),
}


class KVCacheProfiler:
    """Profiles memory requirements, concurrency limits, and latency bottlenecks for LLM serving."""

    def __init__(self, model_key: str = "llama-3-8b", hw_key: str = "single-h100-sxm"):
        if model_key not in MODELS:
            raise ValueError(f"Unknown model: {model_key}. Available: {list(MODELS.keys())}")
        if hw_key not in HARDWARE_PRESETS:
            raise ValueError(f"Unknown hardware: {hw_key}. Available: {list(HARDWARE_PRESETS.keys())}")
        self.model = MODELS[model_key]
        self.hw = HARDWARE_PRESETS[hw_key]

    def bytes_per_token(self, precision: str = "bf16") -> float:
        """Calculate bytes per token stored across all layers."""
        bits = PRECISION_BITS.get(precision, 16.0)
        bytes_per_elem = bits / 8.0
        # elements per layer per token = effective_kv_dim
        return self.model.num_layers * self.model.effective_kv_dim * bytes_per_elem

    def token_memory_mb(self, num_tokens: int, precision: str = "bf16") -> float:
        """Memory in MB for a given number of active tokens."""
        return (num_tokens * self.bytes_per_token(precision)) / (1024 * 1024)

    def max_concurrent_context(
        self,
        reserved_model_weights_gb: float,
        context_len: int,
        precision: str = "bf16",
        tier: str = "hbm",
    ) -> int:
        """Calculate maximum concurrent requests that can be sustained at context_len without OOM."""
        if tier == "hbm":
            available_bytes = max(0.0, (self.hw.gpu_hbm_gb - reserved_model_weights_gb)) * (1024**3)
        elif tier == "host":
            available_bytes = self.hw.host_dram_gb * (1024**3)
        else:
            raise ValueError(f"Unknown tier: {tier}")

        bytes_per_req = self.bytes_per_token(precision) * context_len
        if bytes_per_req <= 0:
            return 0
        return int(available_bytes // bytes_per_req)

    def simulate_agentic_trace(
        self,
        num_turns: int = 10,
        tokens_per_turn: int = 1000,
        batch_size: int = 16,
        reserved_weights_gb: float = 16.0,
        tiering_policy: str = "write_through",  # "write_through" vs "zipback_writeback"
        precision: str = "bf16",
    ) -> Dict:
        """
        Simulates multi-turn agentic history accumulation (as observed in SWE-bench / ZipBack paper).
        Evaluates when recompute regime is entered vs reuse regime.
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
            # Memory streamed per decode token across all batch requests:
            streaming_bytes = bpt * context_len * batch_size
            theoretical_kv_streaming_time_ms = (streaming_bytes / bw_bytes_sec) * 1000.0

            results.append({
                "precision": prec_key,
                "bits_per_element": bits,
                "bytes_per_token": round(bpt, 2),
                "memory_gb": round(total_mem_gb, 3),
                "compression_ratio": round(compression_ratio, 2),
                "kv_stream_time_ms": round(theoretical_kv_streaming_time_ms, 3),
            })

        return results
