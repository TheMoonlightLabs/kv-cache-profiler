"""Command-line interface for the KV Cache Profiler."""

import argparse
import json
import sys
from kvcache_profiler.profiler import KVCacheProfiler, MODELS, HARDWARE_PRESETS, PRECISION_BITS


def main():
    parser = argparse.ArgumentParser(
        description="KV-Cache Memory & LLM Serving Bottleneck Profiler (CLI)"
    )
    parser.add_argument(
        "--model",
        choices=list(MODELS.keys()),
        default="llama-3-8b",
        help="Target model architecture",
    )
    parser.add_argument(
        "--hw",
        choices=list(HARDWARE_PRESETS.keys()),
        default="single-h100-sxm",
        help="Hardware accelerator configuration",
    )
    parser.add_argument(
        "--precision",
        choices=list(PRECISION_BITS.keys()),
        default="bf16",
        help="KV Cache precision representation",
    )
    parser.add_argument(
        "--context-len",
        type=int,
        default=8192,
        help="Sequence context length in tokens",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Serving batch concurrency",
    )
    parser.add_argument(
        "--reserved-weights-gb",
        type=float,
        default=16.0,
        help="GPU HBM reserved for model weights in GB",
    )
    parser.add_argument(
        "--mode",
        choices=["summary", "pareto", "agentic-trace"],
        default="summary",
        help="Analysis mode",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output raw JSON results",
    )

    args = parser.parse_args()

    profiler = KVCacheProfiler(model_key=args.model, hw_key=args.hw)

    if args.mode == "summary":
        bpt = profiler.bytes_per_token(args.precision)
        token_mb = profiler.token_memory_mb(args.context_len * args.batch_size, args.precision)
        max_hbm_concurrency = profiler.max_concurrent_context(
            reserved_model_weights_gb=args.reserved_weights_gb,
            context_len=args.context_len,
            precision=args.precision,
            tier="hbm",
        )
        max_host_concurrency = profiler.max_concurrent_context(
            reserved_model_weights_gb=args.reserved_weights_gb,
            context_len=args.context_len,
            precision=args.precision,
            tier="host",
        )

        res = {
            "model": profiler.model.name,
            "hardware": profiler.hw.name,
            "precision": args.precision,
            "bytes_per_token": round(bpt, 2),
            "total_tokens": args.context_len * args.batch_size,
            "total_kv_memory_gb": round(token_mb / 1024, 3),
            "max_concurrent_reqs_in_hbm": max_hbm_concurrency,
            "max_concurrent_reqs_in_host": max_host_concurrency,
        }
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print("==========================================================")
            print("  KV CACHE SERVING BOTTLENECK ANALYSIS")
            print("==========================================================")
            print(f"  Model:           {res['model']}")
            print(f"  Hardware:        {res['hardware']}")
            print(f"  Precision:       {res['precision']} ({PRECISION_BITS[args.precision]} bits/elem)")
            print(f"  Bytes / Token:   {res['bytes_per_token']} B")
            print(f"  Active Context:  {args.context_len} tokens x {args.batch_size} batch")
            print(f"  Total KV Memory: {res['total_kv_memory_gb']} GB")
            print(f"  Max HBM Concur:  {res['max_concurrent_reqs_in_hbm']} sessions")
            print(f"  Max Host Concur: {res['max_concurrent_reqs_in_host']} sessions")
            print("==========================================================")

    elif args.mode == "pareto":
        pareto = profiler.evaluate_compression_pareto(
            context_len=args.context_len,
            batch_size=args.batch_size,
        )
        if args.json:
            print(json.dumps(pareto, indent=2))
        else:
            print(f"--- Pareto Frontier for {profiler.model.name} @ {args.context_len} ctx x {args.batch_size} batch ---")
            print(f"{'Precision':<15} {'Bits/Elem':<10} {'B/Token':<10} {'KV Memory (GB)':<16} {'Comp. Ratio':<12} {'KV Stream Latency'}")
            for row in pareto:
                print(f"{row['precision']:<15} {row['bits_per_element']:<10.2f} {row['bytes_per_token']:<10.1f} {row['memory_gb']:<16.2f} {row['compression_ratio']:<12.2f} {row['kv_stream_time_ms']:.3f} ms")

    elif args.mode == "agentic-trace":
        trace_wt = profiler.simulate_agentic_trace(
            num_turns=8,
            tokens_per_turn=args.context_len // 4,
            batch_size=args.batch_size,
            reserved_weights_gb=args.reserved_weights_gb,
            tiering_policy="write_through",
            precision=args.precision,
        )
        trace_zb = profiler.simulate_agentic_trace(
            num_turns=8,
            tokens_per_turn=args.context_len // 4,
            batch_size=args.batch_size,
            reserved_weights_gb=args.reserved_weights_gb,
            tiering_policy="zipback_writeback",
            precision=args.precision,
        )
        if args.json:
            print(json.dumps({"write_through": trace_wt, "zipback_writeback": trace_zb}, indent=2))
        else:
            print(f"--- Multi-Turn Agentic Trace Comparison: Write-Through vs ZipBack Write-Back ---")
            print(f"Write-Through HBM Exhausted Turn: {trace_wt['hbm_exhausted_at_turn']} (Recompute events: {trace_wt['recompute_events']})")
            print(f"ZipBack Write-Back HBM Exhausted: {trace_zb['hbm_exhausted_at_turn']} (Recompute events: {trace_zb['recompute_events']})")
            print(f"{'Turn':<6} {'Ctx/Session':<12} {'Total KV (GB)':<15} {'WT Host (GB)':<15} {'ZipBack Host (GB)'}")
            for t_wt, t_zb in zip(trace_wt['turns'], trace_zb['turns']):
                print(f"{t_wt['turn']:<6} {t_wt['context_per_session']:<12} {t_wt['total_kv_gb']:<15.2f} {t_wt['host_stored_gb']:<15.2f} {t_zb['host_stored_gb']:.2f}")


if __name__ == "__main__":
    main()
