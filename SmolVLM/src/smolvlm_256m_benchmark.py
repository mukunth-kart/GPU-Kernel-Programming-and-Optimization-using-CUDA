"""
Dedicated SmolVLM-256M sequence-length sweep benchmark:
  - Fixed to HuggingFaceTB/SmolVLM-256M-Instruct (text decoder + lm_head only; ViT kept off GPU)
  - All configurations in torch.float16 + torch.compile + CUDA-Graphed B=1 decode:
      * W16KV16 : FP16 baseline
      * W8KV16  : torchao Int8WeightOnlyConfig
      * W4KV16  : GemLite FP16xINT4 (A16W4_HQQ_INT) on text_model, FP16 lm_head
  - Analytical algorithmic FLOPs + ncu (DRAM bytes & GPU duration) + nsys (wall & GPU kernel time)
  - Unprofiled TTFT (Time To First Token) and autoregressive TPOT (Time Per Output Token) + tok/s
  - Exports CSV results to SmolVLM/results/ for separate plotting via plot_roofline_256m.py

Usage:
  # Full 256M sweep across default seq_lens [128, 256, 512, 1024, 2048, 4096, 8192, 16384]:
  conda run --no-capture-output -n SmolVLM python SmolVLM/src/smolvlm_256m_benchmark.py

  # Fast TTFT + TPOT only sweep (no nsys/ncu):
  conda run --no-capture-output -n SmolVLM python SmolVLM/src/smolvlm_256m_benchmark.py --profiler none
"""

import argparse
import csv
import gc
import io
import json
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import nvtx
import pandas as pd
import torch
import gemlite
from gemlite.helper import A16W4_HQQ_INT
from torchao.quantization import Int8WeightOnlyConfig, quantize_
from transformers import AutoConfig, AutoModelForImageTextToText, StaticCache


SMOLVLM_ROOT = Path(__file__).resolve().parent.parent

MODEL_SIZE = "256M"
MODEL_ID = "HuggingFaceTB/SmolVLM-256M-Instruct"
DEVICE = "cuda"
DTYPE = torch.float16

DEFAULT_QUANTS = ["W16KV16", "W8KV16", "W4KV16"]
DEFAULT_SEQ_LENS = [128, 256, 512, 1024, 2048, 4096, 8192, 16384]
DEFAULT_PHASES = ["prefill", "decode"]

NCU_METRICS = [
    "dram__bytes.sum",
    "gpu__time_duration.sum",
    "sm__ops_path_tensor_src_fp16_dst_fp16.sum",
    "sm__ops_path_tensor_src_fp16_dst_fp32.sum",
]
UNIT_SCALE_BYTES = {"byte": 1.0, "kbyte": 1e3, "mbyte": 1e6, "gbyte": 1e9}
UNIT_SCALE_NS = {"ns": 1.0, "us": 1e3, "ms": 1e6, "s": 1e9}

def _quantize_linear_gemlite_w4(linear: torch.nn.Linear, proc: A16W4_HQQ_INT, group_size: int) -> gemlite.GemLiteLinear:
    """Quantize a single FP16 nn.Linear layer to 4-bit asymmetric group-wise GemLiteLinear."""
    out_f, in_f = linear.out_features, linear.in_features
    if in_f % group_size != 0:
        raise ValueError(f"in_features={in_f} must be divisible by group_size={group_size}")
    w_grp = linear.weight.data.reshape(out_f, in_f // group_size, group_size).float()
    w_min = w_grp.amin(dim=-1, keepdim=True)
    w_max = w_grp.amax(dim=-1, keepdim=True)
    scales = ((w_max - w_min).clamp(min=1e-5) / 15.0).to(DTYPE)
    zeros = torch.round(-w_min / scales.float()).clamp(0, 15).to(DTYPE)
    w_q = torch.round(w_grp / scales.float() + zeros.float()).clamp(0, 15).to(torch.uint8).reshape(out_f, in_f)
    bias = linear.bias.data.clone() if linear.bias is not None else None
    gl_layer = proc.from_weights(w_q, scales.squeeze(-1), zeros.squeeze(-1), bias=bias)
    del w_grp, w_min, w_max, scales, zeros, w_q
    return gl_layer


def _patch_gemlite_w4(module: torch.nn.Module, proc: A16W4_HQQ_INT, group_size: int) -> None:
    for name, child in list(module.named_children()):
        if isinstance(child, torch.nn.Linear):
            setattr(module, name, _quantize_linear_gemlite_w4(child, proc, group_size))
        else:
            _patch_gemlite_w4(child, proc, group_size)


def load_256m_compiled(quant: str, group_size: int, compile_mode: str):
    if quant not in ("W16KV16", "W8KV16", "W4KV16"):
        raise ValueError(f"Unsupported quant config: {quant}")

    model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, dtype=DTYPE).eval()

    # Keep unused ViT & connector off GPU VRAM for sequence-length KV-cache scaling study
    del model.model.vision_model
    del model.model.connector
    gc.collect()

    if quant == "W16KV16":
        model.model.text_model.to(DEVICE)
    elif quant == "W8KV16":
        model.model.text_model.to(DEVICE)
        quantize_(model.model.text_model, Int8WeightOnlyConfig())
    elif quant == "W4KV16":
        if group_size not in (32, 64):
            raise ValueError(f"W4KV16 group_size must be 32 or 64 for hidden_size=576, got {group_size}")
        model.model.text_model.to(DEVICE)
        proc = A16W4_HQQ_INT(device=DEVICE, dtype=DTYPE)
        _patch_gemlite_w4(model.model.text_model, proc, group_size)

    # Keep lm_head in FP16 across all configs for an apples-to-apples comparison
    model.lm_head.to(DEVICE)
    gc.collect()
    torch.cuda.empty_cache()

    if quant != "W16KV16":
        q_cnt, tot_cnt = _count_quantized_linears(model.model.text_model)
        if tot_cnt == 0 or q_cnt != tot_cnt:
            raise RuntimeError(
                f"Expected all {tot_cnt} text_model Linear layers quantized for {quant}, got {q_cnt}/{tot_cnt}"
            )

    model.model.text_model = torch.compile(model.model.text_model, mode=compile_mode)
    model.lm_head = torch.compile(model.lm_head, mode=compile_mode)
    return model

def _count_quantized_linears(module: torch.nn.Module) -> Tuple[int, int]:
    total, quantized = 0, 0
    for mod in module.modules():
        if isinstance(mod, gemlite.GemLiteLinear):
            total += 1
            quantized += 1
        elif isinstance(mod, torch.nn.Linear):
            total += 1
            if type(mod.weight) is not torch.nn.Parameter:
                quantized += 1
    return quantized, total

def compute_256m_algorithmic_flops(seq_len: int, phase: str) -> float:
    """Analytical FLOPs (2 * MACs) for SmolVLM-256M text decoder + logits_to_keep=1 lm_head."""
    tc = AutoConfig.from_pretrained(MODEL_ID).text_config
    m_tok = seq_len if phase == "prefill" else 1
    d_t = getattr(tc, "head_dim", tc.hidden_size // tc.num_attention_heads)

    lin_per_layer = 2 * m_tok * (
        2 * tc.hidden_size * (tc.num_attention_heads * d_t)
        + 2 * tc.hidden_size * (tc.num_key_value_heads * d_t)
        + 3 * tc.hidden_size * tc.intermediate_size
    )
    if phase == "prefill":
        attn_per_layer = 2 * tc.num_attention_heads * (seq_len * seq_len) * d_t
    else:
        attn_per_layer = 4 * tc.num_attention_heads * seq_len * d_t

    lm_head_flops = 2 * tc.hidden_size * tc.vocab_size
    return float(tc.num_hidden_layers * (lin_per_layer + attn_per_layer) + lm_head_flops)


def aligned_cache_len(seq_len: int, extra_tokens: int = 2, align: int = 128) -> int:
    """Round cache length up to a multiple of 128 for Tensor Core / FMHA alignment."""
    return ((seq_len + extra_tokens + align - 1) // align) * align


@torch.inference_mode()
def reset_cache(cache: StaticCache, seq_len: int) -> None:
    for layer in cache.layers:
        layer.cumulative_length.fill_(seq_len)


@torch.inference_mode()
def step_text_decode(model, input_ids: torch.Tensor, cache: StaticCache, cache_position: torch.Tensor):
    out = model.model.text_model(
        input_ids=input_ids,
        past_key_values=cache,
        cache_position=cache_position,
        use_cache=True,
    )
    return model.lm_head(out.last_hidden_state[:, -1:]).argmax(dim=-1)


class DecodeCUDAGraphRunner:
    """Captures and replays B=1 decode with fixed static GPU input/position buffers."""

    def __init__(self, model, cache: StaticCache, init_pos: int, warmup_iters: int = 3):
        self.cache = cache
        self.static_input_ids = torch.full((1, 1), 100, device=DEVICE, dtype=torch.long)
        self.static_cache_pos = torch.tensor([init_pos], device=DEVICE, dtype=torch.long)

        # Warmup on a side stream before capture (required by PyTorch CUDAGraph)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(warmup_iters):
                reset_cache(self.cache, init_pos)
                _ = step_text_decode(model, self.static_input_ids, self.cache, self.static_cache_pos)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()

        reset_cache(self.cache, init_pos)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.static_next_token = step_text_decode(
                model, self.static_input_ids, self.cache, self.static_cache_pos
            )
        torch.cuda.synchronize()

    @torch.inference_mode()
    def step(self, token_ids: torch.Tensor, pos: int) -> torch.Tensor:
        self.static_input_ids.copy_(token_ids)
        self.static_cache_pos.fill_(pos)
        self.graph.replay()
        return self.static_next_token

def run_workload(args):
    """Single-step prefill and CUDA-Graphed B=1 decode for nsys / ncu profiling."""
    domain = nvtx.get_domain("roofline")
    model = load_256m_compiled(args.quant, args.group_size, args.compile_mode)

    vocab_size = model.config.text_config.vocab_size
    seq_len = args.seq_len
    input_ids = torch.randint(100, min(vocab_size, 32000), (1, seq_len), device=DEVICE, dtype=torch.long)
    cache = StaticCache(config=model.config.text_config, max_cache_len=aligned_cache_len(seq_len, 4))
    pre_pos = torch.arange(seq_len, device=DEVICE, dtype=torch.long)

    # Warmup prefill first so StaticCache allocates its internal KV buffers on GPU
    n_warm = max(2, args.warmup)
    next_token = torch.full((1, 1), 100, device=DEVICE, dtype=torch.long)
    for _ in range(n_warm):
        reset_cache(cache, 0)
        next_token = step_text_decode(model, input_ids, cache, pre_pos)
    torch.cuda.synchronize()

    decode_runner = None
    if args.phase in ("decode", "both"):
        decode_runner = DecodeCUDAGraphRunner(model, cache, init_pos=seq_len, warmup_iters=max(3, n_warm))

    # Reset peak VRAM after packing, compilation, and graph capture
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    if args.phase in ("prefill", "both"):
        reset_cache(cache, 0)
    elif args.phase == "decode":
        reset_cache(cache, seq_len)
    torch.cuda.synchronize()

    torch.cuda.cudart().cudaProfilerStart()

    if args.phase in ("prefill", "both"):
        domain.push_range(message="prefill", color="green")
        for it in range(args.iters):
            if it > 0:
                reset_cache(cache, 0)
            next_token = step_text_decode(model, input_ids, cache, pre_pos)
        torch.cuda.synchronize()
        domain.pop_range()

    if args.phase in ("decode", "both"):
        domain.push_range(message="decode_b1", color="blue")
        for it in range(args.iters):
            if it > 0 or args.phase == "both":
                reset_cache(cache, seq_len)
            _ = decode_runner.step(next_token, seq_len)
        torch.cuda.synchronize()
        domain.pop_range()

    torch.cuda.cudart().cudaProfilerStop()
    print(f"__META__:{json.dumps({'peak_vram_mb': torch.cuda.max_memory_allocated() / 1e6})}")


def run_ttft_tpot(args):
    """Unprofiled end-to-end TTFT (prefill) + CUDA-Graphed autoregressive TPOT."""
    model = load_256m_compiled(args.quant, args.group_size, args.compile_mode)

    vocab_size = model.config.text_config.vocab_size
    seq_len = args.seq_len
    dec_tokens = args.decode_tokens
    input_ids = torch.randint(100, min(vocab_size, 32000), (1, seq_len), device=DEVICE, dtype=torch.long)
    cache = StaticCache(
        config=model.config.text_config,
        max_cache_len=aligned_cache_len(seq_len, dec_tokens + 4),
    )
    pre_pos = torch.arange(seq_len, device=DEVICE, dtype=torch.long)

    # Warmup prefill so StaticCache allocates GPU KV buffers, then capture decode CUDA Graph
    for _ in range(max(2, args.warmup)):
        reset_cache(cache, 0)
        _ = step_text_decode(model, input_ids, cache, pre_pos)
    torch.cuda.synchronize()

    decode_runner = DecodeCUDAGraphRunner(model, cache, init_pos=seq_len, warmup_iters=max(3, args.warmup))

    # Warmup full autoregressive loop with graph replay
    for _ in range(max(2, args.warmup)):
        reset_cache(cache, 0)
        tok = step_text_decode(model, input_ids, cache, pre_pos)
        for s in range(dec_tokens):
            tok = decode_runner.step(tok, seq_len + s)
    torch.cuda.synchronize()

    # Reset peak VRAM before timed trials
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    ttft_wall_ms, ttft_cuda_ms = [], []
    tpot_wall_ms, tpot_cuda_ms = [], []

    for _ in range(args.ttft_iters):
        reset_cache(cache, 0)
        torch.cuda.synchronize()

        ev_pre_start = torch.cuda.Event(enable_timing=True)
        ev_pre_end = torch.cuda.Event(enable_timing=True)
        ev_dec_start = torch.cuda.Event(enable_timing=True)
        ev_dec_end = torch.cuda.Event(enable_timing=True)

        t0 = time.perf_counter()
        ev_pre_start.record()
        tok = step_text_decode(model, input_ids, cache, pre_pos)
        ev_pre_end.record()
        torch.cuda.synchronize()
        t1 = time.perf_counter()

        ev_dec_start.record()
        for s in range(dec_tokens):
            tok = decode_runner.step(tok, seq_len + s)
        ev_dec_end.record()
        torch.cuda.synchronize()
        t2 = time.perf_counter()

        ttft_wall_ms.append((t1 - t0) * 1e3)
        ttft_cuda_ms.append(ev_pre_start.elapsed_time(ev_pre_end))
        tpot_wall_ms.append(((t2 - t1) * 1e3) / dec_tokens)
        tpot_cuda_ms.append(ev_dec_start.elapsed_time(ev_dec_end) / dec_tokens)

    mean = lambda xs: sum(xs) / len(xs)
    avg_tpot_wall = mean(tpot_wall_ms)
    res = {
        "ttft_wall_ms": mean(ttft_wall_ms),
        "ttft_cuda_ms": mean(ttft_cuda_ms),
        "tpot_wall_ms": avg_tpot_wall,
        "tpot_cuda_ms": mean(tpot_cuda_ms),
        "decode_tok_per_s": (1000.0 / avg_tpot_wall) if avg_tpot_wall > 0 else 0.0,
        "decode_tokens": dec_tokens,
        "peak_vram_mb": torch.cuda.max_memory_allocated() / 1e6,
    }
    print(f"__TTFT_TPOT__:{json.dumps(res)}")

def _extract_json_line(stdout_text: str, prefix: str) -> dict:
    for line in reversed(stdout_text.splitlines()):
        if line.startswith(prefix):
            return json.loads(line[len(prefix) :])
    return {}


def measure_ttft_tpot_subproc(args, quant: str, seq_len: int) -> dict:
    cmd = [
        sys.executable, __file__,
        "--mode", "ttft_tpot",
        "--quant", quant,
        "--seq-len", str(seq_len),
        "--group-size", str(args.group_size),
        "--compile-mode", args.compile_mode,
        "--warmup", str(args.warmup),
        "--decode-tokens", str(args.decode_tokens),
        "--ttft-iters", str(args.ttft_iters),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ttft_tpot failed (exit {res.returncode}):\n{res.stderr}\n{res.stdout[-1000:]}")
    data = _extract_json_line(res.stdout, "__TTFT_TPOT__:")
    if not data:
        raise RuntimeError(f"Missing __TTFT_TPOT__ output:\n{res.stdout[-1000:]}")
    return data


def run_nsys_config(args, quant: str, seq_len: int, trace_dir: Path) -> Tuple[dict, dict]:
    prefix = trace_dir / f"256M_{quant}_s{seq_len}"
    phase_arg = args.phases[0] if len(args.phases) == 1 else "both"
    cmd = [
        "nsys", "profile",
        "-t", "cuda,nvtx",
        "--nvtx-domain-include=roofline",
        "--capture-range=cudaProfilerApi",
        "--force-overwrite=true",
        "--export=sqlite",
        "-o", str(prefix),
        sys.executable, __file__,
        "--mode", "workload",
        "--quant", quant,
        "--seq-len", str(seq_len),
        "--group-size", str(args.group_size),
        "--compile-mode", args.compile_mode,
        "--phase", phase_arg,
        "--warmup", str(args.warmup),
        "--iters", str(args.nsys_iters),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    rep_path = Path(f"{prefix}.nsys-rep")
    sqlite_path = Path(f"{prefix}.sqlite")
    if proc.returncode not in (0, 143) or not rep_path.exists():
        raise RuntimeError(f"nsys failed (exit {proc.returncode}):\n{proc.stderr}\n{proc.stdout[-1000:]}")

    meta = _extract_json_line(proc.stdout, "__META__:")
    if not sqlite_path.exists():
        subprocess.run(
            ["nsys", "stats", "--report", "nvtx_sum", "--format", "csv", "--force-export=true", str(rep_path)],
            capture_output=True, text=True, check=True,
        )

    timings: Dict[str, Dict[str, float]] = {}
    conn = sqlite3.connect(str(sqlite_path))
    try:
        cur = conn.cursor()
        nvtx_rows = cur.execute(
            """
            SELECT n.start, n.end, s.value
            FROM NVTX_EVENTS n
            LEFT JOIN StringIds s ON n.textId = s.id
            WHERE s.value IN ('prefill', 'decode_b1') AND n.end IS NOT NULL
            """
        ).fetchall()
        for st, en, name in nvtx_rows:
            phase_key = "prefill" if name == "prefill" else "decode"
            wall_ms = (en - st) / 1e6 / args.nsys_iters
            k_sum_ns = cur.execute(
                "SELECT COALESCE(SUM(end - start), 0) FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start >= ? AND end <= ?",
                (st, en),
            ).fetchone()[0]
            timings[phase_key] = {
                "nsys_wall_latency_ms": wall_ms,
                "nsys_gpu_kernel_ms": k_sum_ns / 1e6 / args.nsys_iters,
            }
    finally:
        conn.close()
    return timings, meta


def parse_ncu_csv(stdout_text: str) -> Tuple[dict, dict]:
    meta = _extract_json_line(stdout_text, "__META__:")
    lines = stdout_text.splitlines()
    csv_start = next((i for i, ln in enumerate(lines) if ln.startswith('"ID",')), None)
    if csv_start is None:
        raise RuntimeError(f"Could not find ncu CSV header:\n{stdout_text[-1000:]}")

    totals = {m: 0.0 for m in NCU_METRICS}
    seen_kernels = set()
    reader = csv.DictReader(io.StringIO("\n".join(lines[csv_start:])))
    for row in reader:
        kid = row.get("ID")
        if kid is not None:
            seen_kernels.add(kid)
        mname = row.get("Metric Name", "")
        munit = row.get("Metric Unit", "").strip().lower()
        mval_str = row.get("Metric Value", "0").replace(",", "").strip()
        if mname not in totals or not mval_str:
            continue
        try:
            val = float(mval_str)
        except ValueError:
            continue
        if mname == "dram__bytes.sum" and munit in UNIT_SCALE_BYTES:
            val *= UNIT_SCALE_BYTES[munit]
        elif mname == "gpu__time_duration.sum" and munit in UNIT_SCALE_NS:
            val *= UNIT_SCALE_NS[munit]
        totals[mname] += val

    if not seen_kernels:
        raise RuntimeError("ncu captured 0 kernels inside cudaProfilerStart/Stop range.")

    hw_tensor_ops = (
        totals["sm__ops_path_tensor_src_fp16_dst_fp16.sum"]
        + totals["sm__ops_path_tensor_src_fp16_dst_fp32.sum"]
    )
    return {
        "ncu_kernel_count": len(seen_kernels),
        "ncu_dram_bytes": totals["dram__bytes.sum"],
        "ncu_gpu_time_ns": totals["gpu__time_duration.sum"],
        "ncu_hw_tensor_ops": hw_tensor_ops,
    }, meta


def run_ncu_phase(args, quant: str, seq_len: int, phase: str) -> Tuple[dict, dict]:
    cmd = [
        "ncu",
        "--profile-from-start", "off",
        "--metrics", ",".join(NCU_METRICS),
        "--cache-control", "none",
        "--csv",
        sys.executable, __file__,
        "--mode", "workload",
        "--quant", quant,
        "--seq-len", str(seq_len),
        "--group-size", str(args.group_size),
        "--compile-mode", args.compile_mode,
        "--phase", phase,
        "--warmup", str(args.warmup),
        "--iters", "1",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ncu failed (exit {res.returncode}):\n{res.stderr}\n{res.stdout[-1000:]}")
    return parse_ncu_csv(res.stdout)


def run_sweep(args):
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    trace_dir = Path(args.trace_dir)
    trace_dir.mkdir(parents=True, exist_ok=True)

    rows = pd.read_csv(out_csv).to_dict("records") if out_csv.exists() else []

    def upsert_row(key_dict, update_dict):
        for r in rows:
            if all(r.get(k) == v for k, v in key_dict.items()):
                r.update(update_dict)
                return
        rows.append({**key_dict, **update_dict})

    for quant in args.quants:
        for seq_len in args.seq_lens:
            print(f"\n=== [256M | {quant} | seq_len={seq_len}] ===")

            if not args.skip_ttft_tpot:
                print(f"  Measuring TTFT & TPOT ({args.decode_tokens} decode tokens)...")
                try:
                    tt = measure_ttft_tpot_subproc(args, quant, seq_len)
                    if "prefill" in args.phases:
                        upsert_row(
                            {"model": MODEL_SIZE, "quant": quant, "seq_len": seq_len, "phase": "prefill"},
                            {
                                "ttft_wall_ms": tt["ttft_wall_ms"],
                                "ttft_cuda_ms": tt["ttft_cuda_ms"],
                                "peak_vram_mb": tt["peak_vram_mb"],
                            },
                        )
                    if "decode" in args.phases:
                        upsert_row(
                            {"model": MODEL_SIZE, "quant": quant, "seq_len": seq_len, "phase": "decode"},
                            {
                                "tpot_wall_ms": tt["tpot_wall_ms"],
                                "tpot_cuda_ms": tt["tpot_cuda_ms"],
                                "decode_tok_per_s": tt["decode_tok_per_s"],
                                "decode_tokens": tt["decode_tokens"],
                                "peak_vram_mb": tt["peak_vram_mb"],
                            },
                        )
                    print(
                        f"    TTFT={tt['ttft_wall_ms']:.2f} ms (CUDA {tt['ttft_cuda_ms']:.2f} ms) | "
                        f"TPOT={tt['tpot_wall_ms']:.2f} ms/tok (CUDA {tt['tpot_cuda_ms']:.2f} ms/tok, "
                        f"{tt['decode_tok_per_s']:.1f} tok/s)"
                    )
                    pd.DataFrame(rows).to_csv(out_csv, index=False)
                except Exception as exc:
                    print(f"  [ERROR] TTFT/TPOT failed for {quant} s={seq_len}: {exc}")

            if args.profiler in ("nsys", "both"):
                print("  Running nsys...")
                try:
                    nsys_timings, meta = run_nsys_config(args, quant, seq_len, trace_dir)
                    for phase in args.phases:
                        if phase in nsys_timings:
                            upsert_row(
                                {"model": MODEL_SIZE, "quant": quant, "seq_len": seq_len, "phase": phase},
                                {**nsys_timings[phase], **meta},
                            )
                            t = nsys_timings[phase]
                            print(
                                f"    nsys {phase}: wall={t['nsys_wall_latency_ms']:.3f} ms, "
                                f"gpu_kern={t['nsys_gpu_kernel_ms']:.3f} ms"
                            )
                    pd.DataFrame(rows).to_csv(out_csv, index=False)
                except Exception as exc:
                    print(f"  [ERROR] nsys failed for {quant} s={seq_len}: {exc}")

            if args.profiler in ("ncu", "both"):
                for phase in args.phases:
                    print(f"  Running ncu ({phase})...")
                    try:
                        ncu_raw, meta = run_ncu_phase(args, quant, seq_len, phase)
                        algo_flops = compute_256m_algorithmic_flops(seq_len, phase)
                        dram = ncu_raw["ncu_dram_bytes"]
                        t_ns = ncu_raw["ncu_gpu_time_ns"]
                        ai = (algo_flops / dram) if dram > 0 else 0.0
                        tflops = (algo_flops / (t_ns * 1e3)) if t_ns > 0 else 0.0
                        bw_tb = (dram / (t_ns * 1e3)) if t_ns > 0 else 0.0
                        roof = {
                            "algorithmic_flops": algo_flops,
                            "arithmetic_intensity": ai,
                            "achieved_tflops": tflops,
                            "achieved_bw_tb_s": bw_tb,
                            "achieved_bw_gb_s": bw_tb * 1e3,
                        }
                        upsert_row(
                            {"model": MODEL_SIZE, "quant": quant, "seq_len": seq_len, "phase": phase},
                            {**ncu_raw, **roof, **meta},
                        )
                        print(
                            f"    ncu {phase}: AI={ai:.2f} FLOPs/B, Perf={tflops:.3f} TFLOPS, "
                            f"BW={bw_tb * 1e3:.2f} GB/s, DRAM={dram / 1e6:.1f} MB"
                        )
                        pd.DataFrame(rows).to_csv(out_csv, index=False)
                    except Exception as exc:
                        print(f"  [ERROR] ncu ({phase}) failed for {quant} s={seq_len}: {exc}")

    df_final = pd.DataFrame(rows)
    if df_final.empty:
        print("\nNo benchmark rows collected.")
        return

    df_final.to_csv(out_csv, index=False)
    print(f"\nSaved all 256M results to {out_csv}")


def main():
    parser = argparse.ArgumentParser(description="SmolVLM-256M sequence-length roofline + TTFT/TPOT benchmark")
    parser.add_argument("--mode", choices=["sweep", "workload", "ttft_tpot"], default="sweep")
    parser.add_argument("--profiler", choices=["both", "nsys", "ncu", "none"], default="both")
    parser.add_argument("--quants", nargs="+", choices=["W16KV16", "W8KV16", "W4KV16"], default=DEFAULT_QUANTS)
    parser.add_argument("--seq-lens", nargs="+", type=int, default=DEFAULT_SEQ_LENS)
    parser.add_argument("--phases", nargs="+", choices=["prefill", "decode"], default=DEFAULT_PHASES)
    parser.add_argument("--group-size", type=int, default=64, choices=[32, 64], help="GemLite W4 group size (must divide 576)")
    parser.add_argument("--compile-mode", choices=["default", "max-autotune-no-cudagraphs"], default="default")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--nsys-iters", type=int, default=5)
    parser.add_argument("--decode-tokens", type=int, default=32, help="Autoregressive decode steps for TPOT")
    parser.add_argument("--ttft-iters", type=int, default=5, help="Timed trials averaged for TTFT & TPOT")
    parser.add_argument("--skip-ttft-tpot", action="store_true")
    parser.add_argument("--out-csv", default=str(SMOLVLM_ROOT / "results" / "roofline_results_256m.csv"))
    parser.add_argument("--trace-dir", default=str(SMOLVLM_ROOT / "traces" / "256m"))
    # Single-run args
    parser.add_argument("--quant", choices=["W16KV16", "W8KV16", "W4KV16"], default="W4KV16")
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--phase", choices=["prefill", "decode", "both"], default="both")
    parser.add_argument("--iters", type=int, default=5)
    args = parser.parse_args()

    if args.mode == "workload":
        run_workload(args)
    elif args.mode == "ttft_tpot":
        run_ttft_tpot(args)
    else:
        run_sweep(args)


if __name__ == "__main__":
    main()
