"""
Standalone script to profile L2 cache sector hit rate for SmolVLM-256M across
W16KV16, W8KV16, and W4KV16 at seq_lens 256, 512, 2048.

Computes per-kernel hit rate as:
    hit_rate = 100 * lookup_hit / (lookup_hit + lookup_miss)
and computes overall and per-category averages weighted by total lookups
(lookup_hit + lookup_miss).

Writes results to SmolVLM/results/l2_hit_256m.csv and prints a summary table.

Usage:
  conda run --no-capture-output -n SmolVLM python SmolVLM/src/profile_256m_l2_hit.py
  conda run --no-capture-output -n SmolVLM python SmolVLM/src/profile_256m_l2_hit.py --cache-control none
"""

import argparse
import csv
import io
import os
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKLOAD_SCRIPT = str(REPO_ROOT / "src" / "smolvlm_256m_benchmark.py")

HIT_METRIC = "lts__t_sectors_lookup_hit.sum"
MISS_METRIC = "lts__t_sectors_lookup_miss.sum"
METRICS = [HIT_METRIC, MISS_METRIC]

DEFAULT_QUANTS = ["W16KV16", "W8KV16", "W4KV16"]
DEFAULT_SEQ_LENS = [256, 512, 2048]
DEFAULT_PHASES = ["prefill", "decode"]


def classify_kernel(kernel_name: str) -> str:
    kl = kernel_name.lower()
    if "fmha" in kl or "flash" in kl:
        return "attn"
    if any(tok in kl for tok in ("gemm", "gemv", "gemlite", "cutlass", "mm", "internal::kernel")):
        return "linear"
    return "other"


def _weighted_pct(pairs: list) -> float:
    tot_hit = sum(h for h, _ in pairs)
    tot_all = sum(h + m for h, m in pairs)
    return (100.0 * tot_hit / tot_all) if tot_all > 0 else float("nan")


def profile_l2_hit(quant: str, seq_len: int, phase: str, warmup: int, cache_control: str) -> dict:
    cmd = [
        "ncu",
        "--profile-from-start", "off",
        "--target-processes", "application-only",
        "--cache-control", cache_control,
        "--metrics", ",".join(METRICS),
        "--csv",
        sys.executable, WORKLOAD_SCRIPT,
        "--mode", "workload",
        "--quant", quant,
        "--seq-len", str(seq_len),
        "--phase", phase,
        "--warmup", str(warmup),
        "--iters", "1",
    ]
    env = os.environ.copy()
    env.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
    res = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if res.returncode != 0:
        raise RuntimeError(f"ncu failed (exit {res.returncode}):\n{res.stderr[-800:]}\n{res.stdout[-500:]}")

    lines = res.stdout.splitlines()
    csv_start = next((i for i, ln in enumerate(lines) if ln.startswith('"ID",')), None)
    if csv_start is None:
        raise RuntimeError(f"Could not find ncu CSV header:\n{res.stdout[-800:]}")

    per_id = defaultdict(lambda: {"name": "", HIT_METRIC: 0.0, MISS_METRIC: 0.0})
    for row in csv.DictReader(io.StringIO("\n".join(lines[csv_start:]))):
        mname = row.get("Metric Name", "")
        if mname not in METRICS:
            continue
        raw = row.get("Metric Value", "").replace(",", "").strip()
        if not raw:
            continue
        rec = per_id[int(row["ID"])]
        if not rec["name"]:
            rec["name"] = row.get("Kernel Name", "")
        rec[mname] = float(raw)

    if not per_id:
        raise RuntimeError(f"No L2 lookup rows captured for {quant} s={seq_len} {phase}")

    all_pairs = []
    per_kernel_pcts = []
    by_cat = defaultdict(list)

    for kid in sorted(per_id):
        rec = per_id[kid]
        h, m = rec[HIT_METRIC], rec[MISS_METRIC]
        tot = h + m
        if tot <= 0:
            continue
        all_pairs.append((h, m))
        per_kernel_pcts.append(100.0 * h / tot)
        by_cat[classify_kernel(rec["name"])].append((h, m))

    return {
        "quant": quant,
        "seq_len": seq_len,
        "phase": phase,
        "kernels": len(per_kernel_pcts),
        "wtd_mean": _weighted_pct(all_pairs),
        "median": statistics.median(per_kernel_pcts),
        "min": min(per_kernel_pcts),
        "max": max(per_kernel_pcts),
        "linear_wtd": _weighted_pct(by_cat["linear"]),
        "attn_wtd": _weighted_pct(by_cat["attn"]),
        "other_wtd": _weighted_pct(by_cat["other"]),
    }


def main():
    parser = argparse.ArgumentParser(description="Profile SmolVLM-256M L2 sector hit rate (lookup_hit / (lookup_hit + lookup_miss))")
    parser.add_argument("--quants", nargs="+", choices=["W16KV16", "W8KV16", "W4KV16"], default=DEFAULT_QUANTS)
    parser.add_argument("--seq-lens", nargs="+", type=int, default=DEFAULT_SEQ_LENS)
    parser.add_argument("--phases", nargs="+", choices=["prefill", "decode"], default=DEFAULT_PHASES)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--cache-control", choices=["all", "none"], default="all")
    parser.add_argument("--out-csv", default=str(REPO_ROOT / "results" / "l2_hit_256m.csv"))
    args = parser.parse_args()

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    csv_fields = [
        "quant", "seq_len", "phase", "kernels",
        "wtd_mean", "median", "min", "max",
        "linear_wtd", "attn_wtd", "other_wtd",
    ]

    header = (
        f"{'Quant':<8} | {'Seq':>4} | {'Phase':<7} | {'Kernels':>7} | "
        f"{'WtdMean%':>8} | {'Med%':>7} | {'Min%':>7} | {'Max%':>7} | "
        f"{'Linear%':>7} | {'Attn%':>7} | {'Other%':>7}"
    )
    sep = "-" * len(header)
    print(f"Metric: 100 * {HIT_METRIC} / ({HIT_METRIC} + {MISS_METRIC}) | cache-control: {args.cache_control}")
    print(sep)
    print(header)
    print(sep, flush=True)

    rows = []
    for quant in args.quants:
        for seq_len in args.seq_lens:
            for phase in args.phases:
                try:
                    r = profile_l2_hit(quant, seq_len, phase, args.warmup, args.cache_control)
                    rows.append(r)
                    print(
                        f"{r['quant']:<8} | {r['seq_len']:>4} | {r['phase']:<7} | {r['kernels']:>7d} | "
                        f"{r['wtd_mean']:>7.2f}% | {r['median']:>6.2f}% | {r['min']:>6.2f}% | {r['max']:>6.2f}% | "
                        f"{r['linear_wtd']:>6.2f}% | {r['attn_wtd']:>6.2f}% | {r['other_wtd']:>6.2f}%",
                        flush=True,
                    )
                except Exception as exc:
                    print(f"{quant:<8} | {seq_len:>4} | {phase:<7} | ERROR: {exc}", flush=True)
    print(sep)

    if rows:
        with open(out_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=csv_fields)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved L2 hit rate results to {out_csv}")


if __name__ == "__main__":
    main()
