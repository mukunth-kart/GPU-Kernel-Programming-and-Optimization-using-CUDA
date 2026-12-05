"""
Profile DRAM read bytes, DRAM write bytes, and per-kernel dram__bytes.sum breakdown
for SmolVLM-256M at seq_len=128 across W16KV16, W8KV16, and W4KV16 using ncu.

Usage:
  conda run --no-capture-output -n SmolVLM python SmolVLM/src/profile_256m_dram_rw.py
"""

import argparse
import csv
import io
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKLOAD_SCRIPT = str(REPO_ROOT / "src" / "smolvlm_256m_benchmark.py")

NCU_METRICS = [
    "dram__bytes.sum",
    "dram__bytes_read.sum",
    "dram__bytes_write.sum",
    "gpu__time_duration.sum",
]
UNIT_SCALE_BYTES = {"byte": 1.0, "kbyte": 1e3, "mbyte": 1e6, "gbyte": 1e9}
UNIT_SCALE_NS = {"ns": 1.0, "us": 1e3, "ms": 1e6, "s": 1e9}


def parse_ncu_per_kernel(stdout_text: str, quant: str, phase: str, seq_len: int) -> list:
    lines = stdout_text.splitlines()
    csv_start = next((i for i, ln in enumerate(lines) if ln.startswith('"ID",')), None)
    if csv_start is None:
        raise RuntimeError(f"Could not find ncu CSV header:\n{stdout_text[-1000:]}")

    per_id = defaultdict(lambda: {
        "kernel_name": "",
        "dram__bytes.sum": 0.0,
        "dram__bytes_read.sum": 0.0,
        "dram__bytes_write.sum": 0.0,
        "gpu__time_duration.sum": 0.0,
    })

    reader = csv.DictReader(io.StringIO("\n".join(lines[csv_start:])))
    for row in reader:
        kid = row.get("ID")
        if kid is None:
            continue
        rec = per_id[int(kid)]
        if not rec["kernel_name"]:
            rec["kernel_name"] = row.get("Kernel Name", "").strip()
        mname = row.get("Metric Name", "")
        munit = row.get("Metric Unit", "").strip().lower()
        mval_str = row.get("Metric Value", "0").replace(",", "").strip()
        if mname not in NCU_METRICS or not mval_str:
            continue
        try:
            val = float(mval_str)
        except ValueError:
            continue
        if mname.startswith("dram__bytes") and munit in UNIT_SCALE_BYTES:
            val *= UNIT_SCALE_BYTES[munit]
        elif mname == "gpu__time_duration.sum" and munit in UNIT_SCALE_NS:
            val *= UNIT_SCALE_NS[munit]
        rec[mname] = val

    if not per_id:
        raise RuntimeError(f"ncu captured 0 kernels for {quant} {phase} s={seq_len}")

    rows = []
    for kid in sorted(per_id):
        r = per_id[kid]
        rows.append({
            "quant": quant,
            "seq_len": seq_len,
            "phase": phase,
            "kernel_id": kid,
            "kernel_name": r["kernel_name"],
            "dram_bytes": r["dram__bytes.sum"],
            "dram_read_bytes": r["dram__bytes_read.sum"],
            "dram_write_bytes": r["dram__bytes_write.sum"],
            "gpu_time_ns": r["gpu__time_duration.sum"],
        })
    return rows


def profile_phase(quant: str, phase: str, seq_len: int, warmup: int, cache_control: str = "all") -> list:
    cmd = [
        "ncu",
        "--profile-from-start", "off",
        "--cache-control", cache_control,
        "--metrics", ",".join(NCU_METRICS),
        "--csv",
        sys.executable, WORKLOAD_SCRIPT,
        "--mode", "workload",
        "--quant", quant,
        "--seq-len", str(seq_len),
        "--phase", phase,
        "--warmup", str(warmup),
        "--iters", "1",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ncu failed ({quant} {phase}):\n{res.stderr}\n{res.stdout[-1000:]}")
    return parse_ncu_per_kernel(res.stdout, quant, phase, seq_len)


def main():
    parser = argparse.ArgumentParser(description="Profile SmolVLM-256M DRAM read/write bytes and per-kernel counts")
    parser.add_argument("--quants", nargs="+", choices=["W16KV16", "W8KV16", "W4KV16"], default=["W16KV16", "W8KV16", "W4KV16"])
    parser.add_argument("--phases", nargs="+", choices=["prefill", "decode"], default=["prefill", "decode"])
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--cache-control", choices=["all", "none"], default="all")
    parser.add_argument("--tag", default="", help="Optional suffix for output CSV filenames")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "results"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_kernel_rows = []
    summary_rows = []

    for quant in args.quants:
        for phase in args.phases:
            print(f"\n=== Profiling {quant} | {phase} | seq_len={args.seq_len} | cache-control={args.cache_control} ===")
            krows = profile_phase(quant, phase, args.seq_len, args.warmup, cache_control=args.cache_control)
            all_kernel_rows.extend(krows)

            df_p = pd.DataFrame(krows)
            tot_b = df_p["dram_bytes"].sum()
            rd_b = df_p["dram_read_bytes"].sum()
            wr_b = df_p["dram_write_bytes"].sum()
            tot_ns = df_p["gpu_time_ns"].sum()
            summary_rows.append({
                "quant": quant,
                "seq_len": args.seq_len,
                "phase": phase,
                "kernel_count": len(df_p),
                "dram_bytes_total": tot_b,
                "dram_read_bytes": rd_b,
                "dram_write_bytes": wr_b,
                "dram_read_mb": rd_b / 1e6,
                "dram_write_mb": wr_b / 1e6,
                "dram_total_mb": tot_b / 1e6,
                "read_share_pct": (100.0 * rd_b / (rd_b + wr_b)) if (rd_b + wr_b) > 0 else 0.0,
                "write_share_pct": (100.0 * wr_b / (rd_b + wr_b)) if (rd_b + wr_b) > 0 else 0.0,
                "gpu_time_ms": tot_ns / 1e6,
            })
            print(
                f"  Kernels={len(df_p)} | Total={tot_b/1e6:.2f} MB | "
                f"Read={rd_b/1e6:.2f} MB ({100*rd_b/(rd_b+wr_b):.1f}%) | "
                f"Write={wr_b/1e6:.2f} MB ({100*wr_b/(rd_b+wr_b):.1f}%) | "
                f"Time={tot_ns/1e6:.3f} ms"
            )

    df_per_kernel = pd.DataFrame(all_kernel_rows)
    df_summary = pd.DataFrame(summary_rows)

    df_grouped = (
        df_per_kernel
        .groupby(["quant", "seq_len", "phase", "kernel_name"], as_index=False)
        .agg(
            invocations=("kernel_id", "count"),
            dram_bytes=("dram_bytes", "sum"),
            dram_read_bytes=("dram_read_bytes", "sum"),
            dram_write_bytes=("dram_write_bytes", "sum"),
            gpu_time_ns=("gpu_time_ns", "sum"),
        )
    )
    phase_totals = df_grouped.groupby(["quant", "phase"])["dram_bytes"].transform("sum")
    df_grouped["dram_pct"] = 100.0 * df_grouped["dram_bytes"] / phase_totals
    df_grouped = df_grouped.sort_values(["quant", "phase", "dram_bytes"], ascending=[True, True, False])

    suffix = f"_{args.tag}" if args.tag else ""
    per_kernel_path = out_dir / f"dram_rw_per_kernel_256m_s{args.seq_len}{suffix}.csv"
    grouped_path = out_dir / f"dram_rw_grouped_256m_s{args.seq_len}{suffix}.csv"
    summary_path = out_dir / f"dram_rw_summary_256m_s{args.seq_len}{suffix}.csv"

    df_per_kernel.to_csv(per_kernel_path, index=False)
    df_grouped.to_csv(grouped_path, index=False)
    df_summary.to_csv(summary_path, index=False)

    print(f"\nSaved:\n  {summary_path}\n  {grouped_path}\n  {per_kernel_path}")

    for (quant, phase), sub in df_grouped.groupby(["quant", "phase"], sort=False):
        print(f"\n--- Top {args.top_k} kernels by dram__bytes.sum: {quant} | {phase} ---")
        for _, r in sub.head(args.top_k).iterrows():
            print(
                f"  [{int(r['invocations']):3d}x] {r['dram_pct']:5.1f}% | "
                f"Tot={r['dram_bytes']/1e6:7.2f} MB (R={r['dram_read_bytes']/1e6:7.2f}, W={r['dram_write_bytes']/1e6:6.2f}) | "
                f"{r['kernel_name'][:95]}"
            )


if __name__ == "__main__":
    main()
