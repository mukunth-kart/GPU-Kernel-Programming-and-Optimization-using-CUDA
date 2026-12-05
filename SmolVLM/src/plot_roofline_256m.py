#!/usr/bin/env python3
"""Plot 9-panel SmolVLM-256M quantization roofline & profiling summary from CSV."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

SMOLVLM_ROOT = Path(__file__).resolve().parent.parent

# Hardware Roofline parameters (NVIDIA GeForce RTX 3050 Laptop GPU, torch.float16)
PEAK_TFLOPS = 10.44
PEAK_BW_GB_S = 169.12
PEAK_BW_TB_S = PEAK_BW_GB_S / 1000.0
RIDGE_AI = PEAK_TFLOPS / PEAK_BW_TB_S

QUANT_COLORS = {
    "W16KV16": "#0F62FE",
    "W8KV16":  "#E65100",
    "W4KV16":  "#00897B",
}
QUANTS = ["W16KV16", "W8KV16", "W4KV16"]
CEILING_COLOR = "#1A1A1A"
BG_COLOR = "#FFFFFF"


def format_seq_label(seq_len: int) -> str:
    return f"{seq_len // 1024}K" if seq_len >= 1024 and seq_len % 1024 == 0 else str(seq_len)


def _safe_max(series: pd.Series, default: float = 1.0) -> float:
    vals = pd.to_numeric(series, errors="coerce").dropna()
    return float(vals.max()) if not vals.empty and vals.max() > 0 else default


def plot_roofline_suite(csv_path: str, out_path: str) -> None:
    df = pd.read_csv(csv_path)
    if "ncu_dram_bytes" in df.columns:
        df["ncu_dram_gb"] = df["ncu_dram_bytes"] / 1e9

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#CCCCCC",
        "axes.linewidth": 0.9,
        "grid.color": "#E6E6E6",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
    })

    seqs = sorted(int(s) for s in df["seq_len"].unique())
    x_idx = np.arange(len(seqs))
    seq_to_idx = {s: i for i, s in enumerate(seqs)}
    seq_labels = [format_seq_label(s) for s in seqs]
    size_map = {s: 16 + i * 12 for i, s in enumerate(seqs)}
    quants = [q for q in QUANTS if q in df["quant"].unique()]

    fig, axes = plt.subplots(3, 3, figsize=(18.5, 14.5), dpi=200, facecolor=BG_COLOR)
    fig.suptitle(
        f"SmolVLM-256M — Quantization Roofline, Latency, Bandwidth & DRAM Profiling ({seq_labels[0]}–{seqs[-1]})",
        fontsize=16.5, fontweight="bold", y=0.98, color="#1A1A1A",
    )
    fig.text(
        0.5, 0.955,
        f"RTX 3050 Laptop GPU (FP16 Peak: {PEAK_TFLOPS:.2f} TFLOP/s, DRAM Peak: {PEAK_BW_GB_S:.2f} GB/s)"
        f"  |  Seq Len: {seq_labels[0]}–{seqs[-1]}",
        ha="center", fontsize=10.5, color="#555555",
    )

    # ---------------------------------------------------------
    # A1: Empirical Roofline (Log-Log)
    # ---------------------------------------------------------
    ax = axes[0, 0]
    ax.set_facecolor(BG_COLOR)
    ai_grid = np.logspace(-0.55, 2.25, 400)
    roofline_ceiling = np.minimum(PEAK_TFLOPS, ai_grid * PEAK_BW_TB_S)
    ax.plot(ai_grid, roofline_ceiling, color=CEILING_COLOR, linewidth=2.2, label="RTX 3050 Ceiling", zorder=2)
    ax.axvline(RIDGE_AI, color="#999999", linestyle="--", linewidth=0.9, alpha=0.7, zorder=1)
    ax.scatter([RIDGE_AI], [PEAK_TFLOPS], color=CEILING_COLOR, s=28, zorder=4)

    ax.text(1.5, (1.5 * PEAK_BW_TB_S) * 1.18, f"{PEAK_BW_GB_S:.2f} GB/s",
            fontsize=8, fontweight="bold", color=CEILING_COLOR, rotation=32, ha="left", va="bottom")
    ax.text(165, PEAK_TFLOPS * 1.12, f"{PEAK_TFLOPS:.2f} TFLOP/s",
            fontsize=8, fontweight="bold", color=CEILING_COLOR, ha="right", va="bottom")
    ax.text(RIDGE_AI, 0.018, f"Ridge\n({RIDGE_AI:.1f})",
            fontsize=7.5, color="#555555", ha="center", va="bottom",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="#FFFFFF", edgecolor="none", alpha=0.85))

    for quant in quants:
        if not {"arithmetic_intensity", "achieved_tflops"}.issubset(df.columns):
            continue
        sub_q = df[df["quant"] == quant]
        col = QUANT_COLORS.get(quant, "#333333")
        pref = sub_q[sub_q["phase"] == "prefill"].dropna(subset=["arithmetic_intensity", "achieved_tflops"]).sort_values("seq_len")
        dec = sub_q[sub_q["phase"] == "decode"].dropna(subset=["arithmetic_intensity", "achieved_tflops"]).sort_values("seq_len")

        if not pref.empty:
            ax.plot(pref["arithmetic_intensity"], pref["achieved_tflops"],
                    color=col, linewidth=1.8, linestyle="-", label=f"{quant} Prefill", zorder=3)
            ax.scatter(pref["arithmetic_intensity"], pref["achieved_tflops"],
                       s=[size_map[int(s)] for s in pref["seq_len"]], color=col, marker="o", zorder=4)

        if not dec.empty:
            ax.plot(dec["arithmetic_intensity"], dec["achieved_tflops"],
                    color=col, linewidth=1.5, linestyle="--", label=f"{quant} Decode", zorder=3)
            ax.scatter(dec["arithmetic_intensity"], dec["achieved_tflops"],
                       s=[size_map[int(s)] for s in dec["seq_len"]],
                       facecolors="#FFFFFF", edgecolors=col, linewidths=1.5, marker="s", zorder=4)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.28, 180)
    ax.set_ylim(0.015, 22)
    ax.xaxis.set_major_locator(ticker.LogLocator(base=10.0, numticks=10))
    ax.xaxis.set_minor_locator(ticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=12))
    ax.yaxis.set_major_locator(ticker.LogLocator(base=10.0, numticks=10))
    ax.yaxis.set_minor_locator(ticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=12))
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x:g}"))
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda y, _: f"{y:g}"))
    ax.grid(True, which="major", alpha=0.85, linewidth=0.8)
    ax.grid(True, which="minor", linestyle=":", alpha=0.45, linewidth=0.6)
    ax.set_xlabel("Arithmetic Intensity (FLOPs / Byte)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Achieved Performance (TFLOP/s)", fontsize=10, fontweight="bold")
    ax.set_title(f"A1. Roofline (marker size = seq len {seq_labels[0]}→{seq_labels[-1]})",
                 fontsize=11.5, fontweight="bold", loc="left", pad=8)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#DDDDDD", fontsize=7.2, loc="upper left")

    # ---------------------------------------------------------
    # A2: Prefill TTFT (ms, linear)
    # ---------------------------------------------------------
    ax = axes[0, 1]
    ax.set_facecolor(BG_COLOR)
    if "ttft_wall_ms" in df.columns:
        for quant in quants:
            sub = df[(df["quant"] == quant) & (df["phase"] == "prefill")].dropna(subset=["ttft_wall_ms"]).sort_values("seq_len")
            if sub.empty:
                continue
            xs = [seq_to_idx[int(s)] for s in sub["seq_len"]]
            col = QUANT_COLORS.get(quant, "#333333")
            ax.plot(xs, sub["ttft_wall_ms"], marker="o", markersize=6, linewidth=2.1, color=col, label=quant)
            val = sub["ttft_wall_ms"].iloc[-1]
            dx, dy = (0, 8) if quant == "W4KV16" else ((-16, -18) if quant == "W8KV16" else (-24, 2))
            ax.annotate(f"{val:.0f}", (xs[-1], val), textcoords="offset points",
                        xytext=(dx, dy), ha="center", fontsize=7.8, fontweight="bold", color=col)

        ttft_max = _safe_max(df[df["phase"] == "prefill"]["ttft_wall_ms"])
        ax.set_ylim(-0.04 * ttft_max, ttft_max * 1.13)

    ax.set_xticks(x_idx)
    ax.set_xticklabels(seq_labels)
    ax.grid(True, axis="y", alpha=0.8)
    ax.set_xlabel("Sequence Length", fontsize=10, fontweight="bold")
    ax.set_ylabel("TTFT Wall Latency (ms)", fontsize=10, fontweight="bold")
    ax.set_title("A2. Time to First Token (TTFT)", fontsize=11.5, fontweight="bold", loc="left", pad=8)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#DDDDDD", fontsize=8.5, loc="upper left")

    # ---------------------------------------------------------
    # A3: Decode Throughput (tokens/s)
    # ---------------------------------------------------------
    ax = axes[0, 2]
    ax.set_facecolor(BG_COLOR)
    if "decode_tok_per_s" in df.columns:
        for quant in quants:
            sub = df[(df["quant"] == quant) & (df["phase"] == "decode")].dropna(subset=["decode_tok_per_s"]).sort_values("seq_len")
            if sub.empty:
                continue
            xs = [seq_to_idx[int(s)] for s in sub["seq_len"]]
            col = QUANT_COLORS.get(quant, "#333333")
            ax.plot(xs, sub["decode_tok_per_s"], marker="s", markersize=6, linewidth=2.1, color=col, label=quant)
            val0 = sub["decode_tok_per_s"].iloc[0]
            dy0 = 8 if quant in ("W8KV16", "W4KV16") else -14
            ax.annotate(f"{val0:.0f}", (xs[0], val0), textcoords="offset points",
                        xytext=(0, dy0), ha="center", fontsize=7.8, fontweight="bold", color=col)
            if quant == "W8KV16" and len(xs) > 1:
                val_end = sub["decode_tok_per_s"].iloc[-1]
                ax.annotate(f"{val_end:.0f}", (xs[-1], val_end), textcoords="offset points",
                            xytext=(0, 8), ha="center", fontsize=7.8, fontweight="bold", color=col)

        ax.set_ylim(0, _safe_max(df[df["phase"] == "decode"]["decode_tok_per_s"]) * 1.11)

    ax.set_xticks(x_idx)
    ax.set_xticklabels(seq_labels)
    ax.grid(True, axis="y", alpha=0.8)
    ax.set_xlabel("Sequence Length", fontsize=10, fontweight="bold")
    ax.set_ylabel("Decode Throughput (tok/s)", fontsize=10, fontweight="bold")
    ax.set_title("A3. Decode Throughput (tokens/sec)", fontsize=11.5, fontweight="bold", loc="left", pad=8)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#DDDDDD", fontsize=8.5, loc="upper right")

    # ---------------------------------------------------------
    # B1: Time Per Output Token (TPOT ms)
    # ---------------------------------------------------------
    ax = axes[1, 0]
    ax.set_facecolor(BG_COLOR)
    if "tpot_wall_ms" in df.columns:
        for quant in quants:
            sub = df[(df["quant"] == quant) & (df["phase"] == "decode")].dropna(subset=["tpot_wall_ms"]).sort_values("seq_len")
            if sub.empty:
                continue
            xs = [seq_to_idx[int(s)] for s in sub["seq_len"]]
            col = QUANT_COLORS.get(quant, "#333333")
            ax.plot(xs, sub["tpot_wall_ms"], marker="s", markersize=6, linewidth=2.1, color=col, label=quant)
            if quant in ("W16KV16", "W8KV16"):
                v0, vend = sub["tpot_wall_ms"].iloc[0], sub["tpot_wall_ms"].iloc[-1]
                dy0 = 8 if quant == "W16KV16" else -14
                dx_e, dy_e = (0, 8) if quant == "W16KV16" else (-20, -12)
                ax.annotate(f"{v0:.1f}", (xs[0], v0), textcoords="offset points",
                            xytext=(0, dy0), ha="center", fontsize=7.8, fontweight="bold", color=col)
                if len(xs) > 1:
                    ax.annotate(f"{vend:.1f}", (xs[-1], vend), textcoords="offset points",
                                xytext=(dx_e, dy_e), ha="center", fontsize=7.8, fontweight="bold", color=col)

        tpot_max = _safe_max(df[df["phase"] == "decode"]["tpot_wall_ms"])
        ax.set_ylim(-0.04 * tpot_max, tpot_max * 1.13)

    ax.set_xticks(x_idx)
    ax.set_xticklabels(seq_labels)
    ax.grid(True, axis="y", alpha=0.8)
    ax.set_xlabel("Sequence Length", fontsize=10, fontweight="bold")
    ax.set_ylabel("TPOT Wall Latency (ms)", fontsize=10, fontweight="bold")
    ax.set_title("B1. Time Per Output Token (TPOT)", fontsize=11.5, fontweight="bold", loc="left", pad=8)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#DDDDDD", fontsize=8.5, loc="upper left")

    # ---------------------------------------------------------
    # B2: Prefill Achieved DRAM Bandwidth (GB/s)
    # ---------------------------------------------------------
    ax = axes[1, 1]
    ax.set_facecolor(BG_COLOR)
    if "achieved_bw_gb_s" in df.columns:
        for quant in quants:
            sub = df[(df["quant"] == quant) & (df["phase"] == "prefill")].dropna(subset=["achieved_bw_gb_s"]).sort_values("seq_len")
            if sub.empty:
                continue
            xs = [seq_to_idx[int(s)] for s in sub["seq_len"]]
            col = QUANT_COLORS.get(quant, "#333333")
            ax.plot(xs, sub["achieved_bw_gb_s"], marker="o", markersize=6, linewidth=2.1, color=col, label=quant)
            v0, vend = sub["achieved_bw_gb_s"].iloc[0], sub["achieved_bw_gb_s"].iloc[-1]
            dy0 = 8 if quant == "W8KV16" else -14
            ax.annotate(f"{v0:.1f}", (xs[0], v0), textcoords="offset points",
                        xytext=(0, dy0), ha="center", fontsize=7.6, fontweight="bold", color=col)
            if len(xs) > 1:
                dx_e, dy_e = (0, 8) if quant == "W16KV16" else ((-22, 0) if quant == "W8KV16" else (-20, -14))
                ax.annotate(f"{vend:.1f}", (xs[-1], vend), textcoords="offset points",
                            xytext=(dx_e, dy_e), ha="center", fontsize=7.6, fontweight="bold", color=col)

        bw_pre_max = _safe_max(df[df["phase"] == "prefill"]["achieved_bw_gb_s"], PEAK_BW_GB_S)
        ax.set_ylim(min(28.0, bw_pre_max * 0.5), bw_pre_max * 1.11)

    ax.set_xticks(x_idx)
    ax.set_xticklabels(seq_labels)
    ax.grid(True, axis="y", alpha=0.8)
    ax.set_xlabel("Sequence Length", fontsize=10, fontweight="bold")
    ax.set_ylabel("Achieved DRAM BW (GB/s)", fontsize=10, fontweight="bold")
    ax.set_title("B2. Prefill Achieved DRAM Bandwidth", fontsize=11.5, fontweight="bold", loc="left", pad=8)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#DDDDDD", fontsize=8.5, loc="upper left")

    # ---------------------------------------------------------
    # B3: Decode Achieved DRAM Bandwidth (GB/s)
    # ---------------------------------------------------------
    ax = axes[1, 2]
    ax.set_facecolor(BG_COLOR)
    if "achieved_bw_gb_s" in df.columns:
        for quant in quants:
            sub = df[(df["quant"] == quant) & (df["phase"] == "decode")].dropna(subset=["achieved_bw_gb_s"]).sort_values("seq_len")
            if sub.empty:
                continue
            xs = [seq_to_idx[int(s)] for s in sub["seq_len"]]
            col = QUANT_COLORS.get(quant, "#333333")
            ax.plot(xs, sub["achieved_bw_gb_s"], marker="s", markersize=6, linewidth=2.1, color=col, label=quant)
            v0, vend = sub["achieved_bw_gb_s"].iloc[0], sub["achieved_bw_gb_s"].iloc[-1]
            dy0 = 8 if quant in ("W16KV16", "W8KV16") else -14
            ax.annotate(f"{v0:.1f}", (xs[0], v0), textcoords="offset points",
                        xytext=(0, dy0), ha="center", fontsize=7.6, fontweight="bold", color=col)
            if len(xs) > 1:
                dx_e, dy_e = (0, 8) if quant == "W16KV16" else ((0, -14) if quant == "W8KV16" else (-18, 0))
                ax.annotate(f"{vend:.1f}", (xs[-1], vend), textcoords="offset points",
                            xytext=(dx_e, dy_e), ha="center", fontsize=7.6, fontweight="bold", color=col)

        bw_dec_max = _safe_max(df[df["phase"] == "decode"]["achieved_bw_gb_s"], PEAK_BW_GB_S)
        ax.set_ylim(min(48.0, bw_dec_max * 0.5), bw_dec_max * 1.11)

    ax.set_xticks(x_idx)
    ax.set_xticklabels(seq_labels)
    ax.grid(True, axis="y", alpha=0.8)
    ax.set_xlabel("Sequence Length", fontsize=10, fontweight="bold")
    ax.set_ylabel("Achieved DRAM BW (GB/s)", fontsize=10, fontweight="bold")
    ax.set_title("B3. Decode Achieved DRAM Bandwidth", fontsize=11.5, fontweight="bold", loc="left", pad=8)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#DDDDDD", fontsize=8.5, loc="upper right")

    # ---------------------------------------------------------
    # C1: Peak VRAM (MB)
    # ---------------------------------------------------------
    ax = axes[2, 0]
    ax.set_facecolor(BG_COLOR)
    if "peak_vram_mb" in df.columns:
        for quant in quants:
            sub = df[(df["quant"] == quant) & (df["phase"] == "prefill")].dropna(subset=["peak_vram_mb"]).sort_values("seq_len")
            if sub.empty:
                continue
            xs = [seq_to_idx[int(s)] for s in sub["seq_len"]]
            col = QUANT_COLORS.get(quant, "#333333")
            ax.plot(xs, sub["peak_vram_mb"], marker="o", markersize=6, linewidth=2.1, color=col, label=quant)
            v0, vend = sub["peak_vram_mb"].iloc[0], sub["peak_vram_mb"].iloc[-1]
            dx0, dy0 = (0, 8) if quant == "W16KV16" else ((22, 2) if quant == "W8KV16" else (0, -14))
            ax.annotate(f"{v0:.0f}", (xs[0], v0), textcoords="offset points",
                        xytext=(dx0, dy0), ha="center", fontsize=7.8, fontweight="bold", color=col)
            if len(xs) > 1:
                dxe, dye = (0, 8) if quant == "W16KV16" else ((-24, 0) if quant == "W8KV16" else (0, -15))
                ax.annotate(f"{vend:.0f}", (xs[-1], vend), textcoords="offset points",
                            xytext=(dxe, dye), ha="center", fontsize=7.8, fontweight="bold", color=col)

        vram_max = _safe_max(df[df["phase"] == "prefill"]["peak_vram_mb"])
        ax.set_ylim(min(100.0, vram_max * 0.5), vram_max * 1.11)

    ax.set_xticks(x_idx)
    ax.set_xticklabels(seq_labels)
    ax.grid(True, axis="y", alpha=0.8)
    ax.set_xlabel("Sequence Length", fontsize=10, fontweight="bold")
    ax.set_ylabel("Peak VRAM (MB)", fontsize=10, fontweight="bold")
    ax.set_title("C1. Peak VRAM Usage (Prefill)", fontsize=11.5, fontweight="bold", loc="left", pad=8)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#DDDDDD", fontsize=8.5, loc="upper left")

    # ---------------------------------------------------------
    # C2: Prefill DRAM Bytes (GB)
    # ---------------------------------------------------------
    ax = axes[2, 1]
    ax.set_facecolor(BG_COLOR)
    w = 0.26
    if "ncu_dram_gb" in df.columns:
        for i, quant in enumerate(quants):
            sub = df[(df["quant"] == quant) & (df["phase"] == "prefill")].dropna(subset=["ncu_dram_gb"]).sort_values("seq_len")
            if sub.empty:
                continue
            xs = np.array([seq_to_idx[int(s)] for s in sub["seq_len"]])
            bars = ax.bar(xs + (i - 1) * w, sub["ncu_dram_gb"], w, color=QUANT_COLORS.get(quant, "#333333"),
                          label=quant, alpha=0.92)
            for idx_b, b in enumerate(bars):
                if idx_b >= max(0, len(bars) - 3):
                    h = b.get_height()
                    ax.annotate(f"{h:.0f}", (b.get_x() + b.get_width() / 2, h),
                                textcoords="offset points", xytext=(0, 3), ha="center",
                                fontsize=6.8, fontweight="bold", color="#222222")

        ax.set_ylim(0, _safe_max(df[df["phase"] == "prefill"]["ncu_dram_gb"]) * 1.13)

    ax.set_xticks(x_idx)
    ax.set_xticklabels(seq_labels)
    ax.grid(True, axis="y", alpha=0.8)
    ax.set_xlabel("Sequence Length", fontsize=10, fontweight="bold")
    ax.set_ylabel("DRAM Traffic (GB)", fontsize=10, fontweight="bold")
    ax.set_title("C2. Prefill DRAM Traffic (GB)", fontsize=11.5, fontweight="bold", loc="left", pad=8)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#DDDDDD", fontsize=8.5, loc="upper left")

    # ---------------------------------------------------------
    # C3: Decode DRAM Bytes (GB)
    # ---------------------------------------------------------
    ax = axes[2, 2]
    ax.set_facecolor(BG_COLOR)
    if "ncu_dram_gb" in df.columns:
        for i, quant in enumerate(quants):
            sub = df[(df["quant"] == quant) & (df["phase"] == "decode")].dropna(subset=["ncu_dram_gb"]).sort_values("seq_len")
            if sub.empty:
                continue
            xs = np.array([seq_to_idx[int(s)] for s in sub["seq_len"]])
            bars = ax.bar(xs + (i - 1) * w, sub["ncu_dram_gb"], w, color=QUANT_COLORS.get(quant, "#333333"),
                          label=quant, alpha=0.92)
            for idx_b, b in enumerate(bars):
                if idx_b == 0 or idx_b >= max(0, len(bars) - 3):
                    h = b.get_height()
                    ax.annotate(f"{h:.2f}", (b.get_x() + b.get_width() / 2, h),
                                textcoords="offset points", xytext=(0, 8 if quant == "W8KV16" else 2),
                                ha="center", fontsize=6.0, fontweight="bold", color="#222222")

        ax.set_ylim(0, _safe_max(df[df["phase"] == "decode"]["ncu_dram_gb"]) * 1.15)

    ax.set_xticks(x_idx)
    ax.set_xticklabels(seq_labels)
    ax.grid(True, axis="y", alpha=0.8)
    ax.set_xlabel("Sequence Length", fontsize=10, fontweight="bold")
    ax.set_ylabel("DRAM Traffic (GB)", fontsize=10, fontweight="bold")
    ax.set_title("C3. Decode DRAM Traffic (GB)", fontsize=11.5, fontweight="bold", loc="left", pad=8)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#DDDDDD", fontsize=8.5, loc="upper left")

    for ax in axes.flat:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout(rect=[0.01, 0.01, 0.99, 0.94])
    plt.savefig(out_file, dpi=200)
    plt.close(fig)
    print(f"Saved: {out_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot 9-panel SmolVLM-256M roofline & profiling summary.")
    parser.add_argument(
        "--csv",
        default=str(SMOLVLM_ROOT / "results" / "roofline_results_256m.csv"),
        help="Path to input CSV file",
    )
    parser.add_argument(
        "--out",
        default=str(SMOLVLM_ROOT / "plots" / "smolvlm_256m_16k_9plots.png"),
        help="Path to output PNG file",
    )
    args = parser.parse_args()
    plot_roofline_suite(args.csv, args.out)