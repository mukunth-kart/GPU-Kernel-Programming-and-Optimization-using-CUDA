# SmolVLM-256M Quantization & Roofline Profiling

Benchmarking, Nsight profiling (`nsys` / `ncu`), and 9-panel roofline visualization for `HuggingFaceTB/SmolVLM-256M-Instruct` (text decoder + `lm_head`, `torch.float16` + `torch.compile` + CUDA-graphed `B=1` decode) across three weight-quantization configurations:

- **`W16KV16`**: FP16 baseline
- **`W8KV16`**: `torchao` `Int8WeightOnlyConfig`
- **`W4KV16`**: GemLite `FP16 × INT4` (`A16W4_HQQ_INT`, group size `64` or `32`) on `text_model`, with FP16 `lm_head`

> **Results:** See [`readme_results.md`](readme_results.md) for the hardware baseline, summary metrics across `128–16384` sequence lengths, and key findings, along with the generated plot in [`plots/smolvlm_256m_16k_9plots.png`](plots/smolvlm_256m_16k_9plots.png) and raw CSV in [`results/roofline_results_256m.csv`](results/roofline_results_256m.csv).

## Directory Structure

```text
SmolVLM/
├── README.md
├── readme_results.md
├── plots/
│   └── smolvlm_256m_16k_9plots.png
├── results/
│   └── roofline_results_256m.csv
├── src/
│   ├── smolvlm_256m_benchmark.py      # Main sweep: TTFT/TPOT + nsys + ncu -> CSV
│   ├── profile_256m_dram_rw.py        # Per-kernel DRAM read/write breakdown -> CSV
│   ├── profile_256m_l2_hit.py         # L2 cache sector hit-rate profiler -> CSV
│   └── plot_roofline_256m.py          # Standalone 9-panel plotter from CSV -> PNG
└── traces/                            # nsys .nsys-rep / .sqlite traces
```

## Setup

### Prerequisites
- CUDA-capable NVIDIA GPU and CUDA Toolkit
- NVIDIA Nsight Systems (`nsys`) and NVIDIA Nsight Compute (`ncu`) on `PATH` (for `--profiler nsys|ncu|both`, `profile_256m_dram_rw.py`, and `profile_256m_l2_hit.py`; `ncu` may require GPU performance-counter permissions)
- Python 3.11+ with the dependencies listed in the repository root [`requirements.txt`](../requirements.txt)

### Environment Setup
Using Conda (example environment name `SmolVLM`):
```bash
conda create -n SmolVLM python=3.11 -y
conda activate SmolVLM
pip install -r requirements.txt
```

The first run will also download `HuggingFaceTB/SmolVLM-256M-Instruct` from Hugging Face if not already cached locally.

## Usage

All benchmark and profiling scripts write `.csv` outputs into `SmolVLM/results/`. Plotting is executed separately via `plot_roofline_256m.py`.

### 1. Sequence-Length Roofline & TTFT/TPOT Sweep
Run the full sweep (`W16KV16`, `W8KV16`, `W4KV16` across sequence lengths `128..16384` with `nsys` + `ncu` + TTFT/TPOT):
```bash
conda run --no-capture-output -n SmolVLM python SmolVLM/src/smolvlm_256m_benchmark.py
```

Common options:
```bash
# Fast TTFT + TPOT sweep only (no nsys/ncu required)
conda run --no-capture-output -n SmolVLM python SmolVLM/src/smolvlm_256m_benchmark.py --profiler none

# Subset of quantizations, sequence lengths, or phases
conda run --no-capture-output -n SmolVLM python SmolVLM/src/smolvlm_256m_benchmark.py \
  --quants W16KV16 W8KV16 W4KV16 \
  --seq-lens 128 512 2048 \
  --phases prefill decode
```
Outputs to `SmolVLM/results/roofline_results_256m.csv` (and `SmolVLM/traces/256m/` for `nsys` traces).

### 2. DRAM Read/Write Breakdown Profiler
Profiles `dram__bytes.sum`, `dram__bytes_read.sum`, `dram__bytes_write.sum`, and `gpu__time_duration.sum` per kernel:
```bash
conda run --no-capture-output -n SmolVLM python SmolVLM/src/profile_256m_dram_rw.py --seq-len 128
```
Writes `dram_rw_summary_256m_s<seq>.csv`, `dram_rw_grouped_256m_s<seq>.csv`, and `dram_rw_per_kernel_256m_s<seq>.csv` to `SmolVLM/results/`.

### 3. L2 Cache Sector Hit-Rate Profiler
Profiles `lts__t_sectors_lookup_hit.sum` and `lts__t_sectors_lookup_miss.sum` across `W16KV16`, `W8KV16`, and `W4KV16` (default `--seq-lens 256 512 2048`):
```bash
conda run --no-capture-output -n SmolVLM python SmolVLM/src/profile_256m_l2_hit.py
```
Writes `SmolVLM/results/l2_hit_256m.csv` and prints a summary table (overall weighted mean, median, min/max, and linear/attention/other breakdown).

### 4. Plot 9-Panel Roofline & Profiling Summary
Generate the 9-panel figure from the sweep CSV:
```bash
conda run --no-capture-output -n SmolVLM python SmolVLM/src/plot_roofline_256m.py \
  --csv SmolVLM/results/roofline_results_256m.csv \
  --out SmolVLM/plots/smolvlm_256m_16k_9plots.png
```
(Both `--csv` and `--out` default to the paths above.)

## Results

Full benchmark results, hardware peak baselines, and analysis are documented in [`readme_results.md`](readme_results.md).
