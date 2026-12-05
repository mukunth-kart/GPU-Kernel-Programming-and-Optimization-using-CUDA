## SmolVLM-256M Quantization & Roofline Profiling (`W16KV16` vs. `W8KV16` vs. `W4KV16`)

### Hardware Baseline
- **GPU:** NVIDIA GeForce RTX 3050 Laptop GPU (`torch.float16`)
- **Empirical GEMM Peak:** `10.44 TFLOP/s`
- **Empirical DRAM Bandwidth Peak:** `169.12 GB/s` (`0.169 TB/s`)
- **Ridge Point:** `61.7 FLOPs/Byte`
- **Sequence Lengths Profiled:** `128, 256, 512, 1024, 2048, 4096, 8192, 16384` (32 decode tokens per run)

---

### Summary Table (Key Sequence Lengths)

| Config | Seq Len | Prefill TTFT (ms) | Prefill TFLOP/s | Decode (tok/s) | Decode TPOT (ms) | Peak VRAM (MB) | Prefill DRAM (GB) | Decode DRAM (GB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **W16KV16** | 128 | 8.74 | 3.80 | 267.5 | 3.74 | 342.0 | 0.54 | 0.38 |
| **W16KV16** | 2048 | 123.18 | 5.83 | 105.8 | 9.45 | 408.8 | 8.55 | 0.69 |
| **W16KV16** | 16384 | 2728.97 | 4.34 | 21.8 | 45.91 | 1399.6 | 384.76 | 3.78 |
| **W8KV16** | 128 | 9.68 | 3.04 | **465.6** | **2.15** | 238.3 | 0.78 | 0.22 |
| **W8KV16** | 2048 | **86.71** | 5.80 | **147.3** | **6.79** | 301.0 | 8.75 | 0.53 |
| **W8KV16** | 16384 | **2676.59** | 4.36 | **22.2** | **45.13** | **1237.1** | **376.19** | 3.61 |
| **W4KV16** | 128 | 20.99 | 3.18 | 387.0 | 2.58 | **188.4** | **0.36** | **0.17** |
| **W4KV16** | 2048 | 98.65 | 5.18 | 138.2 | 7.23 | **252.4** | 9.26 | **0.49** |
| **W4KV16** | 16384 | 2883.12 | 4.19 | 21.9 | 45.67 | 1246.8 | 394.64 | **3.57** |

---

### Key Findings

- **Roofline Regime Shift:** Prefill starts near or above the `61.7 FLOPs/Byte` ridge point (`51.8–107.4 FLOPs/Byte` across `256–2048`), reaching `5.80–5.83 TFLOP/s` (`~56%` of FP16 GEMM peak). At `8K–16K`, quadratic attention/KV-cache DRAM traffic surges (`76.7–394.6 GB`), pulling arithmetic intensity back down to `32.3–33.9 FLOPs/Byte` and pushing achieved DRAM bandwidth to `128.6–131.1 GB/s`. Decode stays strictly memory-bound (`0.37–1.67 FLOPs/Byte`).
- **Decode Throughput (`W8KV16` Leads Through `8K`):** Weight quantization delivers large decode gains at short-to-medium contexts—`W8KV16` reaches `465.6 tok/s` (`2.15 ms` TPOT, **1.74×** `W16KV16`) at `128` and `84.4 tok/s` vs. `65.8 tok/s` at `4K`. By `16K`, all three converge (`21.8–22.2 tok/s`) because `FP16` KV-cache reads dominate weight reads.
- **Prefill Latency (TTFT):** `W16KV16` is fastest at `128` (`8.74 ms`), while `W8KV16` and `W4KV16` overtake it from `1K–8K` (`230.4 ms` and `262.9 ms` vs. `348.9 ms` at `4K`; `734.9 ms` and `813.9 ms` vs. `1177.4 ms` at `8K`).
- **VRAM & DRAM Traffic:** `W4KV16` minimizes peak VRAM from `128` through `8K` (`188.4–577.7 MB` vs. `342.0–730.3 MB` for `W16KV16`), with `W8KV16` edging ahead at `16K` (`1237.1 MB` vs. `1399.6 MB`). Weight quantization cuts decode DRAM traffic by `42–55%` at `128` (`0.17–0.22 GB` vs. `0.38 GB`), narrowing to `4.5–5.6%` at `16K` (`3.57–3.61 GB` vs. `3.78 GB`), underscoring why KV-cache quantization/compression is required for long-context decode.
- **Prefill Shift to Memory-Bound:** As observed in the plots, prefill gradually becomes memory-bound as the sequence length increases; this is explained by the `1 MB` L2 cache size, which is not enough to contain the activations of SmolVLM-256M, thus leading to cache thrashing. To analyze this, we measured the `l2_hit` rate using [`src/profile_256m_l2_hit.py`](src/profile_256m_l2_hit.py), where we observed that the `l2_hit` rate increases till `512` and then decreases.

---

### Challenges Faced

- `W8KV16` using `bitsandbytes` fell to an unoptimized kernel and so `torchao` was picked to do the quantization instead.
- `W4KV16` also was being run by an unoptimized kernel even with `torchao`, thus to ensure an apples-to-apples comparison, Marlin (a highly optimized `W4KV16` kernel) was tried. Marlin gave exceptional performance on prefill, but decode fell short. DRAM traffic, however, was cut in line with expectations. On further analysis of `nsys` traces, it was clear that the kernel was slower on `B=1` decode; on a short skim of the paper, we came to know that Marlin is more optimized for `B=4-16` batch sizes and so we shifted to `gemlite` kernel for `W4KV16`.
- At first, we calculated arithmetic ops directly from `ncu`, however due to the inaccuracy involved with it we opted to calculate the FLOPs arithmetically, with DRAM traffic obtained from `ncu`.

---

### Reproducing the Plots
```bash
python3 plot_roofline_256m.py --csv roofline_results_256m.csv --out smolvlm_256m_16k_9plots.png
```
