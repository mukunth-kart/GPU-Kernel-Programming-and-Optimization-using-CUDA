# GPU Kernel Programming and Optimization using CUDA

A collection of CUDA C++ kernels, memory optimization experiments, and Graph Neural Network (GNN) baselines exploring GPU programming and performance optimization.

## Repository Structure

```text
.
├── GNN/
│   └── MPNN/
│       ├── MPNN_Notes.pdf
│       ├── MPNN.png
│       ├── mpnn.cu
│       └── python_implementation/
│           └── cpu_baseline.py
├── Mathematical_Functions/
│   └── Activation_Functions/
│       └── ReLU.cu
└── Simple_Kernels/
    ├── Mul_and_Scale/
    │   ├── coalesced.cu
    │   ├── multiply_scale.cu
    │   ├── non_coalesced.cu
    │   └── shared_memory.cu
    └── vec_add/
        └── vec_add.cu
```

## Modules

### 1. Simple Kernels (`Simple_Kernels/`)
Foundational CUDA kernels demonstrating thread indexing, pinned host memory (`cudaMallocHost`), CUDA event timing (`cudaEvent_t`), and memory access optimization patterns:

- **Vector Addition (`Simple_Kernels/vec_add/vec_add.cu`)**: Element-wise vector addition (`C[i] = A[i] + B[i]`) with bounds checking, pinned host memory, and kernel execution timing.
- **Multiply and Scale (`Simple_Kernels/Mul_and_Scale/`)**: Element-wise multiplication and scaling (`C[i] = A[i] * B[i] * scale`) implemented across four variants:
  - `multiply_scale.cu`: Basic CUDA kernel implementation with host-side verification.
  - `coalesced.cu`: Coalesced global memory access with `cudaEvent_t` timing.
  - `non_coalesced.cu`: Grid-stride loop variant with `cudaEvent_t` timing.
  - `shared_memory.cu`: Dynamic shared memory (`extern __shared__`) implementation with `__syncthreads()` synchronization and `cudaEvent_t` timing.

### 2. Mathematical Functions (`Mathematical_Functions/`)
- **ReLU Activation (`Mathematical_Functions/Activation_Functions/ReLU.cu`)**: Element-wise Rectified Linear Unit (`output[i] = max(input[i], 0.0)`) CUDA kernel with host-side verification.

### 3. Graph Neural Networks (`GNN/MPNN/`)
Message Passing Neural Network (MPNN) study, CPU baseline, and CUDA kernels:
- **CPU Baseline & Exporter (`GNN/MPNN/python_implementation/cpu_baseline.py`)**: A multi-layer MPNN (`GMPN`) implemented in Python using NumPy, NetworkX, and PyTorch Geometric's `Planetoid` (Cora) dataset. Performs mean neighbor feature aggregation followed by a sigmoid-activated linear update (`sigmoid(h_self @ W_self + msg @ W_neigh)`), and supports exporting CSR graph arrays, features, weights, and reference embeddings via `--export`.
- **CUDA Implementation (`GNN/MPNN/mpnn.cu`)**: Implements two mean neighbor aggregation kernels—a naive 1-thread-per-node kernel and a feature-parallel warp-coalesced kernel (1 warp per node, lanes loading contiguous feature columns `X[nbr * F + f]`)—followed by a shared-memory tiled linear + sigmoid update kernel, with numerical verification against `cpu_baseline.py`.
- **Notes & Diagrams**: `MPNN_Notes.pdf` and `MPNN.png`.

## Getting Started

### Prerequisites
- **CUDA**: NVIDIA CUDA Toolkit (`nvcc`) and a CUDA-capable GPU for `.cu` files.
- **Python**: Python 3 with `numpy`, `networkx`, and `torch_geometric` for the MPNN CPU baseline.

### Compiling and Running CUDA Kernels
Compile any `.cu` file with `nvcc` and run the resulting binary:

```bash
nvcc Simple_Kernels/vec_add/vec_add.cu -o vec_add
./vec_add
```

```bash
nvcc Simple_Kernels/Mul_and_Scale/shared_memory.cu -o shared_memory
./shared_memory
```

```bash
nvcc Mathematical_Functions/Activation_Functions/ReLU.cu -o relu
./relu
```

### Running the MPNN CPU Baseline & CUDA Kernels
```bash
python GNN/MPNN/python_implementation/cpu_baseline.py
```

Export Cora CSR graph, weights, features, and reference outputs, then compile and run the CUDA MPNN verification/benchmark:
```bash
python GNN/MPNN/python_implementation/cpu_baseline.py --export GNN/MPNN/data/cora_mpnn.bin
nvcc -O3 GNN/MPNN/mpnn.cu -o mpnn.out
./mpnn.out GNN/MPNN/data/cora_mpnn.bin
```

## Results

### MPNN on Cora (`N = 2708`, `E_csr = 10556`, `F = 1433`, `layers = 5`)
Measured on an NVIDIA GeForce RTX 3050 Laptop GPU (CC 8.6):

- **Standalone Execution (`./GNN/MPNN/mpnn.out`) vs CPU Baseline (`cpu_baseline.py`)**:
  - **CPU Baseline (`float64`)**: `18768.515 ms` (`3753.703 ms/layer`)
  - **CUDA `float64`**:
    - Naive 1-thread/node: `1850.494 ms` (`agg = 127.141 ms`, `update = 1723.353 ms`)
    - Warp-coalesced/node: `1742.649 ms` (`agg = 8.148 ms`, `update = 1734.500 ms`) — **15.603x** aggregation speedup
    - Verification vs `cpu_baseline.py`: Layer-1 `max_abs_err = 3.553e-15`, Layer-5 `max_abs_err = 4.332e-13` (`PASS`, `< 1e-5`)
  - **CUDA `float32`**:
    - Naive 1-thread/node: `354.690 ms` (`agg = 101.787 ms`, `update = 252.903 ms`)
    - Warp-coalesced/node: `291.558 ms` (`agg = 6.110 ms`, `update = 285.448 ms`) — **16.659x** aggregation speedup
    - Kernel parity (`naive` vs `warp-coalesced`): `max_abs_err = 0.000e+00`, Layer-1 vs `cpu_baseline.py`: `1.226e-06` (`PASS`)

### Nsight Compute (`ncu`) Profile
Command:
```bash
ncu --metrics dram__thoroughput.avgpct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active ./GNN/MPNN/mpnn.out
```

*(Note: `dram__thoroughput.avgpct_of_peak_sustained_elapsed` reported `n/a` in the run due to the metric name spelling; the valid Nsight Compute metric is `dram__throughput.avg.pct_of_peak_sustained_elapsed`. Values below summarize the 6 launches per aggregation variant — 1 warmup + 5 layers — and 12 launches per update kernel.)*

| Precision | Kernel | Grid × Block | SM Throughput (% Peak) | Active Warps (% Peak) | DRAM Throughput |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `float64` | `aggregate_naive_kernel<double>` | `(11, 1, 1) × (256, 1, 1)` | `7.48%–7.49%` | `7.80%–7.82%` | `n/a` |
| `float64` | `aggregate_warp_coalesced_kernel<double>` | `(339, 1, 1) × (256, 1, 1)` | `25.20%–25.50%` | `57.67%–59.04%` | `n/a` |
| `float64` | `linear_sigmoid_update_kernel<double, 16>` | `(90, 170, 1) × (16, 16, 1)` | `88.41%` | `99.79%` | `n/a` |
| `float32` | `aggregate_naive_kernel<float>` | `(11, 1, 1) × (256, 1, 1)` | `3.07%–3.10%` | `8.46%–8.49%` | `n/a` |
| `float32` | `aggregate_warp_coalesced_kernel<float>` | `(339, 1, 1) × (256, 1, 1)` | `9.01%–9.09%` | `47.19%–47.87%` | `n/a` |
| `float32` | `linear_sigmoid_update_kernel<float, 16>` | `(90, 170, 1) × (16, 16, 1)` | `98.06%–98.14%` | `99.70%–99.72%` | `n/a` |

Key takeaways from the `ncu` profile:
- Moving from 1-thread-per-node (`11` blocks) to 1-warp-per-node (`339` blocks) raised active warp occupancy from `7.80%–7.82%` to `57.67%–59.04%` (`float64`) and `8.46%–8.49%` to `47.19%–47.87%` (`float32`), and increased SM throughput from `7.48%–7.49%` to `25.20%–25.50%` (`float64`) and `3.07%–3.10%` to `9.01%–9.09%` (`float32`).
- `linear_sigmoid_update_kernel` saturates active warp occupancy (`99.70%–99.79%`) and SM throughput (`88.41%` FP64, `98.06%–98.14%` FP32).
