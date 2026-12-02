# GPU Kernel Programming and Optimization using CUDA

A collection of CUDA C++ kernels, memory optimization experiments, and Graph Neural Network (GNN) baselines exploring GPU programming and performance optimization.

## Repository Structure

```text
.
├── GNN/
│   └── MPNN/
│       ├── MPNN_Notes.pdf
│       ├── MPNN.png
│       └── python_implementation/
│           └── cpu_baseline.py
├── Mathematical_Functions/
│   └── Activation_Functions/
│       └── ReLU.cu
└── Simple_Kernels/
    ├── Mul_and_Scale/
    │   ├── coaelesced.cu
    │   ├── multiply_scale.cu
    │   ├── non_coaelesced.cu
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
  - `coaelesced.cu`: Coalesced global memory access with `cudaEvent_t` timing.
  - `non_coaelesced.cu`: Grid-stride loop variant with `cudaEvent_t` timing.
  - `shared_memory.cu`: Dynamic shared memory (`extern __shared__`) implementation with `__syncthreads()` synchronization and `cudaEvent_t` timing.

### 2. Mathematical Functions (`Mathematical_Functions/`)
- **ReLU Activation (`Mathematical_Functions/Activation_Functions/ReLU.cu`)**: Element-wise Rectified Linear Unit (`output[i] = max(input[i], 0.0)`) CUDA kernel with host-side verification.

### 3. Graph Neural Networks (`GNN/MPNN/`)
Message Passing Neural Network (MPNN) study and baseline implementation:
- **CPU Baseline (`GNN/MPNN/python_implementation/cpu_baseline.py`)**: A multi-layer MPNN (`GMPN`) implemented in Python using NumPy, NetworkX, and PyTorch Geometric's `Planetoid` (Cora) dataset. Performs mean neighbor feature aggregation followed by a sigmoid-activated linear update (`sigmoid(h_self @ W_self + msg @ W_neigh)`).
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

### Running the MPNN CPU Baseline
```bash
python GNN/MPNN/python_implementation/cpu_baseline.py
```
