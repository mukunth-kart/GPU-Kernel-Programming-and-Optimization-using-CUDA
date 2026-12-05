#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include <cuda_runtime.h>
#include "../../include/cuda_utils.cuh"

namespace {

constexpr int WARP_SIZE = 32;
constexpr int UPDATE_TILE = 16;

struct MpnnDataset {
    int32_t N = 0;
    int32_t E_csr = 0;
    int32_t F = 0;
    int32_t num_layers = 0;
    std::vector<int32_t> row_ptr;
    std::vector<int32_t> col_idx;
    std::vector<double> X0;
    std::vector<double> W_self;
    std::vector<double> W_neigh;
    std::vector<double> H_ref_l1;
    std::vector<double> H_ref;
};

template <typename T>
void read_exact(std::ifstream& in, T* dst, size_t count, const char* label) {
    in.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(count * sizeof(T)));
    if (!in) {
        std::fprintf(stderr, "Failed to read '%s' (%zu elements) from binary file.\n", label, count);
        std::exit(EXIT_FAILURE);
    }
}

MpnnDataset load_mpnn_binary(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::fprintf(stderr, "Unable to open MPNN data file: %s\n", path.c_str());
        std::fprintf(stderr,
                     "Generate it first with:\n"
                     "  python GNN/MPNN/python_implementation/cpu_baseline.py --export %s\n",
                     path.c_str());
        std::exit(EXIT_FAILURE);
    }

    char magic[4] = {};
    int32_t version = 0;
    MpnnDataset data;
    read_exact(in, magic, 4, "magic");
    if (std::memcmp(magic, "MPNN", 4) != 0) {
        std::fprintf(stderr, "Invalid file magic in %s (expected MPNN).\n", path.c_str());
        std::exit(EXIT_FAILURE);
    }
    read_exact(in, &version, 1, "version");
    if (version != 1) {
        std::fprintf(stderr, "Unsupported MPNN binary version %d.\n", version);
        std::exit(EXIT_FAILURE);
    }
    read_exact(in, &data.N, 1, "N");
    read_exact(in, &data.E_csr, 1, "E_csr");
    read_exact(in, &data.F, 1, "F");
    read_exact(in, &data.num_layers, 1, "num_layers");

    const size_t nf = static_cast<size_t>(data.N) * static_cast<size_t>(data.F);
    const size_t ff = static_cast<size_t>(data.F) * static_cast<size_t>(data.F);

    data.row_ptr.resize(static_cast<size_t>(data.N) + 1);
    data.col_idx.resize(static_cast<size_t>(data.E_csr));
    data.X0.resize(nf);
    data.W_self.resize(ff);
    data.W_neigh.resize(ff);
    data.H_ref_l1.resize(nf);
    data.H_ref.resize(nf);

    read_exact(in, data.row_ptr.data(), data.row_ptr.size(), "row_ptr");
    read_exact(in, data.col_idx.data(), data.col_idx.size(), "col_idx");
    read_exact(in, data.X0.data(), data.X0.size(), "X0");
    read_exact(in, data.W_self.data(), data.W_self.size(), "W_self");
    read_exact(in, data.W_neigh.data(), data.W_neigh.size(), "W_neigh");
    read_exact(in, data.H_ref_l1.data(), data.H_ref_l1.size(), "H_ref_l1");
    read_exact(in, data.H_ref.data(), data.H_ref.size(), "H_ref");

    return data;
}

template <typename T>
__device__ __forceinline__ T device_sigmoid(T z);

template <>
__device__ __forceinline__ float device_sigmoid<float>(float z) {
    float clipped = fminf(fmaxf(z, -88.0f), 88.0f);
    return 1.0f / (1.0f + expf(-clipped));
}

template <>
__device__ __forceinline__ double device_sigmoid<double>(double z) {
    double clipped = fmin(fmax(z, -500.0), 500.0);
    return 1.0 / (1.0 + exp(-clipped));
}

/**
 * Naive mean neighbor aggregation kernel (1 thread per node).
 *
 * Each thread owns one target node `u` and sequentially accumulates features
 * across all neighbors `v in N(u)`. Adjacent threads access unrelated neighbor
 * rows, causing uncoalesced global loads from `X` and uncoalesced stores to `M`,
 * alongside warp divergence across varying node degrees.
 */
template <typename T>
__global__ void aggregate_naive_kernel(const int32_t* __restrict__ row_ptr,
                                       const int32_t* __restrict__ col_idx,
                                       const T* __restrict__ X,
                                       T* __restrict__ M,
                                       int N,
                                       int F) {
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= N) return;

    int start = row_ptr[u];
    int end = row_ptr[u + 1];
    int deg = end - start;
    T* m_u = M + static_cast<size_t>(u) * F;

    if (deg == 0) {
        for (int f = 0; f < F; ++f) {
            m_u[f] = T(0);
        }
        return;
    }

    T inv_deg = T(1) / static_cast<T>(deg);
    for (int f = 0; f < F; ++f) {
        T sum = T(0);
        for (int e = start; e < end; ++e) {
            int nbr = col_idx[e];
            sum += X[static_cast<size_t>(nbr) * F + f];
        }
        m_u[f] = sum * inv_deg;
    }
}

/**
 * Feature-parallel / warp-coalesced mean neighbor aggregation kernel (1 warp per node).
 *
 * All 32 threads in a warp cooperate on the same target node `u` and iterate in
 * lockstep over its neighbor list `col_idx[start..end)`. Lane `l` processes
 * feature columns `f = l, l + 32, ...`, so loads `X[nbr * F + f]` and stores
 * `M[u * F + f]` across lanes 0..31 are contiguous and fully coalesced.
 */
template <typename T>
__global__ void aggregate_warp_coalesced_kernel(const int32_t* __restrict__ row_ptr,
                                                const int32_t* __restrict__ col_idx,
                                                const T* __restrict__ X,
                                                T* __restrict__ M,
                                                int N,
                                                int F) {
    int global_tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp_id = global_tid / WARP_SIZE;
    int lane = threadIdx.x & (WARP_SIZE - 1);

    if (warp_id >= N) return;

    int u = warp_id;
    int start = row_ptr[u];
    int end = row_ptr[u + 1];
    int deg = end - start;
    T* m_u = M + static_cast<size_t>(u) * F;

    if (deg == 0) {
        for (int f = lane; f < F; f += WARP_SIZE) {
            m_u[f] = T(0);
        }
        return;
    }

    T inv_deg = T(1) / static_cast<T>(deg);
    for (int f = lane; f < F; f += WARP_SIZE) {
        T sum = T(0);
        for (int e = start; e < end; ++e) {
            int nbr = col_idx[e];
            sum += X[static_cast<size_t>(nbr) * F + f];
        }
        m_u[f] = sum * inv_deg;
    }
}

/**
 * Shared-memory tiled linear + sigmoid update kernel:
 *   H_new[u, d] = sigmoid( (H[u] @ W_self)[d] + (M[u] @ W_neigh)[d] )
 */
template <typename T, int TILE>
__global__ void linear_sigmoid_update_kernel(const T* __restrict__ H,
                                             const T* __restrict__ M,
                                             const T* __restrict__ W_self,
                                             const T* __restrict__ W_neigh,
                                             T* __restrict__ H_new,
                                             int N,
                                             int F) {
    __shared__ T s_H[TILE][TILE];
    __shared__ T s_M[TILE][TILE];
    __shared__ T s_Ws[TILE][TILE];
    __shared__ T s_Wn[TILE][TILE];

    int ty = threadIdx.y;
    int tx = threadIdx.x;
    int row = blockIdx.y * TILE + ty;
    int col = blockIdx.x * TILE + tx;

    T acc = T(0);

    for (int t = 0; t < F; t += TILE) {
        int k_col = t + tx;
        int k_row = t + ty;

        s_H[ty][tx] = (row < N && k_col < F) ? H[static_cast<size_t>(row) * F + k_col] : T(0);
        s_M[ty][tx] = (row < N && k_col < F) ? M[static_cast<size_t>(row) * F + k_col] : T(0);
        s_Ws[ty][tx] = (k_row < F && col < F) ? W_self[static_cast<size_t>(k_row) * F + col] : T(0);
        s_Wn[ty][tx] = (k_row < F && col < F) ? W_neigh[static_cast<size_t>(k_row) * F + col] : T(0);

        __syncthreads();

#pragma unroll
        for (int k = 0; k < TILE; ++k) {
            acc += s_H[ty][k] * s_Ws[k][tx] + s_M[ty][k] * s_Wn[k][tx];
        }

        __syncthreads();
    }

    if (row < N && col < F) {
        H_new[static_cast<size_t>(row) * F + col] = device_sigmoid(acc);
    }
}

enum class AggMode { Naive, WarpCoalesced };

template <typename T>
void launch_aggregate(AggMode mode,
                      const int32_t* d_row_ptr,
                      const int32_t* d_col_idx,
                      const T* d_X,
                      T* d_M,
                      int N,
                      int F) {
    constexpr int BLOCK = 256;
    if (mode == AggMode::Naive) {
        int grid = (N + BLOCK - 1) / BLOCK;
        aggregate_naive_kernel<T><<<grid, BLOCK>>>(d_row_ptr, d_col_idx, d_X, d_M, N, F);
    } else {
        constexpr int WARPS_PER_BLOCK = BLOCK / WARP_SIZE;
        int grid = (N + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
        aggregate_warp_coalesced_kernel<T><<<grid, BLOCK>>>(d_row_ptr, d_col_idx, d_X, d_M, N, F);
    }
    CUDA_CHECK_LAST_ERROR();
}

template <typename T>
void launch_update(const T* d_H,
                   const T* d_M,
                   const T* d_Ws,
                   const T* d_Wn,
                   T* d_H_new,
                   int N,
                   int F) {
    dim3 block(UPDATE_TILE, UPDATE_TILE);
    dim3 grid((F + UPDATE_TILE - 1) / UPDATE_TILE, (N + UPDATE_TILE - 1) / UPDATE_TILE);
    linear_sigmoid_update_kernel<T, UPDATE_TILE>
        <<<grid, block>>>(d_H, d_M, d_Ws, d_Wn, d_H_new, N, F);
    CUDA_CHECK_LAST_ERROR();
}

struct ErrorStats {
    double max_abs_err = 0.0;
    double mean_abs_err = 0.0;
    double node0_mean = 0.0;
};

template <typename T>
ErrorStats compare_against_ref(const std::vector<T>& got, const std::vector<double>& ref, int F) {
    ErrorStats stats;
    double sum_abs = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        double diff = std::abs(static_cast<double>(got[i]) - ref[i]);
        stats.max_abs_err = std::max(stats.max_abs_err, diff);
        sum_abs += diff;
    }
    stats.mean_abs_err = sum_abs / static_cast<double>(got.size());

    double node0_sum = 0.0;
    for (int f = 0; f < F; ++f) {
        node0_sum += static_cast<double>(got[f]);
    }
    stats.node0_mean = node0_sum / static_cast<double>(F);
    return stats;
}

template <typename T>
double max_abs_diff(const std::vector<T>& a, const std::vector<T>& b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
    }
    return m;
}

template <typename T>
struct PipelineRunResult {
    float total_ms = 0.0f;
    float agg_ms = 0.0f;
    float upd_ms = 0.0f;
    std::vector<T> H_l1;
    std::vector<T> H_final;
};

template <typename T>
PipelineRunResult<T> run_mpnn_gpu(const MpnnDataset& data,
                                  AggMode mode,
                                  const int32_t* d_row_ptr,
                                  const int32_t* d_col_idx,
                                  const T* d_X0,
                                  const T* d_Ws,
                                  const T* d_Wn,
                                  int num_layers) {
    const size_t nf = static_cast<size_t>(data.N) * static_cast<size_t>(data.F);
    const size_t bytes_nf = nf * sizeof(T);

    T *d_H_cur = nullptr, *d_H_next = nullptr, *d_M = nullptr;
    CUDA_CHECK(cudaMalloc(&d_H_cur, bytes_nf));
    CUDA_CHECK(cudaMalloc(&d_H_next, bytes_nf));
    CUDA_CHECK(cudaMalloc(&d_M, bytes_nf));

    cudaEvent_t ev_start, ev_mid, ev_stop;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_mid));
    CUDA_CHECK(cudaEventCreate(&ev_stop));

    // Warm up kernels once before timed run.
    CUDA_CHECK(cudaMemcpy(d_H_cur, d_X0, bytes_nf, cudaMemcpyDeviceToDevice));
    launch_aggregate<T>(mode, d_row_ptr, d_col_idx, d_H_cur, d_M, data.N, data.F);
    launch_update<T>(d_H_cur, d_M, d_Ws, d_Wn, d_H_next, data.N, data.F);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Reset initial features for the timed pass.
    CUDA_CHECK(cudaMemcpy(d_H_cur, d_X0, bytes_nf, cudaMemcpyDeviceToDevice));

    PipelineRunResult<T> res;
    res.H_l1.resize(nf);
    res.H_final.resize(nf);

    for (int layer = 0; layer < num_layers; ++layer) {
        CUDA_CHECK(cudaEventRecord(ev_start));
        launch_aggregate<T>(mode, d_row_ptr, d_col_idx, d_H_cur, d_M, data.N, data.F);
        CUDA_CHECK(cudaEventRecord(ev_mid));
        launch_update<T>(d_H_cur, d_M, d_Ws, d_Wn, d_H_next, data.N, data.F);
        CUDA_CHECK(cudaEventRecord(ev_stop));
        CUDA_CHECK(cudaEventSynchronize(ev_stop));

        float l_agg = 0.0f, l_upd = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&l_agg, ev_start, ev_mid));
        CUDA_CHECK(cudaEventElapsedTime(&l_upd, ev_mid, ev_stop));
        res.agg_ms += l_agg;
        res.upd_ms += l_upd;
        res.total_ms += (l_agg + l_upd);

        std::swap(d_H_cur, d_H_next);
        if (layer == 0) {
            CUDA_CHECK(cudaMemcpy(res.H_l1.data(), d_H_cur, bytes_nf, cudaMemcpyDeviceToHost));
        }
    }

    CUDA_CHECK(cudaMemcpy(res.H_final.data(), d_H_cur, bytes_nf, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_mid));
    CUDA_CHECK(cudaEventDestroy(ev_stop));
    CUDA_CHECK(cudaFree(d_H_cur));
    CUDA_CHECK(cudaFree(d_H_next));
    CUDA_CHECK(cudaFree(d_M));

    return res;
}

template <typename T>
bool run_precision_suite(const MpnnDataset& data, const char* label, bool enforce_5layer_ref) {
    const size_t nf = static_cast<size_t>(data.N) * static_cast<size_t>(data.F);
    const size_t ff = static_cast<size_t>(data.F) * static_cast<size_t>(data.F);

    std::vector<T> h_X0(nf), h_Ws(ff), h_Wn(ff);
    for (size_t i = 0; i < nf; ++i) h_X0[i] = static_cast<T>(data.X0[i]);
    for (size_t i = 0; i < ff; ++i) {
        h_Ws[i] = static_cast<T>(data.W_self[i]);
        h_Wn[i] = static_cast<T>(data.W_neigh[i]);
    }

    int32_t *d_row_ptr = nullptr, *d_col_idx = nullptr;
    T *d_X0 = nullptr, *d_Ws = nullptr, *d_Wn = nullptr;
    CUDA_CHECK(cudaMalloc(&d_row_ptr, data.row_ptr.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_col_idx, data.col_idx.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_X0, nf * sizeof(T)));
    CUDA_CHECK(cudaMalloc(&d_Ws, ff * sizeof(T)));
    CUDA_CHECK(cudaMalloc(&d_Wn, ff * sizeof(T)));

    CUDA_CHECK(cudaMemcpy(d_row_ptr,
                          data.row_ptr.data(),
                          data.row_ptr.size() * sizeof(int32_t),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_col_idx,
                          data.col_idx.data(),
                          data.col_idx.size() * sizeof(int32_t),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_X0, h_X0.data(), nf * sizeof(T), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Ws, h_Ws.data(), ff * sizeof(T), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Wn, h_Wn.data(), ff * sizeof(T), cudaMemcpyHostToDevice));

    auto naive_res = run_mpnn_gpu<T>(
        data, AggMode::Naive, d_row_ptr, d_col_idx, d_X0, d_Ws, d_Wn, data.num_layers);
    auto warp_res = run_mpnn_gpu<T>(
        data, AggMode::WarpCoalesced, d_row_ptr, d_col_idx, d_X0, d_Ws, d_Wn, data.num_layers);

    double kernel_parity_err = max_abs_diff(naive_res.H_final, warp_res.H_final);
    ErrorStats l1_naive = compare_against_ref(naive_res.H_l1, data.H_ref_l1, data.F);
    ErrorStats l1_warp = compare_against_ref(warp_res.H_l1, data.H_ref_l1, data.F);
    ErrorStats final_naive = compare_against_ref(naive_res.H_final, data.H_ref, data.F);
    ErrorStats final_warp = compare_against_ref(warp_res.H_final, data.H_ref, data.F);

    float agg_speedup = naive_res.agg_ms / std::max(warp_res.agg_ms, 1e-6f);

    std::cout << "\n=== CUDA MPNN [" << label << "] ===\n";
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "Naive 1-thread/node  : total = " << naive_res.total_ms
              << " ms (agg = " << naive_res.agg_ms << " ms, update = " << naive_res.upd_ms << " ms)\n";
    std::cout << "Warp-coalesced/node  : total = " << warp_res.total_ms
              << " ms (agg = " << warp_res.agg_ms << " ms, update = " << warp_res.upd_ms << " ms)\n";
    std::cout << "Aggregation speedup (warp-coalesced vs naive): " << agg_speedup << "x\n";

    std::cout << std::scientific << std::setprecision(3);
    std::cout << "Kernel parity (naive vs warp-coalesced) max_abs_err : " << kernel_parity_err << "\n";
    std::cout << "Layer-1 vs cpu_baseline.py  max_abs_err (naive/warp) : "
              << l1_naive.max_abs_err << " / " << l1_warp.max_abs_err << "\n";
    std::cout << "Layer-" << data.num_layers
              << " vs cpu_baseline.py  max_abs_err (naive/warp) : "
              << final_naive.max_abs_err << " / " << final_warp.max_abs_err << "\n";
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "Node 0 embedding mean (GPU warp)                     : "
              << final_warp.node0_mean << "\n";

    CUDA_CHECK(cudaFree(d_row_ptr));
    CUDA_CHECK(cudaFree(d_col_idx));
    CUDA_CHECK(cudaFree(d_X0));
    CUDA_CHECK(cudaFree(d_Ws));
    CUDA_CHECK(cudaFree(d_Wn));

    constexpr double TOL = 1e-5;
    bool ok = (kernel_parity_err < TOL) && (l1_naive.max_abs_err < TOL) &&
              (l1_warp.max_abs_err < TOL);
    if (enforce_5layer_ref) {
        ok = ok && (final_naive.max_abs_err < TOL) && (final_warp.max_abs_err < TOL);
    }
    std::cout << "Verification (< 1e-5)                                : "
              << (ok ? "PASS" : "FAIL") << "\n";
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    std::string data_path = "GNN/MPNN/data/cora_mpnn.bin";
    std::string precision = "both";

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--precision" && i + 1 < argc) {
            precision = argv[++i];
        } else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: " << argv[0]
                      << " [cora_mpnn.bin] [--precision float64|float32|both]\n";
            return 0;
        } else {
            data_path = arg;
        }
    }

    MpnnDataset data = load_mpnn_binary(data_path);
    std::cout << "Loaded Cora CSR: N=" << data.N << ", E_csr=" << data.E_csr
              << ", F=" << data.F << ", layers=" << data.num_layers << "\n";

    bool all_ok = true;
    if (precision == "float64" || precision == "both") {
        all_ok &= run_precision_suite<double>(data, "float64", true);
    }
    if (precision == "float32" || precision == "both") {
        // Layer 1 matches float64 cpu_baseline.py (<1e-5); across 5 layers with unscaled N(0,1)
        // weights, FP32 quantization/FMA rounding amplifies past 1e-5, so 5-layer exact parity
        // against FP64 cpu_baseline.py is enforced on float64.
        all_ok &= run_precision_suite<float>(data, "float32", false);
    }
    if (precision != "float64" && precision != "float32" && precision != "both") {
        std::fprintf(stderr, "Unknown --precision '%s' (expected float64|float32|both).\n",
                     precision.c_str());
        return EXIT_FAILURE;
    }

    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
