#include <iostream>
#include <random>
#include <cmath>
#include <cuda_runtime.h>
#include "../../include/cuda_utils.cuh"

using namespace std;

//Kernel Definition
__global__ void mult_scale(float* A, float* B, float* C, float scale, int n)
{
    extern __shared__ float shared_mem[];
    float* a = shared_mem;
    float* b = shared_mem + blockDim.x;

    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        a[threadIdx.x] = A[idx];
        b[threadIdx.x] = B[idx];
    }
    __syncthreads();
    if (idx < n) {
        C[idx] = a[threadIdx.x] * b[threadIdx.x] * scale;
    }
}

int main()
{
	int n = 1000; //Size of array
	int num_threads = 256; //num_threads
	size_t size = n*sizeof(float);
	float scale = 0.1; //alpha value

	float *A, *B, *C;
	float *cuA, *cuB, *cuC;

	//To record time
	cudaEvent_t start, stop;
	CUDA_CHECK(cudaEventCreate(&start));
	CUDA_CHECK(cudaEventCreate(&stop));


	//Allocate Memory

	CUDA_CHECK(cudaMallocHost(&A, size));
	CUDA_CHECK(cudaMallocHost(&B, size));
	CUDA_CHECK(cudaMallocHost(&C, size));

	CUDA_CHECK(cudaMalloc(&cuA, size));
	CUDA_CHECK(cudaMalloc(&cuB, size));
	CUDA_CHECK(cudaMalloc(&cuC, size));

	//Random Generation Setup
	random_device rd;
	mt19937 gen(rd());
	uniform_real_distribution<float> dist(0.0f, 1.0f);

	//Initialize Array
	for (int i=0; i<n; ++i)
	{
		A[i] = dist(gen);
		B[i] = dist(gen);
	}

	//Copy to GPU
	CUDA_CHECK(cudaMemcpy(cuA, A, size, cudaMemcpyHostToDevice));
	CUDA_CHECK(cudaMemcpy(cuB, B, size, cudaMemcpyHostToDevice));
	CUDA_CHECK(cudaMemset(cuC, 0, size));

	//Kernel Launch
	int num_blocks  = (n+num_threads-1)/num_threads;
	size_t shared_mem_size = 2 * num_threads * sizeof(float);

	//Warm-up run (to avoid last week's mishaps)
	mult_scale<<<num_blocks, num_threads, shared_mem_size>>>(
    cuA, cuB, cuC, scale, n
	);
	CUDA_CHECK_LAST_ERROR();
	CUDA_CHECK(cudaDeviceSynchronize());

	CUDA_CHECK(cudaEventRecord(start));
	mult_scale<<<num_blocks, num_threads, shared_mem_size>>>(cuA, cuB, cuC, scale, n);
	CUDA_CHECK_LAST_ERROR();
	CUDA_CHECK(cudaEventRecord(stop));
	CUDA_CHECK(cudaEventSynchronize(stop));

	float milliseconds = 0.0f;
	CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));

	cout << "Kernel execution time: " << milliseconds << " ms" << endl;

	//Copy Back To CPU
	CUDA_CHECK(cudaMemcpy(C, cuC, size, cudaMemcpyDeviceToHost));


	//Verify
	int verify = 0;
	float epsilon = 1e-3;
	for(int i=0; i<n; ++i)
	{
		verify = verify+(fabs(C[i]-scale*A[i]*B[i])<epsilon);
	}

	cout<<"No of Correct = "<<verify<<endl;

	//Cleanup
	CUDA_CHECK(cudaEventDestroy(start));
	CUDA_CHECK(cudaEventDestroy(stop));

	CUDA_CHECK(cudaFreeHost(A));
	CUDA_CHECK(cudaFreeHost(B));
	CUDA_CHECK(cudaFreeHost(C));
	CUDA_CHECK(cudaFree(cuA));
	CUDA_CHECK(cudaFree(cuB));
	CUDA_CHECK(cudaFree(cuC));
}
