#include <iostream>
#include <random>
#include <cmath>
#include <cuda_runtime.h>
#include "../../include/cuda_utils.cuh"

using namespace std;

//Kernel Definition
__global__ void mult_scale(float* A, float* B, float* C, float scale, int n)
{
	int work_thread = blockDim.x*blockIdx.x + threadIdx.x;
	//Bounds Checking
	if (work_thread < n)
	{
		C[work_thread] = A[work_thread]*B[work_thread]*scale;
	}
}

int main()
{
	int n = 100000; //Size of array
	int num_threads = 64; //num_threads
	size_t size = n*sizeof(float);
	float scale = 0.1; //alpha value

	float *A, *B, *C;
	float *cuA, *cuB, *cuC;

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
	mult_scale <<<num_blocks, num_threads>>>(cuA, cuB, cuC, scale, n);
	CUDA_CHECK_LAST_ERROR();
	CUDA_CHECK(cudaDeviceSynchronize());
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
	CUDA_CHECK(cudaFreeHost(A));
	CUDA_CHECK(cudaFreeHost(B));
	CUDA_CHECK(cudaFreeHost(C));
	CUDA_CHECK(cudaFree(cuA));
	CUDA_CHECK(cudaFree(cuB));
	CUDA_CHECK(cudaFree(cuC));
}