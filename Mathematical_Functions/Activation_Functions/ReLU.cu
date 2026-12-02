#include <iostream>
#include <random>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include "../../include/cuda_utils.cuh"
using namespace std;

//Kernel Definition
__global__ void relu(float* input, float* output, int vectorlength)
{
	int work_thread = blockDim.x*blockIdx.x + threadIdx.x;

	if (work_thread<vectorlength)
	{
		output[work_thread] = fmaxf(input[work_thread], 0.0f);
	}
}

int main(){
	int n = 1000;//Length of array
	int num_threads = 256;
	size_t size = n*sizeof(float);

	float *A,*B;
	float *cuA,*cuB;

	//Allocate Memory
	CUDA_CHECK(cudaMallocHost(&A, size));
	CUDA_CHECK(cudaMallocHost(&B, size));

	CUDA_CHECK(cudaMalloc(&cuA, size));
	CUDA_CHECK(cudaMalloc(&cuB, size));

	//Random Generator Setup
	random_device rd;
	mt19937 gen(rd());
	uniform_real_distribution<float> dist(-2.0f, 2.0f);

	//Initialize Array
	for(int i=0; i<n; ++i)
	{
		A[i] = dist(gen);
	}

	//From CPU to GPU
	CUDA_CHECK(cudaMemcpy(cuA, A, size, cudaMemcpyHostToDevice));
	CUDA_CHECK(cudaMemset(cuB, 0, size));

	//Kernel Launch
	int num_blocks  = (n+num_threads-1)/num_threads;
	relu<<<num_blocks, num_threads>>>(cuA, cuB, n);
	CUDA_CHECK_LAST_ERROR();

	//Copy back to CPU
	CUDA_CHECK(cudaMemcpy(B, cuB, size, cudaMemcpyDeviceToHost));

	//Verify
	int verify = 0;
	for (int i=0; i<n; ++i)
	{
		verify = verify + (B[i]==max(0.0f, A[i])); 
	}
	cout<<"No of correct: "<<verify<<endl;

	//Free Up Memory
	CUDA_CHECK(cudaFreeHost(A));
	CUDA_CHECK(cudaFreeHost(B));
	CUDA_CHECK(cudaFree(cuA));
	CUDA_CHECK(cudaFree(cuB));

}