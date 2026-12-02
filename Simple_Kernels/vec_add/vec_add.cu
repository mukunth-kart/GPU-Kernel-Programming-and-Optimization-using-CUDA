#include <iostream>
#include <random>
#include <cuda_runtime.h>
#include "../../include/cuda_utils.cuh"

using namespace std;

//Kernel Definition
__global__ void vecADD(float* cuA, float* cuB, float* cuC, int n)
{
    int work_thread = blockDim.x*blockIdx.x + threadIdx.x;
    //Bounds Checking
    if (work_thread<n){
        cuC[work_thread] = cuA[work_thread] + cuB[work_thread];
    }
}

int main()
{
    float *A, *B, *C; //Pointers for CPU
    int n = 100000; /*Change to change length of arrays*/
    int num_threads = 32;
    size_t size = n*sizeof(float);

    cudaEvent_t start, stop;
    float time_elapsed;

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    
    float *cuA, *cuB, *cuC; //Pointers for GPU

    //Allocate Memory to GPU floats
    CUDA_CHECK(cudaMalloc(&cuA, size));
    CUDA_CHECK(cudaMalloc(&cuB, size));
    CUDA_CHECK(cudaMalloc(&cuC, size));

    //Allocate Memory to CPU floats
    CUDA_CHECK(cudaMallocHost(&A, size));
    CUDA_CHECK(cudaMallocHost(&B, size));
    CUDA_CHECK(cudaMallocHost(&C, size));

    //Random float generation
    random_device rd;
    mt19937 gen(rd());
    uniform_real_distribution<float> dist(0.0f, 1.0f);

    //Initializing the arrays
    for (int i=0; i<n; ++i){
        A[i] = dist(gen);
        B[i] = dist(gen);
    }

    //From CPU to GPU
    CUDA_CHECK(cudaMemcpy(cuA, A, n*sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(cuB, B, n*sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(cuC, 0, n*sizeof(float)));

    int num_blocks = (n+num_threads-1)/num_threads;
    
    CUDA_CHECK(cudaEventRecord(start, 0));
    vecADD<<<num_blocks, num_threads>>>(cuA, cuB, cuC, n); //Kernel Launch
    CUDA_CHECK_LAST_ERROR();
    
    CUDA_CHECK(cudaEventRecord(stop, 0));
    CUDA_CHECK(cudaEventSynchronize(stop));

    //Calc elapsed time
    CUDA_CHECK(cudaEventElapsedTime(&time_elapsed, start, stop));
    cout<<"Kernel execution time: "<<time_elapsed<<" ms"<<endl<<"Block Size: "<<num_threads<<endl;
    //cudaDeviceSynchronize(); //Wait for Kernel to complete
    CUDA_CHECK(cudaMemcpy(C, cuC, n*sizeof(float), cudaMemcpyDeviceToHost));

    //Verification
    int verify = 0;
    for(int i=0; i<n; ++i){
	verify = verify+(C[i] == A[i] + B[i]);
    }
    cout<<"No Of Correct = "<<verify<<endl;

    //Clean up
    CUDA_CHECK(cudaFree(cuA));
    CUDA_CHECK(cudaFree(cuB));
    CUDA_CHECK(cudaFree(cuC));
    CUDA_CHECK(cudaFreeHost(A));
    CUDA_CHECK(cudaFreeHost(B));
    CUDA_CHECK(cudaFreeHost(C));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    return 0;
}
