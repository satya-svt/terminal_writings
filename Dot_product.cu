#include <iostream>
#include <random>
#include <chrono>
#include <omp.h>
#include <cuda.h>
//edited
using namespace std;

__global__ void dotProductKernel(double *A, double *B, double *partial, int N)
{
    extern __shared__ double sdata[];

    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int stride = blockDim.x * gridDim.x;

    double sum = 0.0;

    while (i < N)
    {
        sum += A[i] * B[i];
        i += stride;
    }

    sdata[tid] = sum;
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1)
    {
        if (tid < s)
            sdata[tid] += sdata[tid + s];
        __syncthreads();
    }

    if (tid == 0)
        partial[blockIdx.x] = sdata[0];
}

double dotProductOMP(double *A, double *B, int N)
{
    double sum = 0.0;

#pragma omp parallel for reduction(+ : sum)
    for (int i = 0; i < N; i++)
        sum += A[i] * B[i];

    return sum;
}

double dotProductCUDA(double *A, double *B, int N, float &kernelTime)
{
    double *d_A, *d_B, *d_partial;
    int threads = 256;
    int blocks = 1024;

    cudaMalloc(&d_A, N * sizeof(double));
    cudaMalloc(&d_B, N * sizeof(double));
    cudaMalloc(&d_partial, blocks * sizeof(double));

    cudaMemcpy(d_A, A, N * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, B, N * sizeof(double), cudaMemcpyHostToDevice);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);

    dotProductKernel<<<blocks, threads, threads * sizeof(double)>>>(d_A, d_B, d_partial, N);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&kernelTime, start, stop);

    double *partial = new double[blocks];
    cudaMemcpy(partial, d_partial, blocks * sizeof(double), cudaMemcpyDeviceToHost);

    double finalSum = 0.0;
    for (int i = 0; i < blocks; i++)
        finalSum += partial[i];

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_partial);

    delete[] partial;

    return finalSum;
}

int main()
{
    int N = 100000000;

    double *A = new double[N];
    double *B = new double[N];

    random_device rd;
    mt19937 gen(rd());
    uniform_real_distribution<> dis(0.0, 1.0);

    for (int i = 0; i < N; i++)
    {
        A[i] = dis(gen);
        B[i] = dis(gen);
    }

    auto t0 = chrono::high_resolution_clock::now();
    double ompResult = dotProductOMP(A, B, N);
    auto t1 = chrono::high_resolution_clock::now();

    float kernelTime;
    double cudaResult = dotProductCUDA(A, B, N, kernelTime);
    auto t2 = chrono::high_resolution_clock::now();

    chrono::duration<double> ompTime = t1 - t0;
    chrono::duration<double> cudaTime = t2 - t1;

    cout << "OMP Result: " << ompResult << endl;
    cout << "CUDA Result: " << cudaResult << endl;

    cout << "OMP Time: " << ompTime.count() << " sec" << endl;
    cout << "CUDA Total Time: " << cudaTime.count() << " sec" << endl;
    cout << "CUDA Kernel Time: " << kernelTime / 1000.0 << " sec" << endl;

    cout << "Speedup: " << ompTime.count() / cudaTime.count() << endl;

    delete[] A;
    delete[] B;

    return 0;
}
