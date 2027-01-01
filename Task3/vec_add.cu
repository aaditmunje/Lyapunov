
#include <iostream>
#include <cuda_runtime.h>
#include <chrono>
using namespace std;

__global__ void vec_add(const float*a, const float*b, float*c, int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx<n)
        c[idx] = a[idx] + b[idx];
    
}

// the (* = pointer) they store memory addresses rather than actual decimal values

int main()
{
    const int N = 1<<20; //number of elements in each array

    const int threads = 256;
    const int blocks = (N + threads-1)/threads; //calc how many blocks we need to cover all N elements.

    float *h_a, *h_b, *h_c;

    h_a = new float[N];
    h_b = new float[N];
    h_c = new float[N];

    for (int i=0; i<N; i++)
    {
        h_a[i] = 1.0f;
        h_b[i] = 2.0f;
    }   

    float *d_a, *d_b, *d_c;

    cudaMalloc(&d_a, N* sizeof(float));
    cudaMalloc(&d_b, N* sizeof(float));
    cudaMalloc(&d_c, N* sizeof(float));

    // Now lets copy a,b from CPU->GPU

    cudaMemcpy(d_a, h_a, N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, N * sizeof(float), cudaMemcpyHostToDevice);

    //launching the CUDA kernel

    auto start = chrono::high_resolution_clock::now();

    vec_add<<<blocks, threads>>>(d_a, d_b, d_c, N);

    // cudaDeviceSynchronize(); removed for experiment 2

    auto end = chrono::high_resolution_clock::now();
    
    double launch_time =
        chrono::duration<double, milli>(end - start).count();

    cout << "Launch time: " << launch_time << " ms" << endl;

    // Now lets copy back c from GPU->CPU

    cudaMemcpy(h_c, d_c, N * sizeof(float), cudaMemcpyDeviceToHost);

    cout << "c[0] = " << h_c[0] << endl;
    cout << "c[n-1] = " << h_c[N-1] << endl;

    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);

    delete[] h_a;
    delete[] h_b;
    delete[] h_c;
}
