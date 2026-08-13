#include <stdio.h>
#include <stdlib.h>
#include <math.h>

__global__ void kernel(double *arr, int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int offset = blockDim.x * gridDim.x;
    while(idx < n)
    {
        arr[idx] = fabs(arr[idx]);
        idx += offset;
    }
}

int main() {
    int n;
    scanf("%d", &n);
    double *arr = (double *)malloc(sizeof(double) * n);
    for(size_t i = 0; i < n; i++)
        scanf("%lf", &arr[i]);

    double *dev_arr;
    cudaMalloc(&dev_arr, sizeof(double) * n);
    cudaMemcpy(dev_arr, arr, sizeof(double) * n, cudaMemcpyHostToDevice);

    kernel<<<1024, 1024>>>(dev_arr, n);

    cudaMemcpy(arr, dev_arr, sizeof(double) * n, cudaMemcpyDeviceToHost);
    for(size_t i = 0; i < n; i++)
        printf("%.10lf ", arr[i]);
    printf("\n");

    cudaFree(dev_arr);
    free(arr);
    return 0;
}