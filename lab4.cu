#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <thrust/device_ptr.h>
#include <thrust/device_vector.h>
#include <thrust/sequence.h>
#include <thrust/gather.h>
#include <thrust/extrema.h>
#include <thrust/copy.h>
#include <thrust/transform.h>

#define CSC(call)  												    \
do {															    \
	cudaError_t res = call;										    \
	if (res != cudaSuccess) {									    \
		fprintf(stderr, "ERROR in %s:%d. Message: %s\n",		    \
				__FILE__, __LINE__, cudaGetErrorString(res));	    \
		exit(0);												    \
	}															    \
} while(0)

struct comparator {
    __device__ bool operator()(double a, double b) const {
        return fabs(a) < fabs(b);
    }
};

__global__ void swap_rows(double *matrix, int col, int row, int cols) {
    int offset = blockDim.x * gridDim.x;
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    
    for (int i = idx; i < 2 * cols; i += offset) {
        double tmp = matrix[cols * i + col];
        matrix[col + cols * i] = matrix[cols * i + row];
        matrix[cols * i + row] = tmp;
    }
}

__global__ void row_div(double *matrix, int col, double d, int cols) {
    int offset = blockDim.x * gridDim.x;
    int idx = blockDim.x * blockIdx.x + threadIdx.x;

    for (int j = idx + col; j < 2 * cols; j += offset) {
        matrix[cols * j + col] /= d;
    }
}

__global__ void eliminate_forward(double *matrix, int col, int cols) {
    int offset_i = blockDim.x * gridDim.x;
    int offset_j = blockDim.y * gridDim.y;
    int id_i = blockDim.x * blockIdx.x + threadIdx.x;
    int id_j = blockDim.y * blockIdx.y + threadIdx.y;

    for (int i = id_i + col + 1; i < cols; i += offset_i) {
        for (int j = id_j + col + 1; j < 2 * cols; j += offset_j) {
            matrix[cols * j + i] -= matrix[i + cols * col] * matrix[cols * j + col];
        }
    }
}

__global__ void eliminate_backward(double *matrix, int col, int cols) {
    int offset_i = blockDim.x * gridDim.x;
    int offset_j = blockDim.y * gridDim.y;
    int id_i = blockDim.x * blockIdx.x + threadIdx.x;
    int id_j = blockDim.y * blockIdx.y + threadIdx.y;

    for (int i = id_i; i < col; i += offset_i) {
        for (int j = id_j + col + 1; j < 2 * cols; j += offset_j) {
            matrix[i + cols * j] -= matrix[i + cols * col] * matrix[cols * j + col];
        }
    }
}

int main() {
    int n;
    scanf("%d", &n);

    double *h_extanded = (double*)malloc(2 * n * n * sizeof(double));

    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            scanf("%lf", &h_extanded[i + j * n]);
        }
        for (int j = n; j < 2 * n; j++) {
            h_extanded[i + j * n] = (i == j - n) ? 1.0 : 0.0;
        }
    }

    double *d_extanded;
    CSC(cudaMalloc(&d_extanded, 2 * n * n * sizeof(double)));
    CSC(cudaMemcpy(d_extanded, h_extanded, 2 * n * n * sizeof(double), cudaMemcpyHostToDevice));

    comparator cmp;
    thrust::device_ptr<double> col_ptr;
    thrust::device_ptr<double> col_max_ptr;

    // Прямой ход метода Гаусса
    for (int i = 0; i < n; i++) {
        col_ptr = thrust::device_pointer_cast(d_extanded + i * n);
        col_max_ptr = thrust::max_element(col_ptr + i, col_ptr + n, cmp);
        int col_max = col_max_ptr - col_ptr;
        
        double max_val = *col_max_ptr;

        if (col_max != i) {
            swap_rows<<<256, 256>>>(d_extanded, i, col_max, n);
            CSC(cudaGetLastError());
            CSC(cudaDeviceSynchronize());
        }

        row_div<<<256, 256>>>(d_extanded, i, max_val, n);
        CSC(cudaGetLastError());
        CSC(cudaDeviceSynchronize());

        if (i < n - 1) {
            eliminate_forward<<<dim3(32, 32), dim3(32, 32)>>>(d_extanded, i, n);
            CSC(cudaGetLastError());
            CSC(cudaDeviceSynchronize());
        }
    }

    // Обратный ход метода Гаусса
    for (int i = n - 1; i >= 1; i--) {
        eliminate_backward<<<dim3(32, 32), dim3(32, 32)>>>(d_extanded, i, n);
        CSC(cudaGetLastError());
        CSC(cudaDeviceSynchronize());
    }

    CSC(cudaMemcpy(h_extanded, d_extanded, 2 * n * n * sizeof(double), cudaMemcpyDeviceToHost));

    // Выводим только правую часть (обратную матрицу) 
    for (int i = 0; i < n; i++) {
        for (int j = n; j < 2 * n; j++) {
            double val = h_extanded[i + n * j];
            printf("%.10e ", val);
        }
        printf("\n");
    }

    free(h_extanded);
    CSC(cudaFree(d_extanded));

    return 0;
}