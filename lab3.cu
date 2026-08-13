#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>

#define CSC(call)                                                   \
do {                                                                \
    cudaError_t res = call;                                         \
    if (res != cudaSuccess) {                                       \
        fprintf(stderr, "ERROR in %s:%d. Message: %s\n",            \
                __FILE__, __LINE__, cudaGetErrorString(res));       \
        exit(0);                                                    \
    }                                                               \
} while(0)

__constant__ float averages[32 * 3]; 

__global__ void kernel(uchar4 *data, int w, int h, int nc) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int offset = gridDim.x * blockDim.x;
    
    while (idx < w * h) {
        uchar4 pixel = data[idx];
        float min_distance = FLT_MAX;
        int best_class = 0;
        
        for (int i = 0; i < nc; i++) {
            float dr = pixel.x - averages[i * 3];
            float dg = pixel.y - averages[i * 3 + 1];
            float db = pixel.z - averages[i * 3 + 2];
            float distance = dr * dr + dg * dg + db * db; 
            
            if (distance < min_distance) {
                min_distance = distance;
                best_class = i;
            } else if (distance == min_distance && i < best_class) {
                best_class = i;
            }
        }
        
        pixel.w = (unsigned char)best_class; 
        data[idx] = pixel;
        idx += offset;
    }
}

int main() {
    char input_file[256];
    char output_file[256];
    
    scanf("%255s", input_file);
    scanf("%255s", output_file);
    
    FILE *fp = fopen(input_file, "rb");
    if (!fp) {
        fprintf(stderr, "Error: Cannot open input file\n");
        return 1;
    }
    
    int w, h;
    fread(&w, sizeof(int), 1, fp);
    fread(&h, sizeof(int), 1, fp);
    uchar4 *data = (uchar4 *)malloc(sizeof(uchar4) * w * h);
    fread(data, sizeof(uchar4), w * h, fp);
    fclose(fp);
    
    uchar4 *dev_data;
    CSC(cudaMalloc(&dev_data, sizeof(uchar4) * w * h));
    CSC(cudaMemcpy(dev_data, data, sizeof(uchar4) * w * h, cudaMemcpyHostToDevice));
    
    int nc;
    scanf("%d", &nc);
    
    float *avg_host = (float *)malloc(sizeof(float) * nc * 3);
    
    for (int i = 0; i < nc; i++) {
        int np;
        scanf("%d", &np);
        
        int *coordinates = (int *)malloc(sizeof(int) * np * 2);
        for (int j = 0; j < np * 2; j++) {
            scanf("%d", &coordinates[j]);
        }
        
        double sum_r = 0, sum_g = 0, sum_b = 0;
        for (int j = 0; j < np; j++) {
            int x = coordinates[j * 2];
            int y = coordinates[j * 2 + 1];
            int index = y * w + x;
            uchar4 pixel = data[index];
            sum_r += pixel.x;
            sum_g += pixel.y;
            sum_b += pixel.z;
        }
        
        avg_host[i * 3] = (float)(sum_r / np);
        avg_host[i * 3 + 1] = (float)(sum_g / np);
        avg_host[i * 3 + 2] = (float)(sum_b / np);
        
        free(coordinates);
    }
    
    CSC(cudaMemcpyToSymbol(averages, avg_host, sizeof(float) * nc * 3));
    
    int threads = 1024;
    int blocks = (w * h + threads - 1) / threads;
    kernel<<<blocks, threads>>>(dev_data, w, h, nc);
    CSC(cudaGetLastError());
    
    CSC(cudaMemcpy(data, dev_data, sizeof(uchar4) * w * h, cudaMemcpyDeviceToHost));
    
    fp = fopen(output_file, "wb");
    fwrite(&w, sizeof(int), 1, fp);
    fwrite(&h, sizeof(int), 1, fp);
    fwrite(data, sizeof(uchar4), w * h, fp);
    fclose(fp);
    
    free(avg_host);
    CSC(cudaFree(dev_data));
    free(data);
    
    return 0;
}