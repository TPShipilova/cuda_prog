#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#define CSC(call)  									                \
do {											                    \
	cudaError_t res = call;							                \
	if (res != cudaSuccess) {							            \
		fprintf(stderr, "ERROR in %s:%d. Message: %s\n",			\
				__FILE__, __LINE__, cudaGetErrorString(res));		\
		exit(0);								                    \
	}										                        \
} while(0)

__device__ float calculateY(uchar4 pixel) {
    return 0.299f * pixel.x + 0.587f * pixel.y + 0.114f * pixel.z;
}

__global__ void kernel(cudaTextureObject_t tex, uchar4 *out, int w, int h) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    int idy = blockDim.y * blockIdx.y + threadIdx.y;
    int offsetx = blockDim.x * gridDim.x;
    int offsety = blockDim.y * gridDim.y;
    
    const float Gx_kernel[3][3] = {{-1, 0, 1}, 
                                   {-1, 0, 1}, 
                                   {-1, 0, 1}};
    
    const float Gy_kernel[3][3] = {{-1, -1, -1}, 
                                   {0, 0, 0}, 
                                   {1, 1, 1}};

    for(int y = idy; y < h; y += offsety) {
        for(int x = idx; x < w; x += offsetx) {
            float sumGx = 0.0f;
            float sumGy = 0.0f;
            
            for(int i = -1; i <= 1; i++) {
                for(int j = -1; j <= 1; j++) {
                    int sampleX = min(max(x + j, 0), w - 1);
                    int sampleY = min(max(y + i, 0), h - 1);
                    
                    float texX = (sampleX + 0.5f) / w;
                    float texY = (sampleY + 0.5f) / h;
                    
                    uchar4 pixel = tex2D<uchar4>(tex, texX, texY);
                    float luminance = calculateY(pixel);
                    
                    sumGx += luminance * Gx_kernel[i + 1][j + 1];
                    sumGy += luminance * Gy_kernel[i + 1][j + 1];
                }
            }
            float gradient = sqrtf(sumGx * sumGx + sumGy * sumGy);
            int result = min(255, max(0, (int)gradient));
            
            out[y * w + x] = make_uchar4(result, result, result, 255);
        }
    }
}

int main() {
    char input_file[100], output_file[100];
    
    scanf("%99s", input_file);
    scanf("%99s", output_file);

    int w, h;
    FILE *fp = fopen(input_file, "rb");
    if (!fp) {
        fprintf(stderr, "Cannot open input file: %s\n", input_file);
        return 1;
    }
    
    fread(&w, sizeof(int), 1, fp);
    fread(&h, sizeof(int), 1, fp);
    uchar4 *data = (uchar4 *)malloc(sizeof(uchar4) * w * h);
    fread(data, sizeof(uchar4), w * h, fp);
    fclose(fp);

    cudaArray *arr;
    cudaChannelFormatDesc ch = cudaCreateChannelDesc<uchar4>();
    CSC(cudaMallocArray(&arr, &ch, w, h));
    CSC(cudaMemcpy2DToArray(arr, 0, 0, data, w * sizeof(uchar4), 
                          w * sizeof(uchar4), h, cudaMemcpyHostToDevice));

    struct cudaResourceDesc resDesc;
    memset(&resDesc, 0, sizeof(resDesc));
    resDesc.resType = cudaResourceTypeArray;
    resDesc.res.array.array = arr;

    struct cudaTextureDesc texDesc;
    memset(&texDesc, 0, sizeof(texDesc));
    texDesc.addressMode[0] = cudaAddressModeClamp;
    texDesc.addressMode[1] = cudaAddressModeClamp;
    texDesc.filterMode = cudaFilterModePoint;
    texDesc.readMode = cudaReadModeElementType;
    texDesc.normalizedCoords = true;

    cudaTextureObject_t tex = 0;
    CSC(cudaCreateTextureObject(&tex, &resDesc, &texDesc, NULL));

    uchar4 *dev_out;
    CSC(cudaMalloc(&dev_out, sizeof(uchar4) * w * h));


    kernel<<<dim3(16, 16), dim3(32, 32)>>>(tex, dev_out, w, h);
    CSC(cudaGetLastError());
    CSC(cudaDeviceSynchronize());

    CSC(cudaMemcpy(data, dev_out, sizeof(uchar4) * w * h, cudaMemcpyDeviceToHost));

    CSC(cudaDestroyTextureObject(tex));
    CSC(cudaFreeArray(arr));
    CSC(cudaFree(dev_out));

    fp = fopen(output_file, "wb");
    if (!fp) {
        fprintf(stderr, "Cannot open output file: %s\n", output_file);
        free(data);
        return 1;
    }
    
    fwrite(&w, sizeof(int), 1, fp);
    fwrite(&h, sizeof(int), 1, fp);
    fwrite(data, sizeof(uchar4), w * h, fp);
    fclose(fp);

    free(data);
    return 0;
}