#include <cuda_runtime.h>
#include <iostream>

__global__ void rgbToGray(unsigned char* rgb, unsigned char* gray, int width, int height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int totalPixels = width * height;

    if (idx < totalPixels) {
        int rgbIdx = idx * 3;

        unsigned char r = rgb[rgbIdx];
        unsigned char g = rgb[rgbIdx + 1];
        unsigned char b = rgb[rgbIdx + 2];

        gray[idx] = static_cast<unsigned char>(
            0.299f * r + 0.587f * g + 0.114f * b
        );
    }
}

int main() {
    int width = 1024;
    int height = 1024;
    int numPixels = width * height;

    size_t rgbSize = numPixels * 3 * sizeof(unsigned char);
    size_t graySize = numPixels * sizeof(unsigned char);

    unsigned char* h_rgb = new unsigned char[rgbSize];
    unsigned char* h_gray = new unsigned char[graySize];

    // Dummy image data
    for (int i = 0; i < rgbSize; i++) {
        h_rgb[i] = rand() % 256;
    }

    unsigned char *d_rgb, *d_gray;
    cudaMalloc(&d_rgb, rgbSize);
    cudaMalloc(&d_gray, graySize);

    cudaMemcpy(d_rgb, h_rgb, rgbSize, cudaMemcpyHostToDevice);

    int threadsPerBlock = 256;
    int blocks = (numPixels + threadsPerBlock - 1) / threadsPerBlock;

    rgbToGray<<<blocks, threadsPerBlock>>>(d_rgb, d_gray, width, height);

    cudaMemcpy(h_gray, d_gray, graySize, cudaMemcpyDeviceToHost);

    std::cout << "Grayscale conversion completed on GPU." << std::endl;

    cudaFree(d_rgb);
    cudaFree(d_gray);
    delete[] h_rgb;
    delete[] h_gray;

    return 0;
}
