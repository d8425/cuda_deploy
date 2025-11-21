// kernel.cu
#include "kernel.cuh"
#include "cuda_runtime.h"
#include "device_launch_parameters.h"

#include <opencv2/opencv.hpp>
#include <iostream>



// 1. CUDA常量内存：3×3高斯核（仅在.cu中可见，隐藏实现）
__constant__ float gaussian_kernel[9] = {
    1.0f / 16, 2.0f / 16, 1.0f / 16,
    2.0f / 16, 4.0f / 16, 2.0f / 16,
    1.0f / 16, 2.0f / 16, 1.0f / 16
};

// 2. CUDA核函数：高斯卷积（仅在.cu中可见，隐藏实现）
__global__ void gaussian_conv_3x3_640x640_kernel(uint8_t* d_input, uint8_t* d_output, int width, int height) {
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;

    if (x >= 1 && x < width - 1 && y >= 1 && y < height - 1) {
        float sum = 0.0f;
        int kernel_idx = 0;
        for (int ky = -1; ky <= 1; ky++) {
            for (int kx = -1; kx <= 1; kx++) {
                int pixel_idx = (y + ky) * width + (x + kx);
                sum += d_input[pixel_idx] * gaussian_kernel[kernel_idx++];
            }
        }
        d_output[y * width + x] = sum > 255 ? 255 : (sum < 0 ? 0 : (uint8_t)sum);
    }
    else if (x < width && y < height) {
        d_output[y * width + x] = d_input[y * width + x];
    }
}

// 3. 实现头文件声明的接口：供C++调用
void run_gaussian_conv_640x640(const uint8_t* h_input, uint8_t* h_output) {
    const int WIDTH = 640;
    const int HEIGHT = 640;
    size_t img_size = WIDTH * HEIGHT * sizeof(uint8_t);

    // 设备内存分配与数据拷贝
    uint8_t* d_input, * d_output;
    cudaMalloc(&d_input, img_size);
    cudaMalloc(&d_output, img_size);
    cudaMemcpy(d_input, h_input, img_size, cudaMemcpyHostToDevice);

    // 启动核函数
    dim3 block(32, 32);
    dim3 grid(WIDTH / block.x, HEIGHT / block.y);
    gaussian_conv_3x3_640x640_kernel << <grid, block >> > (d_input, d_output, WIDTH, HEIGHT);

    // 结果拷贝与内存释放
    cudaMemcpy(h_output, d_output, img_size, cudaMemcpyDeviceToHost);
    cudaFree(d_input);
    cudaFree(d_output);
}

// 4. 可选：实现图像读取+处理的封装接口
void cuda_gaussian_filter_image(const std::string& img_path, const std::string& save_path) {
    cv::Mat img = cv::imread(img_path, cv::IMREAD_GRAYSCALE);
    if (img.empty()) {
        std::cerr << "图像读取失败！" << std::endl;
        return;
    }
    cv::resize(img, img, cv::Size(640, 640));
    cv::Mat output_img(img.size(), CV_8UC1);

    // 调用上述CUDA接口
    run_gaussian_conv_640x640((uint8_t*)img.data, (uint8_t*)output_img.data);

    cv::imwrite(save_path, output_img);
    std::cout << "处理后的图像已保存：" << save_path << std::endl;
}
