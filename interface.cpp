// main.cpp
#include "kernel.cuh"
#include <cstdlib>   // 用于malloc/free
#include <iostream>

// 定义WITH_OPENCV，启用图像读取接口（若已配置OpenCV）
#define WITH_OPENCV
#include <opencv2/opencv.hpp>

int main() {
    /********** 方式1：手动传入像素数据调用CUDA接口 **********/
    const int IMG_SIZE = 640 * 640;
    // 分配主机端图像内存并初始化模拟数据
    uint8_t* h_input = (uint8_t*)malloc(IMG_SIZE * sizeof(uint8_t));
    uint8_t* h_output = (uint8_t*)malloc(IMG_SIZE * sizeof(uint8_t));
    for (int i = 0; i < IMG_SIZE; i++) {
        h_input[i] = i % 256;  // 模拟灰度图像数据
    }

    // C++调用CUDA接口
    run_gaussian_conv_640x640(h_input, h_output);
    std::cout << "高斯卷积完成，第一个像素值：" << (int)h_output[0] << std::endl;

    /********** 方式2：调用封装的图像读取接口（需OpenCV） **********/
    cuda_gaussian_filter_image("test.jpg", "filtered.jpg");

    // 释放内存
    free(h_input);
    free(h_output);
    return 0;
}