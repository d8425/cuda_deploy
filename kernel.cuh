// cuda_gaussian.cuh
#pragma once  // 防止头文件重复包含
#include <cstdint>  // 用于uint8_t等类型

// 声明CUDA高斯卷积的调用接口：供C++代码调用
// h_input: 主机端输入的640×640灰度图像数据
// h_output: 主机端输出的卷积结果数据
void run_gaussian_conv_640x640(const uint8_t* h_input, uint8_t* h_output);

// 可选：声明图像读取+处理的封装接口（结合OpenCV）
//#ifdef WITH_OPENCV
#include <string>
void cuda_gaussian_filter_image(const std::string& img_path, const std::string& save_path);
//#endif