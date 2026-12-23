// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "opencv2/opencv.hpp"
#include "openvino/openvino.hpp"

#include <openvino/runtime/intel_gpu/ocl/va.hpp>
#include <openvino/runtime/intel_gpu/properties.hpp>
#include "featurelibrary.h"
using namespace cv;
using namespace dnn;
using namespace ov::preprocess;

#define INPUT_WIDTH 640
#define INPUT_HEIGHT 640 

#define FASTREID_INPUT_WIDTH 128
#define FASTREID_INPUT_HEIGHT 384

struct LetterboxParams {
    float scale;
    int pad_x;
    int pad_y;
    int new_width;
    int new_height;
    int origin_width;
    int origin_height;
};

struct BoundingBox {
    int left;
    int top;
    int w;
    int h;
};

class OpenvinoInferWrapper {
public:
    OpenvinoInferWrapper() = default;
    ~OpenvinoInferWrapper() {};

    struct  {
        mfxFrameSurface1 *surface;
        int framenum;
    };


    int CreateYoloModel(const char *ir_path);
    int CreateYoloInferRequest(int id);
    int CreateFastReIDModel(const char *ir_path);
    int CreateFastReIDInferRequest(int id);

    int yoloInfer(int id, int orig_pitch, int orig_height, 
        unsigned char *y, std::vector<BoundingBox> &result, int framenum);
    int fastReIDInfer(int id, cv::Rect& box, const cv::Mat& origin_input_image);

    static std::shared_ptr<ov::Model> loadAndPreprocessYoloModel(std::string model_path);
    static std::shared_ptr<ov::Model> loadAndPreprocessFastReIDModel(std::string model_path);

    static std::pair<std::vector<cv::Rect>, std::vector<int>> postprocess(const ov::Tensor &output, const LetterboxParams& params, int orig_width, int orig_height);

    LetterboxParams letterbox_resize(const cv::Mat& src, cv::Mat& dst,
        int target_width, int target_height);

    std::shared_ptr<ov::Model> yolo_model;
    std::shared_ptr<ov::Model> fastreid_model;

    ov::CompiledModel compiled_yolo_model;
    ov::CompiledModel compiled_fastreid_model;
    std::unordered_map<int, ov::InferRequest> fastreid_infer_requests;
    std::unordered_map<int, ov::InferRequest> yolo_infer_requests;
    std::unordered_map<int, cv::Mat> yolo_temp_images;

    FeatureLibrary feature_lib;
    bool verbose = false;
    bool savejpg = false;
    bool enableFastreid = true;
};
