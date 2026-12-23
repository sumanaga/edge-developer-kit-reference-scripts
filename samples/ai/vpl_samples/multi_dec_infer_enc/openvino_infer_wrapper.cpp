// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "vpl/mfxvideo.h"
#include "vpl/mfxdispatcher.h"

#include "openvino_infer_wrapper.h"

#define CHECK_YOLO_INFER_ID(id) \
    if (yolo_infer_requests.find(id) == yolo_infer_requests.end()) { \
        std::cout<<"error "<<__func__<<" line"<<__LINE__<<" Yolo inference request id "<<id<<" does not exist!"<<std::endl;\
        return -1;\
    }

using namespace cv;
using namespace dnn;
using namespace ov::preprocess;

int OpenvinoInferWrapper:: CreateYoloModel(const char *ir_path) {

    FILE *f = fopen(ir_path, "r");
    if (!f) {
        std::cout<<__func__<<" Open IR file "<<ir_path<<" failed"<<std::endl;
        return -1;
    }
    ov::Core core;
    yolo_model = loadAndPreprocessYoloModel(ir_path);
    compiled_yolo_model = core.compile_model(yolo_model, "GPU");
    if (getenv("VERBOSE")) {
        verbose = true;
    }

    if (getenv("SAVE_JPG")) {
        savejpg = true;
    }
    if (getenv("NO_FASTREID")) {
        enableFastreid = false;
    }
    return 0;
}

int OpenvinoInferWrapper:: CreateFastReIDModel(const char *ir_path) {

    FILE *f = fopen(ir_path, "r");
    if (!f) {
        std::cout<<__func__<<" Open IR file "<<ir_path<<" failed"<<std::endl;
        return -1;
    }
    ov::Core core;
    fastreid_model = loadAndPreprocessFastReIDModel(ir_path);
    compiled_fastreid_model = core.compile_model(fastreid_model, "NPU");
    if (getenv("VERBOSE")) {
        verbose = true;
    }

    return 0;
}

int OpenvinoInferWrapper::CreateYoloInferRequest(int id) {
    if (yolo_infer_requests.find(id) != yolo_infer_requests.end()) {
        std::cout<<__func__<<"  id "<<id<<" alreay exist!"<<std::endl;
    }
    auto request = compiled_yolo_model.create_infer_request();
    if (!request) {
        std::cout<<__func__<<" id "<<id<<" failed !"<<std::endl;
        return -1;
    }

    yolo_infer_requests[id] = request;
    yolo_temp_images[id] = cv::Mat(INPUT_HEIGHT, INPUT_WIDTH, CV_8UC3);

    return 0;
}

int OpenvinoInferWrapper::CreateFastReIDInferRequest(int id) {
    if (fastreid_infer_requests.find(id) != fastreid_infer_requests.end()) {
        std::cout<<__func__<<"  id "<<id<<" alreay exist!"<<std::endl;
    }
    //compiled_fastreid_models[id] = core.compile_model(fastreid_model, "NPU");
    auto request = compiled_fastreid_model.create_infer_request();
    if (!request) {
        std::cout<<__func__<<" id "<<id<<" failed !"<<std::endl;
        return -1;
    }

    fastreid_infer_requests[id] = request;
    return 0;
}

int OpenvinoInferWrapper::yoloInfer(int id, int origin_pitch, int origin_height, 
        unsigned char *y, std::vector<BoundingBox> &result, int framenum) {
    if (yolo_infer_requests.find(id) == yolo_infer_requests.end()) {
        std::cout<<__func__<<" invalid id "<<id<<std::endl;
        return -1;
    }

    auto &infer_request = yolo_infer_requests[id];
    auto input_tensor_det = infer_request.get_input_tensor(0);
    uint8_t* input_tensor_data = input_tensor_det.data<uint8_t>();
    
    
    size_t batch = 1;
    cv::Mat nv12(origin_height + origin_height / 2, origin_pitch, CV_8UC1, y);
    cv::Mat rgb_image;
    cv::cvtColor(nv12, rgb_image, cv::COLOR_YUV2BGR_NV12);

    cv::Mat input_image;
    auto &temp_letterbox_image = yolo_temp_images[id];
    LetterboxParams letterbox_params = letterbox_resize(rgb_image, 
        temp_letterbox_image, INPUT_WIDTH, INPUT_HEIGHT);

    int height = INPUT_HEIGHT;
    int width = INPUT_WIDTH;
    int channels = 3;

    for (int c = 0; c < channels; ++c) {
        for (int h = 0; h < height; ++h) {
            for (int w = 0; w < width; ++w) {
                size_t dst_idx = c * (height * width) + h * width + w;
                const cv::Vec3b& pixel = temp_letterbox_image.at<cv::Vec3b>(h, w);
                input_tensor_data[dst_idx] = pixel[c];
            }
        }
    }
    infer_request.infer();
    // Retrieve detection results
    auto output_tensor_det = infer_request.get_output_tensor(0);
    auto result_det = postprocess(output_tensor_det, letterbox_params, origin_pitch, origin_height);
    auto boxes = result_det.first;
    auto indices = result_det.second;
    result.clear();
    for (size_t i = 0; i < indices.size(); i++) {
        int index = indices[i];
        cv::Rect box = boxes[index];
        int left = box.x;
        int top = box.y;
        int width = box.width;
        int height = box.height;
        result.push_back(BoundingBox{left, top, width, height});

        if (verbose) {
            std::cout<<"pipeline "<<id<<" index="<<index<<",left="<<left<<",top="<<top<<",width="<<width<<",height="<<height<<std::endl;
         }
        // cv::rectangle(rgb_image, cv::Point(left, top), cv::Point(left + width, top + height), cv::Scalar(0, 255, 0), 2);


        if (enableFastreid)
            fastReIDInfer(id, box, rgb_image);
    }

    if (savejpg && (framenum % 6 == 0) && result.size() > 0) {
        cv::Mat roi = rgb_image(cv::Rect(result[0].left, result[0].top,  result[0].w, result[0].h/2));
        cv::imwrite("/tmp/pic" + std::to_string(id) + "_" + std::to_string(framenum) + ".jpg", roi);
    }

    return 0;
}

int OpenvinoInferWrapper::fastReIDInfer(int id, cv::Rect& box, const cv::Mat& rgb_image) {
    int left = box.x;
    int top = box.y;
    int width = box.width;
    int height = box.height;

    int roi_x = std::max(0, left);
    int roi_y = std::max(0, top);
    int roi_width = std::min(width, rgb_image.cols - roi_x);
    int roi_height = std::min(height, rgb_image.rows - roi_y);

    // resize the roi for input data
    int target_w = FASTREID_INPUT_WIDTH;
    int target_h = FASTREID_INPUT_HEIGHT;
    cv::Mat roi = rgb_image(cv::Rect(roi_x, roi_y, roi_width, roi_height));

    float r = std::min((float)target_w / roi.cols, (float)target_h / roi.rows);
    int new_unpad_w = (int)round(roi.cols * r);
    int new_unpad_h = (int)round(roi.rows * r);
    if (new_unpad_w > target_w) new_unpad_w = target_w;
    if (new_unpad_h > target_h) new_unpad_h = target_h;

    cv::Mat tmp_resized;
    cv::resize(roi, tmp_resized, cv::Size(new_unpad_w, new_unpad_h));
    int dw = target_w - new_unpad_w;
    int dh = target_h - new_unpad_h;
    int ntop = std::max(0, dh / 2);
    int nbottom = std::max(0, dh - top);
    int nleft = std::max(0, dw / 2);
    int nright = std::max(0, dw - left);

    cv::Mat input;
    input = cv::Mat::zeros(target_h, target_w, CV_8UC3);
    input.setTo(cv::Scalar(114, 114, 114));
    tmp_resized.copyTo(input(cv::Rect(nleft, ntop, new_unpad_w, new_unpad_h)));
    if (verbose) {
        //cv::imwrite("fastreid_" + std::to_string(id) + ".jpg", input);
    }

    //prepare input tensor
    ov::Tensor input_tensor = ov::Tensor(ov::element::u8, {1, static_cast<size_t>(target_h),static_cast<size_t>(target_w), 3}, input.data);
    std::string input_tensor_name = compiled_fastreid_model.input().get_any_name();
    fastreid_infer_requests[id].set_tensor(input_tensor_name, input_tensor);

    //start infer
    fastreid_infer_requests[id].infer();

    auto output_tensor = fastreid_infer_requests[id].get_output_tensor(0);
    float* data = output_tensor.data<float>();
    if (verbose) {
        feature_lib.process_feature(data);
    }

    return 0;
}

std::shared_ptr<ov::Model> OpenvinoInferWrapper::loadAndPreprocessYoloModel(std::string model_path) {
    ov::Core core;
    std::shared_ptr<ov::Model> model = core.read_model(model_path);
    model->reshape({{1, 3, INPUT_WIDTH, INPUT_HEIGHT}});
    std::string input_tensor_name = model->input().get_any_name();
    PrePostProcessor ppp = PrePostProcessor(model);
    InputInfo& input_info = ppp.input(input_tensor_name);
    input_info.tensor()
        .set_shape({1, 3, INPUT_WIDTH, INPUT_HEIGHT})
        .set_layout("NCHW")
        .set_color_format(ov::preprocess::ColorFormat::BGR)
        .set_element_type(ov::element::u8);
    input_info.preprocess()
        .convert_element_type(ov::element::f32)
        .scale({255.0f, 255.0f, 255.0f});
    input_info.model().set_layout("NCHW");
    model = ppp.build();
    return model;
}

std::shared_ptr<ov::Model> OpenvinoInferWrapper::loadAndPreprocessFastReIDModel(std::string model_path) {
    ov::Core core;
    std::shared_ptr<ov::Model> model = core.read_model(model_path);
    ov::preprocess::PrePostProcessor ppp(model);
    ppp.input().tensor()
        .set_element_type(ov::element::u8)
        .set_layout("NHWC");
    ppp.input().preprocess()
        .convert_element_type(ov::element::f32)
        .convert_layout("NCWH");
    ppp.output().tensor().set_element_type(ov::element::f32);
    model = ppp.build();
    return model;
}

LetterboxParams OpenvinoInferWrapper::letterbox_resize(const cv::Mat& src, cv::Mat& dst, int target_width, int target_height) {
    LetterboxParams params;

    int src_width = src.cols;
    int src_height = src.rows;
    params.origin_width = src_width;
    params.origin_height = src_height;
    float scale_w = (float)target_width / src_width;
    float scale_h = (float)target_height / src_height;
    params.scale = std::min(scale_w, scale_h);

    params.new_width = (int)(src_width * params.scale);
    params.new_height = (int)(src_height * params.scale);
    params.pad_x = (target_width - params.new_width) / 2;
    params.pad_y = (target_height - params.new_height) / 2;

    cv::Mat resized;
    cv::resize(src, resized, cv::Size(params.new_width, params.new_height));

    dst = cv::Mat::zeros(target_height, target_width, CV_8UC3);
    dst.setTo(cv::Scalar(114, 114, 114));

    cv::Rect roi(params.pad_x, params.pad_y, params.new_width, params.new_height);
    resized.copyTo(dst(roi));

    return params;
}

std::pair<std::vector<cv::Rect>, std::vector<int>> OpenvinoInferWrapper::postprocess(const ov::Tensor &output, const LetterboxParams& params, int orig_width, int orig_height) {
    auto output_shape = output.get_shape();
    int rows = output_shape[2];
    int dimensions = output_shape[1];
    float* data = output.data<float>();
    Mat output_buffer(output_shape[1], output_shape[2], CV_32F, data);
    transpose(output_buffer, output_buffer);
    float score_threshold = 0.4;
    float nms_threshold = 0.7;
    std::vector<int> class_ids;
    std::vector<float> class_scores;
    std::vector<Rect> boxes;
    for (int i = 0; i < output_buffer.rows; i++) {
        Mat classes_scores = output_buffer.row(i).colRange(4, 84);
        Point class_id;
        double maxClassScore;
        minMaxLoc(classes_scores, 0, &maxClassScore, 0, &class_id);
        if (maxClassScore > score_threshold && class_id.x == 0) {
            class_scores.push_back(maxClassScore);
            class_ids.push_back(class_id.x);

            // YOLO output coordinates are relative to 640x640
            float cx = output_buffer.at<float>(i, 0);
            float cy = output_buffer.at<float>(i, 1);
            float w = output_buffer.at<float>(i, 2);
            float h = output_buffer.at<float>(i, 3);
            // Convert back to original image coordinates
            float x_center = (cx - params.pad_x) / params.scale;
            float y_center = (cy - params.pad_y) / params.scale;
            float width = w / params.scale;
            float height = h / params.scale;
            // Convert to top-left corner coordinates
            int left = static_cast<int>(x_center - width / 2);
            int top = static_cast<int>(y_center - height / 2);
            int box_width = static_cast<int>(width);
            int box_height = static_cast<int>(height);

            // Clamp coordinates to image boundaries
            left = std::max(0, std::min(left, params.origin_width - 1));
            top = std::max(0, std::min(top, params.origin_height - 1));
            box_width = std::min(box_width, params.origin_width - left);
            box_height = std::min(box_height, params.origin_height - top);

            if (box_width > 0 && box_height > 0) {
                boxes.push_back(Rect(left, top, box_width, box_height));
            }
        }
    }

    std::vector<int> indices;
    if (!boxes.empty()) {
        NMSBoxes(boxes, class_scores, score_threshold, nms_threshold, indices);
    }

    return std::make_pair(boxes, indices);
}

