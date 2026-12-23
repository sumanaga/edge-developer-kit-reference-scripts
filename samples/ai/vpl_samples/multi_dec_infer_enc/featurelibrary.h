// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#ifndef FEATURE_LIBRARY_H
#define FEATURE_LIBRARY_H

#include <vector>
#include <cstddef>

class FeatureLibrary {
public:
    FeatureLibrary();
    ~FeatureLibrary();

    /**
     * @brief 处理新特征：若库中存在相似特征则返回 ID，否则存入库并返回新 ID
     * @param new_data 指向特征数组的指针（长度必须为 FEATURE_DIM）
     * @return 匹配到的 ID 或新分配的 ID
     */
    int process_feature(const float* new_data);

    static constexpr float THRESHOLD = 0.98f;
    static constexpr size_t FEATURE_DIM = 2048;

private:
    std::vector<std::vector<float>> library;

    void normalize(std::vector<float>& v);
    float calculate_cosine_similarity(const std::vector<float>& a, const std::vector<float>& b);
};

#endif
