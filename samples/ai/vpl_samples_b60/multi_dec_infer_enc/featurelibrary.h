// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#ifndef FEATURE_LIBRARY_H
#define FEATURE_LIBRARY_H

#include <vector>
#include <cstddef>
#include <mutex>

class FeatureLibrary {
public:
    FeatureLibrary();
    ~FeatureLibrary();

    /**
     * @brief Process a new feature: return the ID of a similar feature in the library, or store it and return a new ID
     * @param new_data Pointer to the feature array (length must be FEATURE_DIM)
     * @return The matched ID or the newly assigned ID
     */
    int process_feature(const float* new_data);
    /**
     * @brief Get the feature library size (thread safe)
     * @return Number of features currently in the library
     */
    size_t get_size() const;

    static constexpr float THRESHOLD = 0.98f;
    static constexpr size_t FEATURE_DIM = 2048;

private:
    std::vector<std::vector<float>> library;
    mutable std::mutex library_mutex;

    void normalize(std::vector<float>& v);
    float calculate_cosine_similarity(const std::vector<float>& a, const std::vector<float>& b);
};

#endif
