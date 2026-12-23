#!/bin/bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

source /opt/intel/openvino_2025/setupvars.sh


export VPL_DIR=/opt/intel/media/lib64/cmake/vpl/
mkdir build
cd build
cmake .. -DCMAKE_BUILD_TYPE=Debug
make -j4
cp multi_dec_infer_enc ../

