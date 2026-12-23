// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <stdio.h>
#include <stdlib.h>
#include <assert.h>
#include <string.h>
#include <unistd.h>
#include <thread>
#include <cmath>
#include <iostream>
#include <chrono>
#include <vector>
#include <mutex>

#include "vpldecenc.h"
#include "openvino_infer_wrapper.h"

#define CHECK_RET_CONTINUE(ret) \
    if ((ret) != 0) { \
        std::cout<<"pipeline "<<i<<" ran into error"<<std::endl; \
        continue; \
    } 

int main(int argc, char* argv[])
{
    int pipeline_num = 10;

    if (argc < 3) {
        std::cout<<"Usage: "<<argv[0]<<" yolov11s.xml fastreid.xml"<<std::endl;
        std::cout<<"\t"<<argv[0]<<" yolov11s.xml fastreid.xml 10"<<std::endl;
    }

    if (argc > 3 ) {
        pipeline_num = atoi(argv[3]);
    }
    std::cout<<"Test "<<pipeline_num<<" pipelines"<<std::endl;

    VplDecEnc vplDecEnc;

    if (vplDecEnc.Init() != 0) {
        std::cout<<"vplDecEnc.Init() failed!"<<std::endl;
        return -1;
    }

    if (vplDecEnc.CreateInferenceModel(argv[1], argv[2]) != 0) {
        std::cout<<"vplDecEnc.CreateInferenceModel failed"<<std::endl;
        return -1;
    }
 
    std::vector<std::thread> pipethreads;

    char encodeOutFilename[64] = {};
    for (int i = 0; i < pipeline_num; i++) {
        CHECK_RET_CONTINUE(vplDecEnc.AddDecoder(i, MFX_CODEC_AVC));
        CHECK_RET_CONTINUE(vplDecEnc.SetDecodeInput(i,"./1080p.h264"));
        CHECK_RET_CONTINUE(vplDecEnc.AddEncoder(i, MFX_CODEC_HEVC, 1920, 1080, 6000));
        snprintf(encodeOutFilename, 64, "enc_%d.h265",i);
        CHECK_RET_CONTINUE(vplDecEnc.SetEncodeOutput(i,encodeOutFilename));

        pipethreads.push_back(std::thread(vplDecEnc.RunPipeline,std::ref(vplDecEnc), i));
    }

    for (int i = 0; i < pipeline_num; i++) {
        if (i < pipethreads.size()) {
            pipethreads[i].join();
        }
        vplDecEnc.RemoveEncoder(i);
        vplDecEnc.RemoveDecoder(i);
    }
    return 0;
}
