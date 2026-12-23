// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string>
#include <unordered_map>
#include <vector>
#include <utility>
#include <iostream>
#include <chrono>
#include <thread>

#include "vpl/mfxvideo.h"
#include "vpl/mfxdispatcher.h"
#include "openvino_infer_wrapper.h"

#define CHECK_STS(sts, f)       \
    if (0 != (sts)) {            \
        std::cout<<"pipeline "<<id<<" "<<f<<" return error "<<sts<<std::endl; \
        return -1;          \
    }

#define BITSTREAM_BUFFER_SIZE (2 * 1024 * 1024) 
#define WAIT_100_MILLISECONDS 100
class FpsRuler {
    public:
        void Reset() {
            last = std::chrono::steady_clock::now();
        }
        void PrintFPS(int frame_num, int id) {
            auto now = std::chrono::steady_clock::now();
            const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - last);
            if (elapsed.count() >= 1000) {
                const double fps = (frame_num - frame_num_start) * 1000.0 / elapsed.count();
                std::cout<<" pipeline "<<id<<". fps "<<fps<<std::endl;
                last = now;
                frame_num_start = frame_num;
            }
        }

    private:
        std::chrono::time_point<std::chrono::steady_clock> last;
        int frame_num_start = 0;

};

class VplDecEnc {
public:
    VplDecEnc() = default;
    ~VplDecEnc();

    struct VplSurface {
        mfxFrameSurface1 *surface;
        int framenum;
    };

    // Initialize/Deinitialize pipeline resources (devices, sessions, etc.)
    int Init();
    void Deinit();

    // Optional: add an inference model (e.g., OpenVINO IR file) to each pipeline. 
    // Must be called before AddDecoder
    int CreateInferenceModel(const char* yoloIRFilename, const char* fastreidIRFilename);

    static int RunPipeline(VplDecEnc &vplDecEnc, int id);

    // Register components. decoder must be inserted before encoder.
    // encoder must be removed before decoder with same id. They shares same VPL session
    int AddDecoder(int id, int codec);
    int RemoveDecoder(int id);

    int AddEncoder(int id, int codec, int width, int height, int targetKbps);
    int RemoveEncoder(int id);


    // Configure IO and start
    int SetDecodeInput(int id, const char* filename);
    int SetEncodeOutput(int id,  const char *outfileName);
    int StartPipeline(int id);

    int DecodeOneFrame(int id, VplSurface &surface);
    int EncodeOneFrame(int id, VplSurface &surface, bool mapped);

    mfxStatus ReadEncodedStream(mfxBitstream &bs, FILE *f);

    VplDecEnc(const VplDecEnc&) = delete;
    VplDecEnc& operator=(const VplDecEnc&) = delete;
    VplDecEnc(VplDecEnc&&) = default;
    VplDecEnc& operator=(VplDecEnc&&) = default;

   
    struct VplDecoder {
        int codec{}; //only support MFX_CODEC_AVC and MFX_CODEC_HEVC
        int id{};
        
        bool inited{false}; //session and decoder created or not
        bool started{false}; //bitstream header parsed or not
        bool isStillGoing{false}; //in running or not. set to false to stop decode thread
        bool isDraining{false}; //read end of input or not
        mfxSession session              = NULL;
        mfxSyncPoint syncp              = {};
        mfxU32 framenum                 = 0;
        FILE *inputfile = nullptr;
        mfxVideoParam decodeParams      = {};
        mfxBitstream bitstream          = {};
        FpsRuler fpsRuler;

        mfxExtDecVideoProcessing *postProc = nullptr;
        mfxExtBuffer **extBuf = nullptr;
    };

     struct VplEncoder {
        int codec{}; //only support MFX_CODEC_AVC and MFX_CODEC_HEVC
        int id{};
        
        bool inited{false}; // encoder created or not
        bool started{false}; 
        bool isStillGoing{false}; //in running or not. set to false to stop decode thread
        bool isDraining{false}; //read end of input or not
        mfxSession session              = NULL;
        mfxSyncPoint syncp              = {};
        mfxU32 framenum                 = 0;
        FILE *outputfile = nullptr;
        mfxVideoParam encodeParams      = {};
        mfxBitstream bitstream          = {};
        FpsRuler fpsRuler;
    };

    // --- Storage for registered components ---
    std::unordered_map<int, VplDecoder>    decoders_;
    std::unordered_map<int, VplEncoder>    encoders_;

    // Global state
    bool mInitialized_{false};
    OpenvinoInferWrapper osvWrapper;
    int frame_skip = 2;

    bool verbose = false;

private:
   int InitEncoder(int id);
   void DrawBoundingBoxNV12(unsigned char *nv12_data,
                         int nv12_pitch,
                         int nv12_height,
                         int box_x,
                         int box_y,
                         int box_w,
                         int box_h,
                         int thick);

   mfxLoader loader = NULL;
  
};
