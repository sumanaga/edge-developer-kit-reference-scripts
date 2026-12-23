// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// ALIGN16, ReadEncodedStream() and WriteEncodedStream() are adapted from the oneVPL examples
// (https://github.com/intel/libvpl), Copyright (C) Intel Corporation, MIT License.

#include "vpldecenc.h"


#define CHECK_DEC_ID(id) \
    if (decoders_.find(id) == decoders_.end()) { \
        std::cout<<"error "<<__func__<<" line"<<__LINE__<<" Decoder id "<<id<<" does not exist!"<<std::endl;\
        return -1;\
    }
#define CHECK_ENC_ID(id) \
    if (encoders_.find(id) == encoders_.end()) { \
        std::cout<<"error "<<__func__<<" line"<<__LINE__<<" Encoder id "<<id<<" does not exist!"<<std::endl;\
        return -1;\
    }

#ifndef ALIGN16
#define ALIGN16(SZ) (((SZ + 15) >> 4) << 4) // round up to a multiple of 16
#endif

// Destructor
VplDecEnc::~VplDecEnc() = default;

// Initialize/Deinitialize
int VplDecEnc::Init() {

    if (getenv("VERBOSE")) {
        verbose = true;
    }
    mfxStatus sts                   = MFX_ERR_NONE;
    loader = MFXLoad();

    mfxConfig cfg[1];
    mfxVariant cfgVal[1];
        // Implementation used must be the type requested from command line
    cfg[0] = MFXCreateConfig(loader);
    if (!cfg[0]) {
        std::cout<<"__func__"<<"MFXCreateConfig failed"<<std::endl;
        return -1;
    }
    cfgVal[0].Type     = MFX_VARIANT_TYPE_U32;
    cfgVal[0].Data.U32 = MFX_IMPL_TYPE_HARDWARE;
    sts = MFXSetConfigFilterProperty(cfg[0], (mfxU8 *)"mfxImplDescription.Impl", cfgVal[0]);
    return 0;
}

void VplDecEnc::Deinit() {
    // empty
    if (loader) {
         MFXUnload(loader);
         loader = nullptr;
    }

}

int VplDecEnc::CreateInferenceModel(const char* yoloIrFilename, const char* fastreidIrFilename) {
    if (getenv("SKIP_FRAME")) {
        frame_skip = atoi(getenv("FRAME_SKIP"));
    }
    std::cout<<"Inference skip frame number is "<<frame_skip<<std::endl;

    osvWrapper.CreateYoloModel(yoloIrFilename);
    if (osvWrapper.enableFastreid)
        osvWrapper.CreateFastReIDModel(fastreidIrFilename);

    return 0;
}
// Read encoded stream from file
mfxStatus VplDecEnc::ReadEncodedStream(mfxBitstream &bs, FILE *f) {
    mfxU8 *p0 = bs.Data;
    mfxU8 *p1 = bs.Data + bs.DataOffset;
    if (bs.DataLength + bs.DataOffset > bs.MaxLength) {
        return MFX_ERR_NOT_ENOUGH_BUFFER;
    }
    for (mfxU32 i = 0; i < bs.DataLength; i++) {
        *(p0++) = *(p1++);
    }
    bs.DataOffset = 0;
    bs.DataLength += (mfxU32)fread(bs.Data + bs.DataLength, 1, 500000, f);
    //bs.DataLength += (mfxU32)fread(bs.Data + bs.DataLength, 1, bs.MaxLength - bs.DataLength, f);
    if (bs.DataLength == 0)
        return MFX_ERR_MORE_DATA;

    return MFX_ERR_NONE;
}

// Register components
int VplDecEnc::AddDecoder(int id, int codec) {
    if (decoders_.find(id) != decoders_.end()) {
        std::cout<<"error "<<__func__<<" line"<<__LINE__<<" decode id "<<id<<" alreay exist!"<<std::endl;
        return -1;
    }

    if (codec != MFX_CODEC_HEVC && codec != MFX_CODEC_AVC) {
        std::cout<<"error "<<__func__<<" line"<<__LINE__<<" invalid codec id"<<std::endl;
    }
    decoders_[id] = VplDecoder{};
    auto &decoder = decoders_[id];
    decoder.codec = codec;
    mfxStatus sts                   = MFX_ERR_NONE;
    sts = MFXCreateSession(loader, 0, &decoder.session);
    CHECK_STS(sts,
            "Cannot create session -- no implementations meet selection criteria");
    decoder.bitstream.MaxLength = BITSTREAM_BUFFER_SIZE;
    decoder.bitstream.Data      = (mfxU8 *)calloc(decoder.bitstream.MaxLength, sizeof(mfxU8));

    decoder.bitstream.CodecId = codec;

    auto res = osvWrapper.CreateYoloInferRequest(id);
    if (res != 0) {
        std::cout<<"error "<<__func__<<" line"<<__LINE__<<" invalid codec id"<<std::endl;
    }
    if (osvWrapper.enableFastreid) {
        res = osvWrapper.CreateFastReIDInferRequest(id);
        if (res != 0) {
            std::cout<<"error "<<__func__<<" line"<<__LINE__<<" invalid codec id"<<std::endl;
        }
    }

    return res;
}

int VplDecEnc::DecodeOneFrame(int id, VplSurface &surface) {

    CHECK_DEC_ID(id);
    auto &decoder = decoders_[id];

    mfxFrameSurface1 *decSurfaceOut = NULL;
    auto &decodeParams = decoder.decodeParams;
    auto &session = decoder.session;
    auto &bitstream = decoder.bitstream;

    if (!decoder.started) {
        auto sts = ReadEncodedStream(bitstream, decoder.inputfile);

        CHECK_STS(sts,  "Error reading bitstream");

        decodeParams.mfx.CodecId = decoder.codec;
        decodeParams.IOPattern   = MFX_IOPATTERN_OUT_VIDEO_MEMORY;
        decodeParams.AsyncDepth = 2;
        sts                      = MFXVideoDECODE_DecodeHeader(session, &bitstream, &decodeParams);
        CHECK_STS(sts,  "Error decoding header");

#if 1
        mfxExtDecVideoProcessing *postProc = new mfxExtDecVideoProcessing;
        mfxExtBuffer **extBuf = new (mfxExtBuffer*);
        postProc->Header.BufferId = MFX_EXTBUFF_DEC_VIDEO_PROCESSING;
        postProc->Header.BufferSz = sizeof(mfxExtDecVideoProcessing);
        postProc->In.CropX = 0;
        postProc->In.CropY = 0;
        postProc->In.CropW = 1920;
        postProc->In.CropH = 1080;

        postProc->Out.FourCC       = decodeParams.mfx.FrameInfo.FourCC;
        postProc->Out.ChromaFormat = decodeParams.mfx.FrameInfo.ChromaFormat;
        postProc->Out.CropX        = 0;
        postProc->Out.CropY        = 0;
        postProc->Out.CropW = 1920;
        postProc->Out.CropH = 1080;
        postProc->Out.Width  = ALIGN16(postProc->Out.CropW);
        postProc->Out.Height = ALIGN16(postProc->Out.CropH);

        extBuf[0] = (mfxExtBuffer*)postProc; 

        decodeParams.NumExtParam = 1;
        decodeParams.ExtParam = extBuf;
        decoder.postProc = postProc;
        decoder.extBuf = extBuf;
#endif
        // input parameters finished, now initialize decode
        sts = MFXVideoDECODE_Init(session, &decodeParams);
        CHECK_STS(sts, "Error initializing decode");

        std::cout<<"Decoder "<<id<<" init success"<<std::endl;
        decoder.started = true;
        decoder.isStillGoing = true;
    }
    
    while (decoder.isStillGoing == true) {

        auto sts = MFXVideoDECODE_DecodeFrameAsync(session,
                                              (decoder.isDraining) ? NULL : &bitstream,
                                              NULL,
                                              &decSurfaceOut,
                                              &decoder.syncp);

        switch (sts) {
            case MFX_ERR_NONE:
                do {
                    sts = decSurfaceOut->FrameInterface->Synchronize(decSurfaceOut,
                                                                     WAIT_100_MILLISECONDS);
                    if (MFX_ERR_NONE == sts) {
                        surface.surface = decSurfaceOut;
                        surface.framenum = decoder.framenum;
                        return 0;
                    }

                    //if (sts != MFX_WRN_IN_EXECUTION) {
                    //    sts = decSurfaceOut->FrameInterface->Release(decSurfaceOut);
                    //}

                } while (sts == MFX_WRN_IN_EXECUTION);
                break;
            case MFX_ERR_MORE_DATA:
                // The function requires more bitstream at input before decoding can
                // proceed
                if (decoder.isDraining)
                    decoder.isStillGoing = false;
                sts = ReadEncodedStream(bitstream, decoder.inputfile);
                if (sts != MFX_ERR_NONE) {
                    decoder.isDraining = true;
                }

                break;
            case MFX_WRN_VIDEO_PARAM_CHANGED:
                std::cout<<"decoder "<<id<<" warning "<< sts <<std::endl;
                sts = ReadEncodedStream(bitstream, decoder.inputfile);
                if (sts != MFX_ERR_NONE) {
                    decoder.isDraining = true;
                }
                break;
            
            default:
                std::cout<<"decoder "<<id<<" unknown status "<< sts <<std::endl;
                decoder.isStillGoing = false;
                break;
        }
    }

    return 0;
}

// Register components. Decoder must be removed at last.
int VplDecEnc::RemoveDecoder(int id) {
    CHECK_DEC_ID(id);
    auto &decoder = decoders_[id];

    MFXVideoDECODE_Close(decoder.session);
    MFXClose(decoder.session);
    if (decoder.inputfile) {
        fclose(decoder.inputfile);
        decoder.inputfile = nullptr;
    }
    if (decoder.bitstream.Data) {
        free(decoder.bitstream.Data);
        decoder.bitstream.Data = nullptr;
    }

    if (decoder.postProc) {
        delete decoder.postProc;
        decoder.postProc = nullptr;
    }

    if (decoder.extBuf) {
        delete decoder.extBuf;
        decoder.postProc = nullptr;
    }
    decoders_.erase(id);
    return 0;
}

int VplDecEnc::SetEncodeOutput(int id,  const char *outfileName) {
    CHECK_ENC_ID(id);
    auto &encoder = encoders_[id];
    FILE *f = fopen(outfileName, "wb");
    if (!f) {
        std::cout<<__func__<< "encoder id "<<id<<" open output file " << outfileName<<" failed"<<std::endl;
        return -1;
    }

    encoder.outputfile = f;
    return 0;

}

int VplDecEnc::InitEncoder(int id) {
    auto &encoder = encoders_[id];
    auto &decoder = decoders_[id];
    auto &encodeParams = encoder.encodeParams;

    auto sts = MFXVideoENCODE_Query(decoder.session, &encodeParams, &encodeParams);
    if (sts == MFX_WRN_INCOMPATIBLE_VIDEO_PARAM)
        sts = MFX_ERR_NONE;
    CHECK_STS(sts, "MFXVideoENCODE_Query failed");

    // Initialize encoder
    sts = MFXVideoENCODE_Init(decoder.session, &encodeParams);
    CHECK_STS(sts, "MFXVideoENCODE_Init failed");

    encoder.bitstream.MaxLength = BITSTREAM_BUFFER_SIZE;
    encoder.bitstream.Data = (mfxU8 *)calloc(encoder.bitstream.MaxLength, sizeof(mfxU8));
    encoder.inited = true;
    return 0;

}

int VplDecEnc::AddEncoder(int id, int codec, int width, int height, int targetKbps) {
    if (encoders_.find(id) != encoders_.end()) { 
        std::cout<<__func__<< "encoder id "<<id<<" already exist"<<std::endl;
        return -1;
    }

    if (decoders_.find(id) ==  decoders_.end() ) {
        std::cout<<__func__<<" the decoder id "<<id<<" does not exist! make sure create decoder firstly"<<std::endl;
        return -1;
    }

    encoders_[id] = VplEncoder {};
    auto &encoder = encoders_[id];
    auto &encodeParams = encoder.encodeParams;
    // Initialize encode parameters
    encodeParams.mfx.CodecId                 = codec;
    encodeParams.mfx.TargetUsage             = MFX_TARGETUSAGE_BEST_SPEED;
    encodeParams.mfx.TargetKbps              = targetKbps;
    encodeParams.mfx.RateControlMethod       = MFX_RATECONTROL_CBR;
    encodeParams.mfx.FrameInfo.FrameRateExtN = 30;
    encodeParams.mfx.FrameInfo.FrameRateExtD = 1;
    encodeParams.mfx.FrameInfo.FourCC        = MFX_FOURCC_NV12;
    encodeParams.mfx.FrameInfo.ChromaFormat  = MFX_CHROMAFORMAT_YUV420;
    encodeParams.mfx.FrameInfo.CropW         = width;
    encodeParams.mfx.FrameInfo.CropH         = height;
    encodeParams.mfx.FrameInfo.Width         = ALIGN16(width);
    encodeParams.mfx.FrameInfo.Height        = ALIGN16(height);
    encodeParams.mfx.NumRefFrame             = 1;
    encodeParams.mfx.GopPicSize              = 60;
    encodeParams.mfx.GopRefDist = 1;
    encodeParams.mfx.EncodedOrder = 1;
    encodeParams.AsyncDepth = 2;

    encodeParams.IOPattern = MFX_IOPATTERN_IN_VIDEO_MEMORY;


    std::cout<<__func__<<" add encoder "<<id<<std::endl;
    return 0;
}

void WriteEncodedStream(mfxBitstream &bs, FILE *f) {
    fwrite(bs.Data + bs.DataOffset, 1, bs.DataLength, f);
    bs.DataLength = 0;
    return;
}

int VplDecEnc::EncodeOneFrame(int id, VplSurface &surface, bool mapped) {
    CHECK_ENC_ID(id);
    CHECK_DEC_ID(id);
    auto &decoder = decoders_[id];
    auto &encoder = encoders_[id];

    if (!encoder.inited) {
        if (InitEncoder(id)) {
            std::cout<<__func__<<" Init encoder "<<id<<" failed"<<std::endl;
            return -1;
        }
    }

    if (!encoder.isStillGoing) {
        std::cout<<__func__<<" encode stopped!"<<std::endl;
        return 0;
    }

    auto sts = MFXVideoENCODE_EncodeFrameAsync(decoder.session,
            NULL,
            (encoder.isDraining == true) ? NULL : surface.surface,
            &encoder.bitstream,
            &encoder.syncp);

    if (!encoder.isDraining) {
        surface.surface->FrameInterface->Release(surface.surface);
    }
    switch (sts) {
        case MFX_ERR_NONE:
            // MFX_ERR_NONE and syncp indicate output is available
            if (encoder.syncp) {
                // Encode output is not available on CPU until sync operation
                // completes
                do {
                    sts = MFXVideoCORE_SyncOperation(decoder.session, encoder.syncp, WAIT_100_MILLISECONDS);
                    if (MFX_ERR_NONE == sts) {
                        WriteEncodedStream(encoder.bitstream, encoder.outputfile);
                        encoder.framenum++;
                        if (verbose) {
                            std::cout<<"pipeline "<<id<<" encode frame "<<encoder.framenum<<std::endl;
                        }
                        break;
                    }
                } while (sts == MFX_WRN_IN_EXECUTION);
            }
            break;
        case MFX_ERR_MORE_DATA:
            std::cout<<__func__<<" encode id "<<id<<" MFXVideoCORE_SyncOperation return MFX_ERR_MORE_DATA"<<std::endl;
            // The function requires more data to generate any output
            if (encoder.isDraining == true)
                encoder.isStillGoing = false;
            break;
        default:
            encoder.isStillGoing = false;
            std::cout<<__func__<<" encode id "<<id<<" MFXVideoCORE_SyncOperation return error "<<sts<<std::endl;
            break;
    }
    return 0;

}

int VplDecEnc::RunPipeline(VplDecEnc &vplDecEnc, int id) {
    if (vplDecEnc.decoders_.find(id) == vplDecEnc.decoders_.end()) {
        std::cout<<__func__<<" Line"<<__LINE__<<" Invalid pipelie id"<<id<<std::endl;
        return -1;
    }
    auto &decoder = vplDecEnc.decoders_[id];
    VplSurface vplSurf = {};

    decoder.isStillGoing = true;
    decoder.fpsRuler.Reset();
    std::vector<BoundingBox> result;
    auto &osvWrapper = vplDecEnc.osvWrapper;
    bool hasEncode = false;
    if (vplDecEnc.encoders_.find(id) == vplDecEnc.encoders_.end()) {
        std::cout<<__func__<<" Line"<<__LINE__<<" pipeline "<<id<<" encoder disabled"<<id<<std::endl;
    } else {
        vplDecEnc.encoders_[id].isStillGoing = true;
        hasEncode = true;
    }

    bool mapped = false;
    while (decoder.isStillGoing) {

#ifdef MEASURE_TIME
       auto now = std::chrono::steady_clock::now();
#endif

        vplSurf = {};
        auto sts = vplDecEnc.DecodeOneFrame(id, vplSurf);

        CHECK_STS(sts, "DecodeOneFrame fail");
        if (!vplSurf.surface) {
            std::cout<<__func__<<" get null outputsurface !"<<std::endl;
            break;
        }
        decoder.framenum++;
        decoder.fpsRuler.PrintFPS(decoder.framenum, id);

        if (vplDecEnc.verbose) {
            std::cout<<"decoded frame "<<decoder.framenum<<std::endl;
        }
        mapped = false;
#if 1
        if (decoder.framenum % vplDecEnc.frame_skip == 0) {
            mfxStatus sts = vplSurf.surface->FrameInterface->Map(vplSurf.surface, MFX_MAP_WRITE);
            if (sts != MFX_ERR_NONE) {
                std::cout<<__func__<<" map outputsurface fail!"<<std::endl;
                break;
            }
            mapped = true;
            mfxFrameInfo *info = &vplSurf.surface->Info;
            mfxFrameData *data = &vplSurf.surface->Data;

            osvWrapper.yoloInfer(id, data->Pitch, info->Height, 
                    data->Y, result, decoder.framenum);
        }
#endif

        if (hasEncode) {
            if (result.size() > 0) {
                if (!mapped) {
                    mfxStatus sts = vplSurf.surface->FrameInterface->Map(vplSurf.surface, MFX_MAP_WRITE);
                    if (sts != MFX_ERR_NONE) {
                        std::cout<<__func__<<" map outputsurface fail!"<<std::endl;
                        break;
                    }
                    mapped = true;
                }

                mfxFrameInfo *info = &vplSurf.surface->Info;
                mfxFrameData *data = &vplSurf.surface->Data;
                for (auto &it : result) {
                    vplDecEnc.DrawBoundingBoxNV12(data->Y, data->Pitch, info->Height,
                            it.left, it.top, it.w, it.h, 2);
                }

                vplSurf.surface->FrameInterface->Unmap(vplSurf.surface);
            }

            sts = vplDecEnc.EncodeOneFrame(id, vplSurf, false);

            CHECK_STS(sts, "EncodeOneFrame fail");
        }
        if (mapped) {
            vplSurf.surface->FrameInterface->Unmap(vplSurf.surface);
            mapped = false;
        }
#ifdef MEASURE_TIME
       if (id == 1)  {
           auto last = std::chrono::steady_clock::now();
           const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(last - now);
           std::cout<<decoder.framenum<<" : "<<elapsed.count()<<std::endl;
       }
#endif

    }
    std::cout<<"pipeline "<<id<<" ends "<<". total decoded frame "<<decoder.framenum<<std::endl;
    return 0;
}

int VplDecEnc::RemoveEncoder(int id) {
    CHECK_ENC_ID(id);
    CHECK_DEC_ID(id);
    auto &encoder = encoders_[id];
    auto &decoder = decoders_[id];

    MFXVideoENCODE_Close(decoder.session);
    if (encoder.outputfile) {
        fclose(encoder.outputfile);
        encoder.outputfile = nullptr;
    }
    if (encoder.bitstream.Data) {
        free(encoder.bitstream.Data);
        encoder.bitstream.Data = nullptr;
        encoder.bitstream.DataOffset = 0;
        encoder.bitstream.MaxLength = 0;
    }
    encoders_.erase(id);
    return 0;
}


// Configure IO and start
int VplDecEnc::SetDecodeInput(int id, const char* filename) {
    CHECK_DEC_ID(id);
    FILE *f = fopen(filename, "rb");
    if (!f) {
        std::cout<<"error "<<__func__<<" line"<<__LINE__<<" open file " << filename<< " failed!" <<std::endl;
        return -1;
    }
    decoders_[id].inputfile = f;
    return 0;
}

int VplDecEnc::StartPipeline(int /*id*/) {
    return 0;
}

void VplDecEnc::DrawBoundingBoxNV12(unsigned char *nv12_data,
                         int nv12_pitch,
                         int nv12_height,
                         int box_x,
                         int box_y,
                         int box_w,
                         int box_h,
                         int thick)
{
    if (!nv12_data || nv12_pitch <= 0 || nv12_height <= 0 || thick <= 0) return;

    const int img_w = nv12_pitch;
    const int img_h = nv12_height;

    // Clamp box within image
    if (box_w <= 0 || box_h <= 0) return;
    int x0 = std::max(0, box_x);
    int y0 = std::max(0, box_y);
    int x1 = std::min(img_w - 1, box_x + box_w - 1);
    int y1 = std::min(img_h - 1, box_y + box_h - 1);
    if (x0 > x1 || y0 > y1) return;

    // Thickness clamp
    thick = std::max(1, thick);
    int tH = std::min(thick, y1 - y0 + 1);
    int tW = std::min(thick, x1 - x0 + 1);

    // Plane pointers
    unsigned char *Y  = nv12_data;
    unsigned char *UV = nv12_data + (size_t)nv12_pitch * (size_t)nv12_height;

    // Chosen outline color (BT.601 approx for pure red)
    const unsigned char Yc = 82;
    const unsigned char Uc = 90;
    const unsigned char Vc = 240;

    auto drawYRowRange = [&](int y, int x_begin, int x_end){
        if (y < 0 || y >= img_h) return;
        int xb = std::max(0, x_begin);
        int xe = std::min(img_w - 1, x_end);
        if (xb > xe) return;
        unsigned char *row = Y + (size_t)y * img_w;
        std::memset(row + xb, Yc, (size_t)(xe - xb + 1));
    };

    auto drawUVRowRange = [&](int y, int x_begin, int x_end){
        // Map Y row to UV row (4:2:0)
        int uv_row = y / 2;
        if (uv_row < 0 || uv_row >= img_h / 2) return;

        // UV columns: group by 2 pixels horizontally -> each chroma sample is 2 bytes (U,V)
        int xb = std::max(0, x_begin);
        int xe = std::min(img_w - 1, x_end);
        if (xb > xe) return;

        // Align to chroma sample boundaries
        int uv_col_start = (xb / 2) * 2;
        int uv_col_end   = ((xe / 2) * 2);
        unsigned char *row = UV + (size_t)uv_row * img_w;

        // Fill [uv_col_start .. uv_col_end] stepping by 2 (U,V pairs)
        for (int c = uv_col_start; c <= uv_col_end; c += 2) {
            row[c + 0] = Uc;  // U
            row[c + 1] = Vc;  // V
        }
    };

    // -------- Horizontal lines (top and bottom) --------
    // Top band: y in [y0 .. y0 + tH - 1]
    for (int dy = 0; dy < tH; ++dy) {
        int y = y0 + dy;
        drawYRowRange(y, x0, x1);
        drawUVRowRange(y, x0, x1);

        // Also update the neighboring Y row within the same chroma block to reinforce color
        // (since one UV row covers two Y rows). If y is odd, update y-1; if y is even, update y+1.
        int y_pair = (y % 2 == 0) ? (y + 1) : (y - 1);
        drawYRowRange(y_pair, x0, x1);
    }

    // Bottom band: y in [y1 - tH + 1 .. y1]
    for (int dy = 0; dy < tH; ++dy) {
        int y = y1 - dy;
        drawYRowRange(y, x0, x1);
        drawUVRowRange(y, x0, x1);

        int y_pair = (y % 2 == 0) ? (y + 1) : (y - 1);
        drawYRowRange(y_pair, x0, x1);
    }

    // -------- Vertical lines (left and right) --------
    // We draw columns x in [x0 .. x0 + tW - 1] and x in [x1 - tW + 1 .. x1] for all y in [y0 .. y1].
    auto drawYCol = [&](int x, int y_begin, int y_end){ 
        int yb = std::max(0, y_begin);
        int ye = std::min(img_h - 1, y_end);
        if (yb > ye) return;
        for (int y = yb; y <= ye; ++y) {
            Y[(size_t)y * img_w + x] = Yc;
        }
    };

    auto drawUVCol = [&](int x, int y_begin, int y_end){
        // Map x to UV column (2-pixel groups)
        int uv_col = (x / 2) * 2;
        if (uv_col < 0 || uv_col + 1 >= img_w) return;
        int yb = std::max(0, y_begin);
        int ye = std::min(img_h - 1, y_end);
        if (yb > ye) return;

        // For all Y rows in [yb..ye], set UV at uv_row = y/2
        for (int y = yb; y <= ye; ++y) {
            int uv_row = y / 2;
            unsigned char *row = UV + (size_t)uv_row * img_w;
            row[uv_col + 0] = Uc;
            row[uv_col + 1] = Vc;
        }
    };

    // Left band
    for (int dx = 0; dx < tW; ++dx) {
        int x = x0 + dx;
        drawYCol(x, y0, y1);
        drawUVCol(x, y0, y1);

        // Reinforce neighboring chroma horizontally (optional: affects very thin vertical lines)
        int x_pair = (x % 2 == 0) ? (x + 1) : (x - 1);
        drawYCol(x_pair, y0, y1);
    }

    // Right band
    for (int dx = 0; dx < tW; ++dx) {
        int x = x1 - dx;
        drawYCol(x, y0, y1);
        drawUVCol(x, y0, y1);

        int x_pair = (x % 2 == 0) ? (x + 1) : (x - 1);
        drawYCol(x_pair, y0, y1);
    }
}
