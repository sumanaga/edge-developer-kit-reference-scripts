# VPL-OV BKC

## 1. Summary

This document describes the runtime environment, software dependencies, and configuration process for the
`vpl_samples_b60` sample program, and guides users through sample deployment and execution.

Project overview:

- The project is implemented using oneVPL for codec processing and OpenVINO for inference.
- The pipeline includes decode (local file or RTSP H.264 stream) + YOLO11s (GPU) + FastReID (GPU) + JPEG encode (image saving).

## 2. Environment

- Platform: B60
- OS: Ubuntu 24.04
- Kernel: 6.14.0-37

## 3. Configuration

### 3.1 OS Installation

Install the Ubuntu 24.04.3 LTS operating system. A clean system environment is recommended, followed by basic system updates.

### 3.2 Driver Installation

GPU: <https://dgpu-docs.intel.com/driver/client/overview.html>

Reference script:

```bash
mkdir neo && cd neo
wget https://github.com/intel/intel-graphics-compiler/releases/download/v2.12.5/intel-igc-core-2_2.12.5+19302_amd64.deb
wget https://github.com/intel/intel-graphics-compiler/releases/download/v2.12.5/intel-igc-opencl-2_2.12.5+19302_amd64.deb
wget https://github.com/intel/compute-runtime/releases/download/25.22.33944.8/intel-ocloc-dbgsym_25.22.33944.8-0_amd64.ddeb
wget https://github.com/intel/compute-runtime/releases/download/25.22.33944.8/intel-ocloc_25.22.33944.8-0_amd64.deb
wget https://github.com/intel/compute-runtime/releases/download/25.22.33944.8/intel-opencl-icd-dbgsym_25.22.33944.8-0_amd64.ddeb
wget https://github.com/intel/compute-runtime/releases/download/25.22.33944.8/intel-opencl-icd_25.22.33944.8-0_amd64.deb
wget https://github.com/intel/compute-runtime/releases/download/25.22.33944.8/libigdgmm12_22.7.0_amd64.deb
wget https://github.com/intel/compute-runtime/releases/download/25.22.33944.8/libze-intel-gpu1-dbgsym_25.22.33944.8-0_amd64.ddeb
wget https://github.com/intel/compute-runtime/releases/download/25.22.33944.8/libze-intel-gpu1_25.22.33944.8-0_amd64.deb
sudo dpkg -i *.deb
```

After installation, run `clinfo` to verify the OpenCL driver version, then reboot the system to ensure the driver
takes effect.

### 3.3 Install Media Stack

```bash
wget https://github.com/intel/vpl-gpu-rt/releases/download/intel-onevpl-25.3.4/MediaStack.tar.gz
tar -xvf MediaStack.tar.gz
cd MediaStack
sudo ./install_media.sh
```

The output should be similar to the following:

```text
INFO... Install on Ubuntu ...
INFO... Media Stack installed successfully in /opt/intel/media!
INFO... Installing Config files...
INFO... The LIBVA_DRIVERS_PATH/LIBVA_DRIVER_NAME will be exported through /etc/profile.d/intel-media.(c)sh for intel media solution. Please reboot to make it effective.
INFO... Calling ldconfig after all user-space drivers and config files are in place...
INFO... Calling to ldconfig is done.
INFO... Package installation Done. Please Reboot.
```

### 3.4 Install OpenVINO Runtime

```bash
wget https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB
sudo apt-key add GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB
echo "deb https://apt.repos.intel.com/openvino ubuntu24 main" | sudo tee /etc/apt/sources.list.d/intel-openvino.list
sudo apt update
apt-cache search openvino
sudo apt install openvino-2025.4.0 -y
```

> **Note:** If the download fails during installation due to network issues, refer to other installation methods on the
> [OpenVINO official website](https://docs.openvino.ai/2025/get-started/install-openvino/install-openvino-archive-linux.html).

### 3.5 Install OpenCL and OpenCV Dependencies

```bash
sudo apt update
sudo apt install ocl-icd-opencl-dev opencl-headers libopencv-dev -y
```

### 3.6 Sample Code

```bash
git clone https://github.com/intel/edge-developer-kit-reference-scripts.git
cd edge-developer-kit-reference-scripts/samples/ai/vpl_samples_b60
```

The structure is as follows:

```text
vpl_samples_b60
├── assets
│   └── 1080p.h264                      --> Test video (models are generated here by prepare_models.sh)
├── LICENSE
├── multi_dec_infer_enc
│   ├── build.sh                        --> Build script
│   ├── CMakeLists.txt
│   ├── featurelibrary.cpp
│   ├── featurelibrary.h
│   ├── fileinput.txt                   --> Example input.txt for local video files
│   ├── jpeg_encoder.cpp                --> JPEG encoder
│   ├── jpeg_encoder.h
│   ├── multi_dec_infer_enc.cpp         --> Program main entry point. Builds the multi-stream pipelines.
│   ├── openvino_base.cpp               --> OpenVINO inference base wrapper
│   ├── openvino_base.h
│   ├── openvino_fastreid.cpp           --> OpenVINO FastReID inference wrapper
│   ├── openvino_fastreid.h
│   ├── openvino_yolo.cpp               --> OpenVINO YOLO inference wrapper
│   ├── openvino_yolo.h
│   ├── README.md                       --> Build and usage notes
│   ├── rtsp                            --> live555 RTSP stream pulling wrapper
│   │   ├── CMakeLists.txt
│   │   ├── LICENSES                    --> GNU LGPL/GPL v3 texts for the live555-derived files
│   │   ├── include
│   │   │   ├── bitstream_file_reader.h
│   │   │   ├── bitstream_reader.h
│   │   │   ├── bitstream_rtsp_reader.h
│   │   │   └── buffer_sink.h
│   │   └── src
│   │       ├── bitstream_file_reader.cpp
│   │       ├── bitstream_reader.cpp
│   │       ├── bitstream_rtsp_reader.cpp
│   │       ├── buffer_sink.cpp
│   │       ├── rtsp_client_deamon.cpp
│   │       └── test_rtsp_client.cpp
│   ├── rtspinput.txt                   --> Example input.txt for RTSP stream pulling
│   ├── surface_crop.cpp                --> ROI surface cropping wrapper
│   ├── surface_crop.h
│   ├── vpldecenc.cpp                   --> Decoding and main-thread RunPipeline implementation
│   └── vpldecenc.h
├── prepare_models.sh                   --> Downloads and converts the open-source models
├── README.md
├── scripts
│   ├── gpu_query.sh                    --> Queries GPU devices (sysfs, lspci, clinfo)
│   ├── live555_install.sh              --> Installs the live555 dependency
│   └── setva.sh                        --> Sets environment variables to ensure decoding and encoding work properly
└── tools
    ├── convert
    │   ├── fast-reid                   --> FastReID ONNX/IR export and INT8 quantization
    │   │   ├── batch_reshape.py
    │   │   ├── fastreid_quantization.py
    │   │   └── README.md
    │   └── yolov11                     --> YOLO11 OpenVINO export and INT8 quantization
    │       ├── README.md
    │       ├── requirements.txt
    │       └── yolov11_quantization.py
    └── query_device                    --> Lists OpenVINO devices and their properties
        ├── build.sh
        ├── CMakeLists.txt
        ├── query_device.cpp
        ├── query_device.py
        └── README.md
```

#### Model Preparation

The YOLO11s and FastReID models are open-source third-party models and are **not** distributed with this repository.
`prepare_models.sh` downloads them from the upstream projects and converts them to OpenVINO IR under `assets/`, using a
local Python virtual environment (`.venv-models/`):

| Model | Source | License | Output |
|-------|--------|---------|--------|
| YOLO11s (INT8) | [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics) | AGPL-3.0 | `assets/yolov11/yolov11sint8/yolo11s.xml` |
| FastReID market_bot_R50 (FP16, static / dynamic batch) | [JDAI-CV/fast-reid](https://github.com/JDAI-CV/fast-reid) | Apache-2.0 | `assets/fast-reid/market_bot_r50/fp16[-dynamic]/market_bot_r50.xml` |
| FastReID market_bot_R50 (INT8, optional) | [JDAI-CV/fast-reid](https://github.com/JDAI-CV/fast-reid) | Apache-2.0 | `assets/fast-reid/market_bot_r50/int8[-dynamic]/market_bot_r50.xml` |

Review the upstream licenses before using or redistributing these models.

```bash
sudo apt install python3-venv git curl -y
./prepare_models.sh
```

The optional INT8 FastReID models require calibration images (person crops). Collect them from your own video with
`SAVE_JPG=true` using the FP16 model (see [3.9](#39-sample-execution)), then re-run the script:

```bash
CALIB_DIR=multi_dec_infer_enc/jpg ./prepare_models.sh
```

The scripts in [tools/convert](tools/convert) offer additional export and quantization options.

### 3.7 Sample Build

```bash
cd scripts
./live555_install.sh                 # Run only once; installs live555 (LGPL-3.0)
cd ..
source /opt/intel/openvino_2025/setupvars.sh
source scripts/setva.sh
cd multi_dec_infer_enc
./build.sh
```

The output should end with:

```text
...
[100%] Linking CXX executable multi_dec_infer_enc
[100%] Built target multi_dec_infer_enc
```

`build.sh` also creates `cache_dir/` (OpenVINO kernel cache, shortens the first inference) and `jpg/` (JPEG output).

### 3.8 Prepare Test Files

The sample code includes a default test file (`assets/1080p.h264`, raw 1920x1080 H.264 stream) with one person. Use
the following method to generate your own test file:

```bash
sudo apt install ffmpeg -y

# Extract the full stream from an H.264 MP4 to a raw H.264 stream
ffmpeg -i test-people-2.mp4 -c copy -bsf:v h264_mp4toannexb test-people-2.h264

# Extract a 30-second segment from an H.265 MP4 to a raw H.265 stream
ffmpeg -ss 00:01:00 -i test-people-2.mp4 -t 00:00:30 -c copy -bsf:v hevc_mp4toannexb test-people-2.h265
```

### 3.9 Sample Execution

Run from the `multi_dec_infer_enc` directory:

```bash
source /opt/intel/openvino_2025/setupvars.sh
source ../scripts/setva.sh
```

Usage:

```text
./multi_dec_infer_enc yolov11s.xml fastreid.xml pipeline_num [gpu_id] [gpu_num] [group_max_size]
```

| Parameter | Description |
|-----------|-------------|
| `yolov11s.xml` | YOLO11s OpenVINO IR path |
| `fastreid.xml` | FastReID OpenVINO IR path |
| `pipeline_num` | Total number of video streams |
| `gpu_id` | Optional. First GPU to use. Default `0` (`/dev/dri/renderD128`); `1` is `/dev/dri/renderD129` |
| `gpu_num` | Optional. Number of GPUs to use. Default `1` |
| `group_max_size` | Optional. Maximum number of streams per group. Default `10`. The streams in each group share one VplDecEnc instance, OpenVINO compiled model, and VA Display handle. |

Input streams:

- By default, every stream decodes `../assets/1080p.h264`.
- To test other videos, create `input.txt` in the current directory with one video file path or RTSP URL per line
  (see `fileinput.txt` and `rtspinput.txt`). If there are fewer lines than pipelines, the entries are reused.

Examples:

```bash
# 10-channel video processing on GPU 0 (/dev/dri/renderD128)
./multi_dec_infer_enc ../assets/yolov11/yolov11sint8/yolo11s.xml ../assets/fast-reid/market_bot_r50/fp16-dynamic/market_bot_r50.xml 10

# 10-channel video processing on GPU 1 (/dev/dri/renderD129)
./multi_dec_infer_enc ../assets/yolov11/yolov11sint8/yolo11s.xml ../assets/fast-reid/market_bot_r50/fp16-dynamic/market_bot_r50.xml 10 1

# 40-channel video processing on GPU 0 and GPU 1
./multi_dec_infer_enc ../assets/yolov11/yolov11sint8/yolo11s.xml ../assets/fast-reid/market_bot_r50/fp16-dynamic/market_bot_r50.xml 40 0 2
```

Replace `fp16-dynamic` with `int8-dynamic` to use the optional INT8 FastReID model, or with `fp16` / `int8` for a
static batch-1 model (batched FastReID inference is enabled only for dynamic-batch models).

#### Environment Variables and Configuration

| Variable | Description | Example |
|----------|-------------|---------|
| `VERBOSE=true` | Verbose logging | `VERBOSE=true ./multi_dec_infer_enc ...` |
| `SAVE_JPG=true` | Save detected ROIs as JPEG files to `jpg/pipe<xx>_frame<yy>_<zz>.jpg` | `SAVE_JPG=true ./multi_dec_infer_enc ...` |
| `NO_FASTREID=true` | Pipeline customization: exclude FastReID | `NO_FASTREID=true ./multi_dec_infer_enc ...` |
| `FRAME_SKIP=<n>` | Inference frame-skip interval | `FRAME_SKIP=2 ./multi_dec_infer_enc ...` |

## 4. License

The sample source code is licensed under the [Apache License 2.0](LICENSE), with the following exceptions:

- `multi_dec_infer_enc/rtsp/include/buffer_sink.h`, `multi_dec_infer_enc/rtsp/src/buffer_sink.cpp` and
  `multi_dec_infer_enc/rtsp/src/rtsp_client_deamon.cpp` are derived from the live555 `testRTSPClient.cpp` example and
  are licensed under the **GNU LGPL v3.0 or later** (see [multi_dec_infer_enc/rtsp/LICENSES](multi_dec_infer_enc/rtsp/LICENSES)).
- `ALIGN16` and `WriteEncodedStream()` in `vpldecenc.cpp` are adapted from the
  [oneVPL examples](https://github.com/intel/libvpl) (MIT License).
- The JPEG quantization helpers in `jpeg_encoder.cpp` are adapted from
  [libva-utils](https://github.com/intel/libva-utils) (MIT License).

The following third-party components are downloaded at setup time and are **not** distributed with this repository.
They are subject to their own licenses, which you must review and comply with:

| Component | Source | License |
|-----------|--------|---------|
| YOLO11s model | [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics) | AGPL-3.0 |
| FastReID source and market_bot_R50 weights | [JDAI-CV/fast-reid](https://github.com/JDAI-CV/fast-reid) | Apache-2.0 |
| COCO128 calibration dataset (YOLO INT8 export) | [Ultralytics](https://docs.ultralytics.com/datasets/detect/coco/) | CC-BY-4.0 |
| live555 streaming library | [live555.com](http://www.live555.com/liveMedia/) (via [k0zmo/live555](https://github.com/k0zmo/live555)) | LGPL-3.0-or-later |
