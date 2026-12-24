# VPL-OV BKC

## 1. Summary

This document describes the runtime environment, software dependencies, and configuration process for the
`vpl_samples` sample program, and guides users through sample deployment and execution.

Project overview:

- The project implements video decoding/encoding with oneVPL and inference with OpenVINO.
- The pipeline includes decode (local H.264 stream) + YOLO11s (GPU) + FastReID (NPU) + encode (H.265 video stream + image saving).

## 2. Environment

- Platform: ARL-H 225H
- OS: Ubuntu 24.04
- Kernel: 6.14.0-37

## 3. Configuration

### 3.1 OS Installation

Install the Ubuntu 24.04.3 LTS operating system. A clean system environment is recommended, followed by basic system updates.

### 3.2 Driver Installation

- GPU: <https://dgpu-docs.intel.com/driver/client/overview.html>
- NPU: <https://github.com/intel/linux-npu-driver/releases>

After driver installation, reboot the system to ensure the drivers take effect.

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
cd edge-developer-kit-reference-scripts/samples/ai/vpl_samples
```

The structure is as follows:

```text
vpl_samples
├── multi_dec_infer_enc
│   ├── 1080p.h264                  --> Default test file
│   ├── build.sh                    --> Build script
│   ├── CMakeLists.txt
│   ├── featurelibrary.cpp          --> FastReID output. Writes to memory and is called when VERBOSE is enabled to validate FastReID output.
│   ├── featurelibrary.h
│   ├── multi_dec_infer_enc.cpp     --> Program main entry point. Builds the multi-stream pipeline.
│   ├── openvino_infer_wrapper.cpp  --> OpenVINO inference wrapper
│   ├── openvino_infer_wrapper.h
│   ├── README.md                   --> Documentation file. Important notes are included here.
│   ├── vpldecenc.cpp               --> oneVPL decoding and encoding implementation
│   └── vpldecenc.h
├── prepare_models.sh               --> Downloads and converts the open-source models
├── README.md
└── setva.sh                        --> Sets environment variables to ensure decoding and encoding work properly.
```

#### Model Preparation

The YOLO11s and FastReID models are open-source third-party models and are **not** distributed with this repository.
`prepare_models.sh` downloads them from the upstream projects and converts them to OpenVINO IR in a local Python
virtual environment (`.venv-models/`):

| Model | Source | License | Output |
|-------|--------|---------|--------|
| YOLO11s (INT8) | [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics) | AGPL-3.0 | `yolov11/yolov11sint8/yolo11s.xml` |
| FastReID market_bot_R50 (FP16) | [JDAI-CV/fast-reid](https://github.com/JDAI-CV/fast-reid) | Apache-2.0 | `fast-reid/fp16/market_bot_r50.xml` |
| FastReID market_bot_R50 (INT8, optional) | [JDAI-CV/fast-reid](https://github.com/JDAI-CV/fast-reid) | Apache-2.0 | `fast-reid/int8/market_bot_r50_int8.xml` |

Review the upstream licenses before using or redistributing these models.

```bash
sudo apt install python3-venv git curl -y
./prepare_models.sh
```

The optional INT8 FastReID model requires calibration images (person crops). Collect them from your own video using
the FP16 model (see [3.9](#39-sample-execution)), then re-run the script:

```bash
cd multi_dec_infer_enc
SAVE_JPG=true ./multi_dec_infer_enc ../yolov11/yolov11sint8/yolo11s.xml ../fast-reid/fp16/market_bot_r50.xml 1
mkdir -p /tmp/reid_calib && mv /tmp/pic*.jpg /tmp/reid_calib/
cd .. && CALIB_DIR=/tmp/reid_calib ./prepare_models.sh
```

### 3.7 Sample Build

```bash
source setva.sh
cd multi_dec_infer_enc
./build.sh
```

The output should end with:

```text
...
[100%] Linking CXX executable multi_dec_infer_enc
[100%] Built target multi_dec_infer_enc
```

### 3.8 Prepare Test Files

The sample code includes a default test file (`multi_dec_infer_enc/1080p.h264`, raw 1920x1080 H.264 stream) with a
single person. Use the following method to generate your own test file:

```bash
sudo apt install ffmpeg -y

# Extract the full stream from an H.264 MP4 to a raw H.264 stream
ffmpeg -i test-people-2.mp4 -c copy -bsf:v h264_mp4toannexb test-people-2.h264

# Extract a 30-second segment from an H.265 MP4 to a raw H.265 stream
ffmpeg -ss 00:01:00 -i test-people-2.mp4 -t 00:00:30 -c copy -bsf:v hevc_mp4toannexb test-people-2.h265
```

### 3.9 Sample Execution

```bash
source ../setva.sh
./multi_dec_infer_enc ../yolov11/yolov11sint8/yolo11s.xml ../fast-reid/fp16/market_bot_r50.xml 10
# or, with the optional INT8 FastReID model:
./multi_dec_infer_enc ../yolov11/yolov11sint8/yolo11s.xml ../fast-reid/int8/market_bot_r50_int8.xml 10
```

#### Environment Variables and Configuration

| Variable | Description | Example |
|----------|-------------|---------|
| `VERBOSE=true` | Verbose logging | `VERBOSE=true ./multi_dec_infer_enc ...` |
| `SAVE_JPG=true` | YOLO ROI visualization. Files are stored as `/tmp/pic*.jpg`. | `SAVE_JPG=true ./multi_dec_infer_enc ...` |
| `NO_FASTREID=true` | Pipeline customization: exclude FastReID | `NO_FASTREID=true ./multi_dec_infer_enc ...` |

## 4. License

The sample source code is licensed under the [Apache License 2.0](../../../LICENSE).
`ALIGN16`, `ReadEncodedStream()` and `WriteEncodedStream()` in `vpldecenc.cpp` are adapted from the
[oneVPL examples](https://github.com/intel/libvpl) (MIT License).

The following third-party components are downloaded at setup time and are **not** distributed with this repository.
They are subject to their own licenses, which you must review and comply with:

| Component | Source | License |
|-----------|--------|---------|
| YOLO11s model | [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics) | AGPL-3.0 |
| FastReID source and market_bot_R50 weights | [JDAI-CV/fast-reid](https://github.com/JDAI-CV/fast-reid) | Apache-2.0 |
| COCO128 calibration dataset (YOLO INT8 export) | [Ultralytics](https://docs.ultralytics.com/datasets/detect/coco/) | CC-BY-4.0 |
