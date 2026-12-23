# vpl_samples
libVPL multiple video decode, inference and encode samples

* Pipeline Overview  
By default, the pipeline includes Decode + YOLO + FastReid + Encode.  

## Environment
Platform: ARL-H  
OS: Ubuntu 24.04  
Kernel: 6.14.0-37  

## Install Driver
Follow the guide to install GPU and NPU driver.  
GPU: https://dgpu-docs.intel.com/driver/client/overview.html  
NPU: https://github.com/intel/linux-npu-driver/releases  

## Install software stack

Please reboot to ensure the entire software stack is correctly loaded.

### Media Stack
```bash
$wget https://github.com/intel/vpl-gpu-rt/releases/download/intel-onevpl-25.3.4/MediaStack.tar.gz
tar -xvf MediaStack.tar.gz
cd MediaStack
sudo ./install_media.sh
```
### Install Openvino runtime
```bash
wget https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB
sudo apt-key add GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB
echo "deb https://apt.repos.intel.com/openvino ubuntu20 main" | sudo tee /etc/apt/sources.list.d/intel-openvino.list
echo "deb https://apt.repos.intel.com/openvino ubuntu22 main" | sudo tee /etc/apt/sources.list.d/intel-openvino.list
echo "deb https://apt.repos.intel.com/openvino ubuntu24 main" | sudo tee /etc/apt/sources.list.d/intel-openvino.list
sudo apt update
apt-cache search openvino
sudo apt install openvino-2025.4.0
```

### Install OpenCL GPU runtime
```bash
sudo apt update
sudo apt install ocl-icd-opencl-dev opencl-headers

# TBD

```

## Build multi_dec_infer_enc sample 

```bash
$source /opt/intel/openvino_2025/setupvars.sh
$cd multi_dec_infer_enc 
$./build.sh
```

## Prepare the CNN models(public) and h264 file.
The models are not distributed with this repository. `prepare_models.sh` downloads them from the
upstream projects and converts them to OpenVINO IR in a local Python virtual environment:

| Model | Source | License | Output |
|-------|--------|---------|--------|
| YOLO11s (INT8) | [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics) | AGPL-3.0 | `yolov11/yolov11sint8/yolo11s.xml` |
| FastReID market_bot_R50 (FP16) | [JDAI-CV/fast-reid](https://github.com/JDAI-CV/fast-reid) | Apache-2.0 | `fast-reid/fp16/market_bot_r50.xml` |
| FastReID market_bot_R50 (INT8, optional) | as above | Apache-2.0 | `fast-reid/int8/market_bot_r50_int8.xml` |

Review the upstream licenses before using or redistributing these models.

```bash
$sudo apt install python3-venv git curl
$cd vpl_samples
$./prepare_models.sh
```

The INT8 FastReID model needs calibration images (person crops). Collect them from your own video
with the FP16 model, then re-run the script:

```bash
$cd multi_dec_infer_enc
$SAVE_JPG=true ./multi_dec_infer_enc ../yolov11/yolov11sint8/yolo11s.xml ../fast-reid/fp16/market_bot_r50.xml 1
$mkdir -p /tmp/reid_calib && mv /tmp/pic*.jpg /tmp/reid_calib/
$cd .. && CALIB_DIR=/tmp/reid_calib ./prepare_models.sh
```

```bash
$sudo apt install ffmpeg

eg:

$ffmpeg -i test-people-2.mp4 -c copy -bsf:v h264_mp4toannexb test-people-2.h264
or
$ffmpeg -ss 00:01:00 -i test-people-2.mp4 -t 00:00:30 -c copy -bsf:v hevc_mp4toannexb test-people-2.h265
```


## Run
```bash
$./multi_dec_infer_enc ../yolov11/yolov11sint8/yolo11s.xml ../fast-reid/fp16/market_bot_r50.xml 10
# or, with the optional INT8 FastReID model:
$./multi_dec_infer_enc ../yolov11/yolov11sint8/yolo11s.xml ../fast-reid/int8/market_bot_r50_int8.xml 10
```
* Environment Variables & Configuration  
    * Verbose Logging:  
    Enable detailed logs: VERBOSE=true ./multi_dec_infer_enc xx
    * YOLO ROI Visualization:  
    To save detection ROIs as images: SAVE_JPG=true ./multi_dec_infer_enc xx (Files are stored as /tmp/pic*.jpg).  
    * Pipeline Customization:  
    Excluding FastReid: NO_FASTREID=true ./multi_dec_infer_enc xx

