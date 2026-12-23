# vpl_samples_b60
libVPL multiple video decode, inference samples

See the [top-level README](../README.md) for the full setup guide.

* Pipeline Overview  
By default, the pipeline includes Decode + YOLO + FastReid + JPEG encode.  

## Environment
Platform: B60  
OS: Ubuntu 24.04  
Kernel: 6.14.0-37  

## Install Driver
GPU: https://dgpu-docs.intel.com/driver/client/overview.html  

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
The build.sh will create a cache_dir under current folder which will be used
as OpenVINO kernel cache to shorten the time of first inference.

## Prepare the CNN models (public) and h264 file
The models are not distributed with this repository. From the sample root:

```bash
./prepare_models.sh
```

The default test video is `assets/1080p.h264`. See [3.6 Model Preparation](../README.md#model-preparation) and
[3.8 Prepare Test Files](../README.md#38-prepare-test-files) in the top-level README.


## Run

```bash
Command:
multi_dec_infer_enc -h
Usage: ./multi_dec_infer_enc yolov11s.xml fastreid.xml pipeline_num [gpu_id] [gpu_num] [group_max_size]

pipeline_num: the total pipeline counts, also as the input channels.
gpu_id: optinal, default 0, GPU 0 :renderD128 and GPU 1 : renderD129.
gpu_num: optinal, default 1, how many GPU cards to be used in the application.
group_max_size: optinal, default is 10, divide pipeline_num into serveral groups, each group have max pipelines within the limitation of group_max_size.
```

```bash
$source ../scripts/setva.sh
$./multi_dec_infer_enc ../assets/yolov11/yolov11sint8/yolo11s.xml ../assets/fast-reid/market_bot_r50/fp16-dynamic/market_bot_r50.xml 30 0 1 6
```

* Environment Variables & Configuration  
    * Verbose Logging:  
    Enable detailed logs: VERBOSE=true ./multi_dec_infer_enc xx
    * YOLO ROI Visualization:  
    To save detection ROIs as images: SAVE_JPG=true ./multi_dec_infer_enc xx (Files are stored as jpg/pipe*_frame*_*.jpg).  
    * Pipeline Customization:  
    Excluding FastReid: NO_FASTREID=true ./multi_dec_infer_enc xx
    * GPU Device selection:
    By default, the first GPU "/dev/dri/renderD128" is used. Pass gpu_id (4th argument) to select another GPU.

