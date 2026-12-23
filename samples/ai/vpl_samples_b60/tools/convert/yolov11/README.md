# YOLO OpenVINO Export & INT8 Quantization (Static / Dynamic)

A single script, **`yolov11_quantization.py`**, exports YOLO models to OpenVINO IR with static or dynamic input shapes
and quantizes them to INT8.

> YOLO11 models and the Ultralytics package are licensed under **AGPL-3.0**
> ([ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)). Review the license before use.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Get the Model

```bash
wget https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt
```

If the model name is passed instead of a file (e.g. `-m yolo11s`), Ultralytics downloads it automatically.

------

## Parameters

```
usage: yolov11_quantization.py [-h]
    -m MODEL
    [--dynamic]
    [--imgsz IMGSZ]
    [--batch BATCH]
    [--data-url DATA_URL]
    [--export-fp32]
    [--export-fp16]
    [--fp32-to-int8]
    [--fp16-to-int8]
    [-o OUTPUT_DIR]
```

| Parameter | Description |
|-----------|-------------|
| `-m, --model` | Model path or name: a local `.pt` file, an OpenVINO model directory, or a model name (downloaded automatically) |
| `--dynamic` | Use dynamic input shape (N/H/W are `?`). Static shape by default |
| `--imgsz` | Input image size (default: 640) |
| `--batch` | Batch size (default: 1) |
| `--data-url` | Calibration dataset URL (default: COCO val2017) |
| `--export-fp32` | Export FP32 OpenVINO IR |
| `--export-fp16` | Export FP16 OpenVINO IR |
| `--fp32-to-int8` | Quantize the FP32 model to INT8 |
| `--fp16-to-int8` | Quantize the FP16 model to INT8 |
| `-o, --output_dir` | INT8 model output directory (default: `<model>_ov_<precision>_<shape>_int8`) |

------

## Examples

### Static shape

```bash
# Export FP32 OpenVINO model
python yolov11_quantization.py -m yolo11s --export-fp32
# Export FP16 OpenVINO model
python yolov11_quantization.py -m yolo11s --export-fp16
# FP32 -> INT8
python yolov11_quantization.py -m yolo11s --fp32-to-int8
# FP16 -> INT8 (recommended)
python yolov11_quantization.py -m yolo11s --fp16-to-int8
```

### Dynamic shape

```bash
# Export FP16 dynamic model
python yolov11_quantization.py -m yolo11s --dynamic --export-fp16
# FP16 dynamic model -> INT8
python yolov11_quantization.py -m yolo11s --dynamic --fp16-to-int8
```

### Local models

```bash
# Local .pt file
python yolov11_quantization.py -m ./weights/yolo11s.pt --fp16-to-int8
# Local OpenVINO model directory (skip export, quantize directly)
python yolov11_quantization.py -m ./yolo11s_ov_fp16_static/ --fp16-to-int8
# Custom output directory
python yolov11_quantization.py -m yolo11s --fp16-to-int8 -o ./output_int8
```

------

## Output Directory Naming

| Operation | Output directory |
|-----------|------------------|
| `--export-fp16` | `yolo11s_ov_fp16_static/` |
| `--dynamic --export-fp16` | `yolo11s_ov_fp16_dynamic/` |
| `--fp16-to-int8` | `yolo11s_ov_fp16_static_int8/` |
| `--dynamic --fp16-to-int8` | `yolo11s_ov_fp16_dynamic_int8/` |

------

## Dataset and Quantization Notes

- **COCO val2017** is used as the calibration dataset (downloaded automatically, ~1 GB). COCO images are subject to
  the [COCO terms of use](https://cocodataset.org/#termsofuse) and Flickr terms.
- Used only for **INT8 calibration**, not for training; no annotation files are required.
- Based on **NNCF Post-Training Quantization (PTQ)** with `QuantizationPreset.MIXED` to balance accuracy and performance.
- The detection-head post-processing subgraph (DFL + box decode) is kept in floating point to avoid accuracy loss.

