# FastReID OpenVINO INT8 Quantization Tool

This tool converts an **FP16 OpenVINO IR model exported from FastReID** to an **INT8 OpenVINO IR model** using
**NNCF Post-Training Quantization (PTQ)**, without retraining.

The original FastReID model is a `.pth` checkpoint. It is exported to ONNX with FastReID's `onnx_export.py`, converted
to an FP16 OpenVINO IR with the OpenVINO `ovc` tool, and then quantized to INT8. This flow applies to common FastReID
models (e.g. ResNet50 / AGW).

> **Recommended:** use [`prepare_models.sh`](../../../prepare_models.sh) in the sample root, which downloads
> `market_bot_R50`, converts it directly from PyTorch, and optionally quantizes it.
> The `market_bot_R50.pth` release checkpoint uses an older head layout than FastReID v1.x: exporting it with
> `onnx_export.py` silently skips the BNNeck weights. `prepare_models.sh` remaps those keys.

------

## Overview

### Input

- **FP16 OpenVINO IR model** (`.xml` + `.bin`)
- **Calibration image directory** of person crops (only images are used, labels are not required)

### Output

- **INT8 OpenVINO IR model** (`.xml` + `.bin`)

------

## FastReID Environment Setup

```bash
git clone https://github.com/JDAI-CV/fast-reid.git
python3 -m venv venv
source venv/bin/activate

pip install -r fast-reid/docs/requirements.txt
pip install fastreid --no-deps
pip install torch torchvision onnxoptimizer onnxscript onnxsim openvino nncf opencv-python
```

------

## Model Conversion Flow

The quantization script **requires an FP16 OpenVINO IR model** as input. The recommended flow is:

### 1. PTH → ONNX (official FastReID export)

> Note: `MODEL.DEVICE` must be set to `cpu`.

```bash
python fast-reid/tools/deploy/onnx_export.py \
  --config-file fast-reid/configs/Market1501/bagtricks_R50.yml \
  --name market_bot_r50 \
  --output onnx \
  --opts \
    MODEL.WEIGHTS market_bot_R50.pth \
    MODEL.DEVICE cpu
```

### 2. ONNX FP32 → OpenVINO IR FP16

Fix the model input shape at this stage (recommended). The sample expects NCWH layout with W=128, H=384:

```bash
# Static batch
ovc onnx/market_bot_r50.onnx --input [1,3,128,384] --output_model fp16/ --compress_to_fp16 True
# Dynamic batch (enables batched inference in the sample)
ovc onnx/market_bot_r50.onnx --input [1..20,3,128,384] --output_model fp16-dynamic/ --compress_to_fp16 True
```

For dynamic-batch models whose internal `Reshape` nodes have a hard-coded batch of 1 (e.g. attention blocks in AGW),
run `batch_reshape.py` before quantization:

```bash
python batch_reshape.py -m fp16-dynamic/model.xml -o fp16-dynamic-fixed/model.xml
```

------

## Calibration Data

Use a directory of person crop images (`*.jpg`). You can collect crops from your own videos with the sample's
`SAVE_JPG=true` option (images are written to `multi_dec_infer_enc/jpg/`).

> Public ReID datasets such as Market-1501 and MSMT17 are licensed for **non-commercial research use only**.
> Obtain them from their official sources and check that your use complies with their terms.

------

## Usage

```bash
python fastreid_quantization.py \
  --model fp16/market_bot_r50.xml \
  --output int8/market_bot_r50.xml \
  --data /path/to/person_crops \
  --subset-size 300
```

| Parameter       | Description                              |
| --------------- | ---------------------------------------- |
| `-m, --model`   | Input FP16 OpenVINO IR model (`.xml`)    |
| `-o, --output`  | Output INT8 OpenVINO IR model (`.xml`)   |
| `-d, --data`    | Calibration image directory              |
| `--subset-size` | Number of calibration images (default: 300) |

------

## Quantization Strategy

- Method: **NNCF Post-Training Quantization**
- Quantization preset: `PERFORMANCE`
- **SmoothQuant** enabled with `smooth_quant_alpha = 0.5`

This configuration balances inference performance and accuracy for ReID workloads.

The resulting `.xml` + `.bin` files can be used directly with **OpenVINO Runtime** for INT8 inference.
