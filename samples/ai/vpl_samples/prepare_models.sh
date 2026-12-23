#!/bin/bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#
# Downloads the public YOLO11s and FastReID (market_bot_R50) models from their
# upstream sources and converts them to OpenVINO IR. The models are not
# redistributed in this repository; review the upstream licenses before use:
#   YOLO11  : https://github.com/ultralytics/ultralytics (AGPL-3.0)
#   FastReID: https://github.com/JDAI-CV/fast-reid       (Apache-2.0)
#
# Usage:
#   ./prepare_models.sh
#   CALIB_DIR=/path/to/person/crops ./prepare_models.sh   # also build INT8 FastReID

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${VENV_DIR:-$SCRIPT_DIR/.venv-models}"
CACHE_DIR="$SCRIPT_DIR/.model_cache"
CALIB_DIR="${CALIB_DIR:-}"

OPENVINO_VERSION="2025.4.0"
NNCF_VERSION="2.19.0"
ULTRALYTICS_VERSION="8.3.142"
FASTREID_TAG="v1.3.0"
FASTREID_WEIGHTS_URL="https://github.com/JDAI-CV/fast-reid/releases/download/v0.1.1/market_bot_R50.pth"

YOLO_OUT="$SCRIPT_DIR/yolov11/yolov11sint8"
FASTREID_OUT="$SCRIPT_DIR/fast-reid"

mkdir -p "$CACHE_DIR"

echo "==> Setting up Python environment in $VENV_DIR"
if [[ ! -d "$VENV_DIR" ]]; then
    python3 -m venv "$VENV_DIR"
fi
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
pip install --quiet --upgrade pip
pip install --quiet torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
pip install --quiet "openvino==$OPENVINO_VERSION" "nncf==$NNCF_VERSION" "ultralytics==$ULTRALYTICS_VERSION" \
    yacs termcolor tabulate

echo "==> Exporting YOLO11s (INT8) to OpenVINO IR"
pushd "$CACHE_DIR" > /dev/null
yolo export model=yolo11s.pt format=openvino imgsz=640 int8=True data=coco128.yaml
mkdir -p "$YOLO_OUT"
cp yolo11s_int8_openvino_model/yolo11s.{xml,bin} yolo11s_int8_openvino_model/metadata.yaml "$YOLO_OUT/"
popd > /dev/null

echo "==> Fetching FastReID $FASTREID_TAG source and market_bot_R50 weights"
if [[ ! -d "$CACHE_DIR/fast-reid" ]]; then
    git clone --quiet --depth 1 --branch "$FASTREID_TAG" \
        https://github.com/JDAI-CV/fast-reid.git "$CACHE_DIR/fast-reid"
fi
if [[ ! -f "$CACHE_DIR/market_bot_R50.pth" ]]; then
    curl -fL --retry 3 -o "$CACHE_DIR/market_bot_R50.pth" "$FASTREID_WEIGHTS_URL"
fi

echo "==> Converting FastReID to OpenVINO IR"
python3 - "$CACHE_DIR/fast-reid" "$CACHE_DIR/market_bot_R50.pth" "$FASTREID_OUT" "$CALIB_DIR" <<'EOF'
import glob, os, sys
import numpy as np
import torch
import openvino as ov

fastreid_dir, weights, out_dir, calib_dir = sys.argv[1:5]
sys.path.insert(0, fastreid_dir)
from fastreid.config import get_cfg
from fastreid.modeling.meta_arch import build_model

cfg = get_cfg()
cfg.merge_from_file(os.path.join(fastreid_dir, "configs/Market1501/bagtricks_R50.yml"))
cfg.MODEL.BACKBONE.PRETRAIN = False
cfg.MODEL.DEVICE = "cpu"
model = build_model(cfg)
state = torch.load(weights, map_location="cpu", weights_only=True)["model"]
# The v0.1.1 checkpoint predates the v1.x head layout: remap BNNeck keys, drop the training classifier.
model.pixel_mean.copy_(state.pop("pixel_mean"))
model.pixel_std.copy_(state.pop("pixel_std"))
state.pop("heads.classifier.weight")
state = {k.replace("heads.bnneck.", "heads.bottleneck.0."): v for k, v in state.items()}
missing, unexpected = model.load_state_dict(state, strict=False)
if unexpected or set(missing) != {"heads.weight"}:
    sys.exit(f"Unexpected FastReID checkpoint layout: missing={missing} unexpected={unexpected}")
model.eval()

# Shape and NCWH layout must match FASTREID_INPUT_* and the PrePostProcessor in openvino_infer_wrapper.cpp.
shape = [1, 3, 128, 384]
ov_model = ov.convert_model(model, example_input=torch.zeros(shape), input=[shape])
os.makedirs(os.path.join(out_dir, "fp16"), exist_ok=True)
ov.save_model(ov_model, os.path.join(out_dir, "fp16", "market_bot_r50.xml"), compress_to_fp16=True)
print(f"Saved {out_dir}/fp16/market_bot_r50.xml")

if not calib_dir:
    print("CALIB_DIR not set; skipping INT8 FastReID quantization.")
    sys.exit(0)

import cv2
import nncf

files = sorted(f for ext in ("jpg", "jpeg", "png") for f in glob.glob(os.path.join(calib_dir, f"*.{ext}")))
if not files:
    sys.exit(f"No calibration images found in {calib_dir}")

def preprocess(path):
    # Letterbox to 128x384 with 114 padding, as done in OpenvinoInferWrapper::FastReIDInfer.
    img = cv2.imread(path)
    tw, th = 128, 384
    r = min(tw / img.shape[1], th / img.shape[0])
    w, h = min(tw, round(img.shape[1] * r)), min(th, round(img.shape[0] * r))
    canvas = np.full((th, tw, 3), 114, np.uint8)
    top, left = (th - h) // 2, (tw - w) // 2
    canvas[top:top + h, left:left + w] = cv2.resize(img, (w, h))
    return canvas.transpose(2, 1, 0)[None].astype(np.float32)  # HWC -> NCWH

dataset = nncf.Dataset(files, preprocess)
q_model = nncf.quantize(ov.convert_model(model, example_input=torch.zeros(shape), input=[shape]),
                        dataset, subset_size=min(300, len(files)))
os.makedirs(os.path.join(out_dir, "int8"), exist_ok=True)
ov.save_model(q_model, os.path.join(out_dir, "int8", "market_bot_r50_int8.xml"))
print(f"Saved {out_dir}/int8/market_bot_r50_int8.xml ({len(files)} calibration images)")
EOF

deactivate
echo "==> Models ready:"
find "$YOLO_OUT" "$FASTREID_OUT" -name '*.xml'
