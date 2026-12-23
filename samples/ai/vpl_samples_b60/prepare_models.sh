#!/bin/bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#
# Downloads the public YOLO11s and FastReID (market_bot_R50) models from their
# upstream sources and converts them to OpenVINO IR under assets/. The models are
# not redistributed in this repository; review the upstream licenses before use:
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

YOLO_OUT="$SCRIPT_DIR/assets/yolov11/yolov11sint8"
FASTREID_OUT="$SCRIPT_DIR/assets/fast-reid/market_bot_r50"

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

# NCWH layout and 128x384 size must match openvino_fastreid.cpp; dynamic batch enables batched inference.
example = torch.zeros(1, 3, 128, 384)
variants = {
    "fp16": ov.PartialShape([1, 3, 128, 384]),
    "fp16-dynamic": ov.PartialShape([ov.Dimension(1, 20), 3, 128, 384]),
}
fp16_models = {}
for name, shape in variants.items():
    ov_model = ov.convert_model(model, example_input=example, input=[shape])
    os.makedirs(os.path.join(out_dir, name), exist_ok=True)
    path = os.path.join(out_dir, name, "market_bot_r50.xml")
    ov.save_model(ov_model, path, compress_to_fp16=True)
    fp16_models[name] = ov_model
    print(f"Saved {path}")

if not calib_dir:
    print("CALIB_DIR not set; skipping INT8 FastReID quantization.")
    sys.exit(0)

import cv2
import nncf

files = sorted(f for ext in ("jpg", "jpeg", "png") for f in glob.glob(os.path.join(calib_dir, f"*.{ext}")))
if not files:
    sys.exit(f"No calibration images found in {calib_dir}")

def preprocess(path):
    # BGR crop resized to 128x384, as produced by SurfaceCrop + the NV12->BGR PrePostProcessor.
    img = cv2.resize(cv2.imread(path), (128, 384))
    return img.transpose(2, 1, 0)[None].astype(np.float32)  # HWC -> NCWH

dataset = nncf.Dataset(files, preprocess)
for name, ov_model in fp16_models.items():
    q_model = nncf.quantize(ov_model, dataset, subset_size=min(300, len(files)))
    int8_name = name.replace("fp16", "int8")
    os.makedirs(os.path.join(out_dir, int8_name), exist_ok=True)
    path = os.path.join(out_dir, int8_name, "market_bot_r50.xml")
    ov.save_model(q_model, path)
    print(f"Saved {path} ({len(files)} calibration images)")
EOF

deactivate
echo "==> Models ready:"
find "$YOLO_OUT" "$FASTREID_OUT" -name '*.xml'
