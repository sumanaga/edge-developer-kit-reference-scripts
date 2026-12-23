#!/bin/bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#
# Usage: source setva.sh
MEDIA_DIR=/opt/intel/media
export PATH=$MEDIA_DIR/bin:$PATH
export PKG_CONFIG_PATH=$MEDIA_DIR/lib64/pkgconfig/:$PKG_CONFIG_PATH
export LIBRARY_PATH=$MEDIA_DIR/lib64:$LIBRARY_PATH
export LIBVA_DRIVERS_PATH=$MEDIA_DIR/lib64
export LD_LIBRARY_PATH=$MEDIA_DIR/lib64:$LD_LIBRARY_PATH
export LIBVA_DRIVER_NAME=iHD
export LD_LIBRARY_PATH=/usr/local/lib/:$LD_LIBRARY_PATH

