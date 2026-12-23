#!/bin/bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#
# Builds and installs live555 (LGPL-3.0-or-later, http://www.live555.com/liveMedia/)
# from a CMake-enabled community mirror, pinned to a known commit.
set -euo pipefail

LIVE555_COMMIT="a296421501abd6a34e112d2c19744672758df867"
LIVE555_DIR="live555-$LIVE555_COMMIT"

sudo apt install -y wget unzip cmake build-essential libssl-dev

rm -rf "$LIVE555_DIR"
wget -c -O "live555-$LIVE555_COMMIT.zip" "https://github.com/k0zmo/live555/archive/$LIVE555_COMMIT.zip"
unzip -q "live555-$LIVE555_COMMIT.zip"
cd "$LIVE555_DIR"
mkdir build
cd build
cmake ../ -DBUILD_SHARED_LIBS=true
make
sudo make install
