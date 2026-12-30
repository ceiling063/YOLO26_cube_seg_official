#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -f "$tmp/check" "$tmp/model.yaml"; rmdir "$tmp"' EXIT
g++ -O2 -std=c++17 -Iinclude tests/cpu_check.cpp src/{position,model_config,yolo_seg,sky_top}.cpp $(pkg-config --cflags --libs opencv4) -o "$tmp/check"
"$tmp/check" "$tmp/model.yaml"
