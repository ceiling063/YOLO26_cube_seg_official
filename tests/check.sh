#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
bin=$(mktemp)
trap 'rm -f "$bin"' EXIT
g++ -O2 -std=c++17 -Iinclude tests/cpu_check.cpp src/{position,model_config,yolo_seg}.cpp $(pkg-config --cflags --libs opencv4) -o "$bin"
"$bin"
