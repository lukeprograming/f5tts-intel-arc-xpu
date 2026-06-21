#!/bin/bash
# Start F5-TTS server on Intel Arc GPU (XPU)
# Usage: ./start_xpu.sh

BASE_DIR="$(cd "$(dirname "$0")" && pwd)"

source "$BASE_DIR/venv_f5tts_xpu/bin/activate"

F5_DATA_DIR="$BASE_DIR/f5_data" \
F5_DEVICE=xpu \
F5_PORT=5004 \
ZES_ENABLE_SYSMAN=1 \
SYCL_DEVICE_FILTER=level_zero:gpu \
ZE_AFFINITY_MASK=0 \
python3 "$BASE_DIR/f5tts_server.py"
