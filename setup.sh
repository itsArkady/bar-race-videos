#!/bin/sh
# One-time setup on a fresh machine (cloud or local): Python packages, ffmpeg check, and the voice model.
set -e
command -v ffmpeg >/dev/null 2>&1 || { echo "ffmpeg is required: apt-get install -y ffmpeg"; exit 1; }
command -v uv >/dev/null 2>&1 || python3 -m pip install -r requirements.txt
mkdir -p assets/models
B=https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0
[ -s assets/models/kokoro-v1.0.onnx ] || curl -L -o assets/models/kokoro-v1.0.onnx $B/kokoro-v1.0.onnx
[ -s assets/models/voices-v1.0.bin ] || curl -L -o assets/models/voices-v1.0.bin $B/voices-v1.0.bin
echo "setup done"
