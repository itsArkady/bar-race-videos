#!/bin/sh
# usage: ./run.sh plan|still|render videos/<slug>/config.json [...]
if command -v uv >/dev/null 2>&1; then
  exec uv run --quiet --python 3.12 --with pillow --with numpy python make_video.py "$@"
fi
exec python3 make_video.py "$@"
