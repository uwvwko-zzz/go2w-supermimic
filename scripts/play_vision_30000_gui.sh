#!/usr/bin/env bash
# Independent vision checkpoint launcher; later arguments override defaults.
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$project_dir${PYTHONPATH:+:$PYTHONPATH}"
model_args=(--onnx "$project_dir/logs/go2w_vision_30000/model_30000.onnx")
for arg in "$@"; do
  case "$arg" in
    --checkpoint|--checkpoint=*|--onnx|--onnx=*) model_args=(); break ;;
  esac
done
exec bash "$project_dir/scripts/play_vision_gui.sh" \
  "${model_args[@]}" \
  --device cuda:0 --port 8766 --terrain-kind platform --terrain-level 1 "$@"
