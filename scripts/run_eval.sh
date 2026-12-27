#!/usr/bin/env bash
# Run one closed-loop policy rollout and score its final physical state.
# Usage:
#   bash scripts/run_eval.sh LAYOUT_JSON GPU OUTPUT_DIR [tidy_eval_env_v2.py args...]
# Example with a policy module:
#   bash scripts/run_eval.sh layouts/.../file.json 0 outputs/eval1 --policy my_policy:make_policy --render
# Environment:
#   OPENNERO_PYTHON  Python interpreter of the Isaac Sim 6.2 / Isaac Lab 3.0 environment (default: python3)
set -u
layout="${1:?Usage: run_eval.sh <layout.json> <gpu> <output_dir> [args...]}"
gpu="${2:?gpu}"
out="${3:?output_dir}"
shift 3

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
py="${OPENNERO_PYTHON:-python3}"
EVAL_ENV="${EVAL_ENV:-tidy_eval_env_v2.py}"
venv_root="$(cd "$(dirname "$py")/.." 2>/dev/null && pwd || true)"
export HEADLESS=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.json
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
export ROS_DISTRO=jazzy RMW_IMPLEMENTATION=rmw_fastrtps_cpp
if [[ -n "$venv_root" && -d "$venv_root/lib/python3.12/site-packages/isaacsim/exts/isaacsim.ros2.core/jazzy/lib" ]]; then
    export LD_LIBRARY_PATH="$venv_root/lib/python3.12/site-packages/isaacsim/exts/isaacsim.ros2.core/jazzy/lib:${LD_LIBRARY_PATH:-}"
fi
export CUDA_VISIBLE_DEVICES="$gpu" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMNI_KIT_ACCEPT_EULA=YES

"$py" -u "$root/scripts/$EVAL_ENV" --device cuda:0 \
    --layout "$layout" --output "$out" "$@"
status=$?
echo "EVAL_EXIT $status"
exit "$status"
