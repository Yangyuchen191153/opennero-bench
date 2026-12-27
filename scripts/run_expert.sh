#!/usr/bin/env bash
# Generate an expert trajectory, verify it independently, and render a video replay.
# Usage:
#   bash scripts/run_expert.sh OUTPUT_DIR --scenario drawer --layer top
#   bash scripts/run_expert.sh OUTPUT_DIR --layout layouts/.../file.json --tidy
# Environment:
#   OPENNERO_PYTHON  Python interpreter of the Isaac Sim 6.2 / Isaac Lab 3.0 environment (default: python3)
#   SIM_GPU          GPU index for physics (default: 0)
#   RENDER_GPU       GPU index for RTX video rendering (default: SIM_GPU)
set -euo pipefail

if [[ $# -lt 2 ]]; then
    sed -n '2,9p' "$0"
    exit 2
fi
output_dir="$1"
shift
mkdir -p "$output_dir"
output_dir="$(cd "$output_dir" && pwd)"
if [[ -e "$output_dir/result.json" ]]; then
    echo "Output directory already has result.json: $output_dir" >&2
    exit 2
fi

is_tidy=0
scenario=""
layer="top"
layout="default"
extra_args=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --tidy) is_tidy=1; shift ;;
        --scenario) scenario="$2"; shift 2 ;;
        --layer) layer="$2"; shift 2 ;;
        --layout) layout="$2"; shift 2 ;;
        *) extra_args+=("$1"); shift ;;
    esac
done
if [[ "$is_tidy" -eq 1 ]]; then
    task_args=(--tidy)
    name="tidy"
    trace_name="traj_tidy.json"
elif [[ -n "$scenario" ]]; then
    task_args=(--scenario "$scenario" --layer "$layer")
    name="$scenario"
    trace_name="traj_${scenario}_${layer}.json"
else
    echo "Specify --tidy with --layout, or --scenario." >&2
    exit 2
fi

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
py="${OPENNERO_PYTHON:-python3}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${SIM_GPU:-0}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMNI_KIT_ACCEPT_EULA=YES

"$py" -u "$root/scripts/curobo_tasks2.py" --device cuda:0 "${task_args[@]}" \
    --layout "$layout" --record --output "$output_dir/result.json" "${extra_args[@]}" \
    >"$output_dir/physics.log" 2>&1

"$py" "$root/scripts/audit_prop_run.py" "$output_dir/result.json" \
    >"$output_dir/independent_check.log" 2>&1

"$py" -u "$root/scripts/curobo_tasks2.py" --device cuda:0 "${task_args[@]}" \
    --layout "$layout" --replay-trace "$output_dir/$trace_name" \
    --export-render-states "$output_dir/render_states.json" --output "$output_dir/replay_check.json" \
    "${extra_args[@]}" >"$output_dir/export.log" 2>&1

CUDA_VISIBLE_DEVICES="${RENDER_GPU:-${SIM_GPU:-0}}" "$py" -u "$root/scripts/render_prop_demo.py" \
    --states "$output_dir/render_states.json" --result "$output_dir/result.json" \
    --output "$output_dir/${name}_demo.mp4" >"$output_dir/render.log" 2>&1

test -s "$output_dir/${name}_demo.mp4"
echo "OK: $output_dir/${name}_demo.mp4"
