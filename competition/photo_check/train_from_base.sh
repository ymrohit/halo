#!/usr/bin/env bash
# Rebuild both submitted stages with separate Python processes and optimizer state.
set -euo pipefail
if [ "$#" -ne 2 ]; then
  echo 'Usage: bash train_from_base.sh NEW_WORK_DIR NEW_ADAPTER_OUTPUT_DIR' >&2
  exit 2
fi
work_dir=$(realpath -m -- "$1")
output_dir=$(realpath -m -- "$2")
if [ -e "$work_dir" ] || [ -e "$output_dir" ]; then
  echo 'The working and output directories must be new.' >&2
  exit 2
fi
if [ "$work_dir" = "$output_dir" ]; then
  echo 'Use distinct working and output directories.' >&2
  exit 2
fi
recipe_dir=$(cd -- "$(dirname -- "$0")" && pwd)
mkdir -p -- "$work_dir"
python "$recipe_dir/actions.py" train --seed 83 --out "$work_dir/stage1"
python "$recipe_dir/joint_train.py" --regenerated-warm "$work_dir/stage1/seed-83/adapter" \
  --work "$work_dir/stage2-inputs" --output "$output_dir"
