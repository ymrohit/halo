#!/usr/bin/env bash
# Run inside the Halo dependency environment with one CUDA GPU.
set -euo pipefail
if (( $# < 2 || $# > 3 )); then echo 'usage: bash replay.sh HALO_CHECKOUT RESULT_JSON [full|chunk|chunk-three]' >&2; exit 2; fi
mode=${3:-full}
unset XOR_TEST_TILE_ROWS
case "$mode" in
  full) patch=teacher-xor.patch; observe=observe.py; compare=compare.py ;;
  chunk) patch=teacher-xor-chunked.patch; observe=observe_chunk.py; compare=compare_chunk.py ;;
  chunk-three) patch=teacher-xor-chunked.patch; observe=observe_chunk.py; compare=compare_chunk.py; export XOR_TEST_TILE_ROWS=3 ;;
  *) echo 'Unsupported replay mode' >&2; exit 2 ;;
esac
repo=$(realpath "$1")
output=$(realpath -m "$2")
kit=$(cd "$(dirname "$0")" && pwd)
fixture_src=$(realpath "$kit/make_fixture.py")
py=$(command -v python)
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
export HF_HOME="$scratch/cache" HF_DATASETS_CACHE="$scratch/datasets" TRITON_CACHE_DIR="$scratch/triton" TORCHINDUCTOR_CACHE_DIR="$scratch/inductor"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled
mkdir "$scratch/observe"
cp "$kit/$observe" "$scratch/observe/sitecustomize.py"
"$py" "$fixture_src" "$scratch/fixture"
"$py" "$kit/pair_fixture.py" "$scratch/fixture"
if [[ $mode != full ]]; then echo 'use_chunked_distillation_loss: true' >> "$scratch/fixture/train.yaml"; fi
"$py" "$kit/pack.py" "$scratch/fixture/student/model.safetensors" "$scratch/fixture/teacher/model.safetensors" "$scratch/fixture/bundle"
for arm in stock candidate; do
    git clone --quiet --shared --no-checkout "$repo" "$scratch/$arm"
    git -C "$scratch/$arm" checkout --quiet --detach b33183caa566f75af85d7d9d71b53f28ac91bd47
    if [[ "$arm" == candidate ]]; then
        git -C "$scratch/$arm" apply "$kit/$patch"
        mv "$scratch/fixture/teacher/model.safetensors" "$scratch/dense-teacher.offline"
    fi
    (
        cd "$scratch/$arm"
        export PYTHONPATH="$scratch/observe:$PWD${PYTHONPATH:+:$PYTHONPATH}" XOR_AUDIT_TRACE="$scratch/$arm-trace.json"
        export HALO_GPT_OSS_TEACHER_XOR="$scratch/fixture/bundle"
        "$py" -m torch.distributed.run --standalone --nproc-per-node=1 scripts/training/distillation/teacher_distill.py "$scratch/fixture/train.yaml"
    )
    mv "$scratch/fixture/out" "$scratch/$arm-out"
done
mkdir -p "$(dirname "$output")"
"$py" "$kit/$compare" "$scratch" "$output"
