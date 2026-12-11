#!/bin/bash
#SBATCH --job-name=ResumeRKM
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --time=3-00:00:00
#SBATCH --mem=64G
#SBATCH --gres=gpu:a40:1
#SBATCH --partition=sablab-gpu
#SBATCH --output=./job_out/%j-csv-resume.out
#SBATCH --error=./job_err/%j-csv-resume.err

set -euo pipefail

if (( $# != 1 )); then
    echo "Usage: [EPOCHS=N] sbatch --chdir=.. $0 /path/to/training/checkpoints/model.pth.tar" >&2
    exit 2
fi

ROOT="/midtier/sablab/scratch/alm4065/keymorph"
cd "$ROOT"
LOAD_PATH="$(realpath -- "$1")"
TRAIN_DIR="$(dirname "$(dirname "$LOAD_PATH")")"
TRAIN_ARGS="$TRAIN_DIR/args.json"
[[ -f "$LOAD_PATH" && -f "$TRAIN_ARGS" ]] || {
    echo "Missing checkpoint or training args.json: $LOAD_PATH / $TRAIN_ARGS" >&2
    exit 1
}

source "$ROOT/.venv/bin/activate"
# Reuse fragmented GPU memory; large volumes otherwise fail on 44 GB A40s.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export PYTHONUNBUFFERED=1
RUN_ID="${SLURM_JOB_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
SOURCE_NAME="$(basename "$TRAIN_DIR")"
JOB_NAME="resume_${SOURCE_NAME#__training__}_${RUN_ID}"
SAVE_DIR="$(dirname "$TRAIN_DIR")"
RUN_DIR="$SAVE_DIR/__training__$JOB_NAME"

# Read the original training settings; only the checkpoint, resume flag,
# output name, and W&B display name change.
metadata=$(python - "$TRAIN_ARGS" "$JOB_NAME" <<'PY'
import json
import sys
from pathlib import Path

args_file, job_name = sys.argv[1:]
with open(args_file) as file:
    saved = json.load(file)
# Runs from before --aug_strategy existed recorded no value; "baseline" is its
# default and the recipe those runs are reported under.
saved.setdefault("aug_strategy", "baseline")
required = (
    "num_keypoints", "loss_fn", "transform_type", "data_path", "batch_size",
    "backbone", "num_levels_for_unet", "num_truncated_layers_for_truncatedunet",
    "kp_layer", "norm_type", "dim", "lr", "epochs", "steps_per_epoch",
    "aug_strategy", "seed", "weighted_kp_align", "align_keypoints_in_real_world_coords",
    "use_amp", "use_checkpoint",
)
missing = [key for key in required if key not in saved]
if missing:
    raise SystemExit(f"Missing training settings: {', '.join(missing)}")
if saved.get("run_mode") != "train" or saved.get("train_dataset") != "csv" or saved["dim"] != 3:
    raise SystemExit("Provide a checkpoint from a 3D CSV training run")
if saved.get("debug_mode") or saved.get("training_check"):
    raise SystemExit("Provide a normal training checkpoint")
if not Path(saved["data_path"]).is_file():
    raise SystemExit(f"Missing original training CSV: {saved['data_path']}")

def emit(key, *values):
    if any("\n" in str(value) or "\r" in str(value) for value in values):
        raise SystemExit(f"Invalid newline in {key}")
    print(f"--{key}")
    for value in values:
        print(value)

scalar_keys = (
    "num_keypoints", "loss_fn", "transform_type", "data_path", "batch_size",
    "backbone", "num_levels_for_unet", "num_truncated_layers_for_truncatedunet",
    "kp_layer", "norm_type", "dim", "lr", "epochs", "steps_per_epoch", "log_interval",
    "aug_strategy", "seed", "weighted_kp_align", "num_workers", "max_train_keypoints",
    "max_train_seg_channels", "num_subgrids", "kpconsistency_coeff", "affine_slope",
    "loss_alpha", "lambda_mask", "lambda_dispersion", "num_test_subjects",
    "num_resolutions_for_itkelastix", "wandb_api_key_path", "early_stop_val_subjects",
)
for key in scalar_keys:
    if saved.get(key) is not None:
        emit(key, saved[key])
if "max_random_affine_augment_params" in saved:
    emit("max_random_affine_augment_params", *saved["max_random_affine_augment_params"])
for key in ("align_keypoints_in_real_world_coords", "use_amp", "use_checkpoint", "visualize",
            "mix_modalities", "compute_subgrids_for_tps", "use_profiler", "use_wandb"):
    if saved.get(key):
        emit(key)
if saved.get("use_wandb"):
    tracking = dict(saved.get("wandb_kwargs", {}))
    tracking["name"] = job_name
    # A continuation is tracked as a new run and linked by its checkpoint path.
    for key in ("id", "resume"):
        tracking.pop(key, None)
    emit("wandb_kwargs", *(f"{key}={value}" for key, value in tracking.items()))
PY
)
mapfile -t model_flags <<< "$metadata"

command=(
    python -u "$ROOT/scripts/run.py"
    --run_mode train
    --train_dataset csv
    --resume
    --load_path "$LOAD_PATH"
    --job_name "$JOB_NAME"
    --save_dir "$SAVE_DIR"
    "${model_flags[@]}"
)
# Override the inherited epoch count (argparse keeps the last --epochs), e.g. EPOCHS=4225.
if [[ -n "${EPOCHS:-}" ]]; then
    command+=(--epochs "$EPOCHS")
fi
if [[ "${RESUME_DRY_RUN:-0}" == "1" ]]; then
    printf '%q ' "${command[@]}"
    printf '\n'
    exit 0
fi

# Seed the continuation with the inherited best model, while the source run
# remains available for reproducing its earlier evaluation.
mkdir "$RUN_DIR"
mkdir "$RUN_DIR/checkpoints"
BEST_SOURCE="$TRAIN_DIR/checkpoints/best_val_model.pth.tar"
[[ -f "$BEST_SOURCE" ]] || BEST_SOURCE="$LOAD_PATH"
cp -p -- "$BEST_SOURCE" "$RUN_DIR/checkpoints/best_val_model.pth.tar"
"${command[@]}"
