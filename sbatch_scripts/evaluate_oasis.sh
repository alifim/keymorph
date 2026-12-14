#!/bin/bash
#SBATCH --job-name=EvalOASIS
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --time=72:00:00
#SBATCH --mem=64G
#SBATCH --gres=gpu:a40:1
#SBATCH --partition=sablab-gpu
#SBATCH --output=./job_out/%j-oasis-eval.out
#SBATCH --error=./job_err/%j-oasis-eval.err

set -euo pipefail

if (( $# < 2 || $# > 3 )); then
    echo "Usage: sbatch $0 /path/to/checkpoint.pth.tar {km|rkm} [number_of_pairs=19]" >&2
    exit 2
fi

ROOT="/midtier/sablab/scratch/alm4065/keymorph"
cd "$ROOT"
LOAD_PATH="$1"
MODEL="${2,,}"
NUM_PAIRS="${3:-19}"
case "$MODEL" in
    km|rkm) ;;
    *) echo "Model must be km or rkm" >&2; exit 2 ;;
esac
if [[ ! "$NUM_PAIRS" =~ ^([1-9]|1[0-9])$ ]]; then
    echo "Number of pairs must be between 1 and 19" >&2
    exit 2
fi
# ALL_PAIRS=1: score every ordered pair of the 20 validation subjects (380) instead of
# the 19 official pairs; the pair-count argument is then ignored.
ALL_PAIRS="${ALL_PAIRS:-0}"
ARGS_FILE="$(dirname "$(dirname "$LOAD_PATH")")/args.json"
if [[ ! -f "$LOAD_PATH" || ! -f "$ARGS_FILE" ]]; then
    echo "Missing checkpoint or its run's args.json: $LOAD_PATH / $ARGS_FILE" >&2
    exit 1
fi

source "$ROOT/.venv/bin/activate"
# Reuse fragmented GPU memory; large volumes otherwise fail on 44 GB A40s.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export PYTHONUNBUFFERED=1
RUN_ID="${SLURM_JOB_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"

# Read architecture and alignment settings from the checkpoint's manifest.
# Both modes use the same weights; the coordinate flag below selects KM/RKM.
metadata=$(python - "$ROOT" "$ARGS_FILE" "$MODEL" "$NUM_PAIRS" "$RUN_ID" "$ALL_PAIRS" <<'PY'
import json
import sys

root, args_file, model, pairs, run_id, all_pairs = sys.argv[1:]
all_pairs = all_pairs == "1"
with open(args_file) as file:
    saved = json.load(file)
required = (
    "num_keypoints", "num_levels_for_unet", "num_truncated_layers_for_truncatedunet",
    "backbone", "kp_layer", "norm_type", "dim", "loss_fn", "transform_type",
    "lr", "weighted_kp_align", "use_amp", "use_checkpoint",
)
missing = [key for key in required if key not in saved]
if missing:
    raise SystemExit(f"Missing checkpoint settings in args.json: {', '.join(missing)}")
if saved["dim"] != 3:
    raise SystemExit("OASIS requires a 3D checkpoint")

def emit(key, value):
    if "\n" in str(value) or "\r" in str(value):
        raise SystemExit(f"Invalid newline in {key}")
    print(f"--{key}")
    print(value)

label = model.upper()
stage = "allpairs" if all_pairs else ("pilot" if int(pairs) < 19 else "eval")
# Evaluate a resolution-experiment checkpoint at the same group spacings it was trained with.
spacings = [saved.get(f"oasis_group_{group}_spacing") for group in ("a", "b")]
group_tag = ""
if all(spacings):
    group_tag = "_" + "_".join(f"{name}{'x'.join(f'{value:g}' for value in spacing)}"
                               for name, spacing in zip(("A", "B"), spacings))
emit("job_name", f"{stage}_{label}_OASIS_{saved['num_keypoints']}keypoints_{saved['transform_type']}{group_tag}_{run_id}")
emit("save_dir", f"{root}/experiments/evaluate_{label}_OASIS_{saved['num_keypoints']}keypoints")
for key in required[:-2]:
    if saved[key] is not None:
        emit(key, saved[key])
for key in ("max_train_keypoints", "num_subgrids", "lambda_dispersion", "lambda_mask", "loss_alpha", "seed"):
    if key in saved and saved[key] is not None:
        emit(key, saved[key])
for key in ("use_amp", "use_checkpoint"):
    if saved[key]:
        print(f"--{key}")
if all(spacings):
    for group, spacing in zip(("a", "b"), spacings):
        print(f"--oasis_group_{group}_spacing")
        for value in spacing:
            print(value)
    emit("oasis_group_seed", saved.get("oasis_group_seed", 23))
if model == "rkm":
    print("--align_keypoints_in_real_world_coords")
if all_pairs:
    print("--oasis_all_val_pairs")
else:
    emit("early_stop_eval_subjects", pairs)
PY
)
mapfile -t model_flags <<< "$metadata"

command=(
    python -u "$ROOT/scripts/run.py"
    --run_mode eval
    --load_path "$LOAD_PATH"
    --train_dataset oasis
    --data_path "$ROOT/dataset/oasis_l2r2021"
    --batch_size 1
    --num_workers 1
    --aug_strategy baseline
    "${model_flags[@]}"
)
if [[ "${OASIS_DRY_RUN:-0}" == "1" ]]; then
    printf '%q ' "${command[@]}"
    printf '\n'
else
    "${command[@]}"
fi
