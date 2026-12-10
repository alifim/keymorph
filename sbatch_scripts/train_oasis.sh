#!/bin/bash
#SBATCH --job-name=TrainOASIS
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --time=72:00:00
#SBATCH --mem=64G
#SBATCH --gres=gpu:a40:1
#SBATCH --partition=sablab-gpu
#SBATCH --output=./job_out/%j-oasis-train.out
#SBATCH --error=./job_err/%j-oasis-train.err

set -euo pipefail

if (( $# < 2 || $# > 4 )); then
    echo "Usage: sbatch $0 /path/to/pretrained_checkpoint.pth.tar {km|rkm} [check|train] [affine|tps_uniform]" >&2
    exit 2
fi

ROOT="/midtier/sablab/scratch/alm4065/keymorph"
cd "$ROOT"
LOAD_PATH="$1"
MODEL="${2,,}"
STAGE="${3:-check}"
TRANSFORM_TYPE="${4:-tps_uniform}"
case "$MODEL" in
    km|rkm) ;;
    *) echo "Model must be km or rkm" >&2; exit 2 ;;
esac
case "$STAGE" in
    check)
        EPOCHS=1
        STEPS_PER_EPOCH=2
        training_flags=(--training_check --early_stop_val_subjects 1 --log_interval 1)
        ;;
    train)
        EPOCHS=2000
        STEPS_PER_EPOCH=8
        training_flags=(--log_interval 25)
        ;;
    *) echo "Stage must be check or train" >&2; exit 2 ;;
esac
case "$TRANSFORM_TYPE" in
    affine|tps_uniform) ;;
    *) echo "Transform must be affine or tps_uniform" >&2; exit 2 ;;
esac

# Optional resolution experiment: resample subject groups A and B to (R, A, S) spacings, e.g.
#   GROUP_A="1 1 2" GROUP_B="1 2 1" sbatch --time=12:00:00 train_oasis.sh CKPT rkm train
# Continue a run that hit its time limit from its newest epoch checkpoint (same folder,
# job name and group spacings, read from the run's own args.json):
#   RESUME_DIR=experiments/train_RKM_OASIS_64keypoints/__training__train_... sbatch train_oasis.sh CKPT rkm train
RESUME_DIR="${RESUME_DIR:-}"
if [[ -n "$RESUME_DIR" ]]; then
    RESUME_DIR="$(realpath -- "$RESUME_DIR")"
    [[ -f "$RESUME_DIR/args.json" ]] || { echo "Missing $RESUME_DIR/args.json" >&2; exit 1; }
    [[ "$STAGE" == "train" ]] || { echo "RESUME_DIR requires the train stage" >&2; exit 2; }
    [[ -z "${GROUP_A:-}${GROUP_B:-}" ]] || { echo "With RESUME_DIR, group spacings come from the run; unset GROUP_A/GROUP_B" >&2; exit 2; }
fi
GROUP_FLAGS=()
GROUP_TAG=""
if [[ -n "${GROUP_A:-}" || -n "${GROUP_B:-}" ]]; then
    read -r -a group_a <<< "${GROUP_A:-}"
    read -r -a group_b <<< "${GROUP_B:-}"
    if (( ${#group_a[@]} != 3 || ${#group_b[@]} != 3 )); then
        echo "GROUP_A and GROUP_B must each be three spacings, e.g. GROUP_A=\"1 1 2\" GROUP_B=\"1 2 1\"" >&2
        exit 2
    fi
    GROUP_FLAGS=(--oasis_group_a_spacing "${group_a[@]}" --oasis_group_b_spacing "${group_b[@]}")
    GROUP_TAG="_A$(IFS=x; echo "${group_a[*]}")_B$(IFS=x; echo "${group_b[*]}")"
fi

ARGS_FILE="$(dirname "$(dirname "$LOAD_PATH")")/args.json"
DATA_PATH="$ROOT/dataset/oasis_l2r2021"
for required_path in "$LOAD_PATH" "$ARGS_FILE" "$DATA_PATH/train_subjects.csv" "$DATA_PATH/val_pairs.csv"; do
    [[ -f "$required_path" ]] || { echo "Missing file: $required_path" >&2; exit 1; }
done

source "$ROOT/.venv/bin/activate"
# Reuse fragmented GPU memory; large volumes otherwise fail on 44 GB A40s.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export PYTHONUNBUFFERED=1
RUN_ID="${SLURM_JOB_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"

# Copy the pretrained architecture. OASIS training uses Dice and the explicit
# transform above; its optimizer starts fresh. KM/RKM share all other settings.
metadata=$(python - "$ROOT" "$ARGS_FILE" "$MODEL" "$STAGE" "$TRANSFORM_TYPE" "$RUN_ID" "$GROUP_TAG" "$RESUME_DIR" <<'PY'
import json
import sys

root, args_file, model, stage, transform, run_id, group_tag, resume_dir = sys.argv[1:]
with open(args_file) as file:
    saved = json.load(file)
required = (
    "num_keypoints", "num_levels_for_unet", "num_truncated_layers_for_truncatedunet",
    "backbone", "kp_layer", "norm_type", "dim", "weighted_kp_align", "use_amp", "use_checkpoint",
)
missing = [key for key in required if key not in saved]
if missing:
    raise SystemExit(f"Missing checkpoint settings: {', '.join(missing)}")
if saved.get("run_mode") != "pretrain" or saved["dim"] != 3:
    raise SystemExit("Provide a 3D pretraining checkpoint and its args.json")

def emit(key, value):
    if "\n" in str(value) or "\r" in str(value):
        raise SystemExit(f"Invalid newline in {key}")
    print(f"--{key}")
    print(value)

label = model.upper()
folder = "train_checks" if stage == "check" else "train"
if resume_dir:
    with open(f"{resume_dir}/args.json") as file:
        run = json.load(file)
    if run.get("train_dataset") != "oasis" or run.get("run_mode") != "train":
        raise SystemExit("RESUME_DIR must be an OASIS training run")
    if bool(run.get("align_keypoints_in_real_world_coords")) != (model == "rkm"):
        raise SystemExit(f"RESUME_DIR is not a {label} run")
    if run.get("transform_type") != transform or run.get("num_keypoints") != saved["num_keypoints"]:
        raise SystemExit("RESUME_DIR was trained with a different transform or keypoint count")
    emit("job_name", run["job_name"])
    emit("save_dir", run["save_dir"])
    for group in ("a", "b"):
        spacing = run.get(f"oasis_group_{group}_spacing")
        if spacing:
            print(f"--oasis_group_{group}_spacing")
            for value in spacing:
                print(value)
    if run.get("oasis_group_seed") is not None:
        emit("oasis_group_seed", run["oasis_group_seed"])
    print("--resume_latest")
else:
    emit("job_name", f"{stage}_{label}_OASIS_{saved['num_keypoints']}keypoints_lossdice_transform{transform}_augstrategybaseline{group_tag}_{run_id}")
    emit("save_dir", f"{root}/experiments/{folder}_{label}_OASIS_{saved['num_keypoints']}keypoints")
for key in required[:-2]:
    if saved[key] is not None:
        emit(key, saved[key])
for key in ("use_amp", "use_checkpoint"):
    if saved[key]:
        print(f"--{key}")
if model == "rkm":
    print("--align_keypoints_in_real_world_coords")
PY
)
mapfile -t model_flags <<< "$metadata"

command=(
    python -u "$ROOT/scripts/run.py"
    --run_mode train
    --load_path "$LOAD_PATH"
    --train_dataset oasis
    --data_path "$DATA_PATH"
    --loss_fn dice
    --transform_type "$TRANSFORM_TYPE"
    --aug_strategy baseline
    --batch_size 1
    --num_workers 1
    --lr 3e-6
    --seed 23
    --max_train_keypoints 32
    --max_random_affine_augment_params 0 0 0 0
    --epochs "$EPOCHS"
    --steps_per_epoch "$STEPS_PER_EPOCH"
    "${training_flags[@]}"
    "${model_flags[@]}"
    ${GROUP_FLAGS[@]+"${GROUP_FLAGS[@]}"}
)
if [[ "${OASIS_DRY_RUN:-0}" == "1" ]]; then
    printf '%q ' "${command[@]}"
    printf '\n'
else
    "${command[@]}"
fi
