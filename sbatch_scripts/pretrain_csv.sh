#!/bin/bash
#
#SBATCH --job-name=PreRKMAbdominal # give your job a name
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --time=72:00:00 # set this time according to your need
#SBATCH --mem=64GB # how much RAM will your notebook consume?
#SBATCH --gres=gpu:a40:1 # if you need to use a GPU
#SBATCH -p sablab-gpu # specify partition
#SBATCH -o ./job_out/%j-pretrain.out
#SBATCH -e ./job_err/%j-pretrain.err

source /midtier/sablab/scratch/alm4065/keymorph/.venv/bin/activate
# Reuse fragmented GPU memory; large volumes otherwise fail on 44 GB A40s.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Usage: sbatch pretrain_csv.sh [num_keypoints=64] [epochs=15000]
# Continue a run that hit the time limit (same arguments, newest checkpoint in its folder):
#   RESUME=1 sbatch pretrain_csv.sh 256

# --- Parameters ---
JOB_NAME_PREFIX="pretrain_AbdominalMRI"
NUM_LEVELS_FOR_UNET=5
NUM_KEYPOINTS="${1:-64}"
EPOCHS="${2:-15000}"
LOSS_FN="mse"
TRANSFORM_TYPE="affine"
WEIGHTED_KP_ALIGN="power"
TRAINING_MODE="same_mod"
# Match the recipe of the 64/128 keypoint backbones every training run loads
# (omt4002 .../pretraining_real_world_coordinates/__pretrain__pretrain_noaffineaug_ax_and_cor_*),
# so backbones differ only in keypoint count.
LEARNING_RATE=3e-6
DATA_PATH=/home/omt4002/keymorph/abdominal_scripts/abdominal_data_paired_same_mod.csv

# Construct job name dynamically (matches your original job name string)
JOB_NAME="${JOB_NAME_PREFIX}_numlevels${NUM_LEVELS_FOR_UNET}_${TRAINING_MODE}_training_${NUM_KEYPOINTS}_${WEIGHTED_KP_ALIGN}_weighted_lr${LEARNING_RATE}_loss${LOSS_FN}_transform${TRANSFORM_TYPE}"

RESUME_FLAGS=()
if [[ "${RESUME:-0}" == "1" ]]; then
    RESUME_FLAGS=(--resume_latest)
fi

python /midtier/sablab/scratch/alm4065/keymorph/scripts/run.py \
    "${RESUME_FLAGS[@]}" \
    --run_mode pretrain \
    --job_name ${JOB_NAME} \
    --align_keypoints_in_real_world_coords \
    --kp_layer com \
    --num_keypoints $NUM_KEYPOINTS \
    --loss_fn $LOSS_FN \
    --transform_type $TRANSFORM_TYPE \
    --train_dataset csv \
    --data_path "$DATA_PATH" \
    --save_dir /midtier/sablab/scratch/alm4065/keymorph/experiments/pretrain_AbdominalMRI \
    --visualize \
    --use_amp \
    --weighted_kp_align $WEIGHTED_KP_ALIGN \
    --backbone truncatedunet \
    --num_levels_for_unet $NUM_LEVELS_FOR_UNET \
    --affine_slope -1 \
    --max_random_affine_augment_params 0. 0. 0. 0. \
    --use_wandb \
    --wandb_kwargs project=keymorph name=${JOB_NAME} dir=/midtier/sablab/scratch/alm4065/wandb/ \
    --lr $LEARNING_RATE \
    --epochs "$EPOCHS"
