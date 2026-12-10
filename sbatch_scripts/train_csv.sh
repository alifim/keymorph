#!/bin/bash
#
#SBATCH --job-name=TrainRKM # give your job a name
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --time=72:00:00 # set this time according to your need
#SBATCH --mem=64GB # how much RAM will your notebook consume?
#SBATCH --gres=gpu:a40:1 # if you need to use a GPU
#SBATCH -p sablab-gpu # specify partition
#SBATCH -o ./job_out/%j-train.out
#SBATCH -e ./job_err/%j-train.err

source /midtier/sablab/scratch/alm4065/keymorph/.venv/bin/activate
# Reuse fragmented GPU memory; large volumes otherwise fail on 44 GB A40s.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

#!/bin/bash

# Usage: sbatch train_csv.sh [loss_fn=dice+ssim] [lambda_dispersion=0.5] [num_keypoints=64] [epochs=20000]
JOB_NAME_PREFIX="train_AbdominalMRI"
NUM_LEVELS_FOR_UNET=5
BATCH_SIZE=1
LEARNING_RATE=3e-6
LOSS_FN="${1:-dice+ssim}"
TRANSFORM_TYPE="affine"
LAMBDA_MASK=0.5
LAMBDA_DISPERSION="${2:-0.5}"
NUM_KEYPOINTS="${3:-64}"
EPOCHS="${4:-20000}"
AUG_STRATEGY="baseline"

# The backbone's output layer has num_keypoints channels, so the pretrained
# checkpoint must have been pretrained with the same keypoint count.
case "$NUM_KEYPOINTS" in
    64|128) PRETRAINED="/midtier/sablab/scratch/omt4002/keymorph/expriments/pretraining_real_world_coordinates/__pretrain__pretrain_noaffineaug_ax_and_cor_tocanonical_numlevels5_same_mod_training_${NUM_KEYPOINTS}_power_weighted_keypoints${NUM_KEYPOINTS}_batch1_lr3e-06/checkpoints/pretrained_epoch15000_model.pth.tar" ;;
    *) PRETRAINED="/midtier/sablab/scratch/alm4065/keymorph/experiments/pretrain_AbdominalMRI/__pretrain__pretrain_AbdominalMRI_numlevels5_same_mod_training_${NUM_KEYPOINTS}_power_weighted_lr1e-3_lossmse_transformaffine/checkpoints/pretrained_epoch15000_model.pth.tar" ;;
esac
if [[ ! -f "$PRETRAINED" ]]; then
    echo "Missing pretrained checkpoint for ${NUM_KEYPOINTS} keypoints: $PRETRAINED" >&2
    exit 1
fi
JOB_NAME="${JOB_NAME_PREFIX}_lambdamask${LAMBDA_MASK}_lambdadispersion${LAMBDA_DISPERSION}_augstrategy${AUG_STRATEGY}_numlevels${NUM_LEVELS_FOR_UNET}_keypoints${NUM_KEYPOINTS}_batch${BATCH_SIZE}_lr${LEARNING_RATE}_loss${LOSS_FN}_transform${TRANSFORM_TYPE}"

#JOB_NAME="some_testing"
python /midtier/sablab/scratch/alm4065/keymorph/scripts/run.py \
    --run_mode train \
    --job_name ${JOB_NAME} \
    --align_keypoints_in_real_world_coords \
    --kp_layer com \
    --num_keypoints ${NUM_KEYPOINTS} \
    --loss_fn ${LOSS_FN} \
    --lambda_mask ${LAMBDA_MASK} \
    --lambda_dispersion ${LAMBDA_DISPERSION} \
    --aug_strategy ${AUG_STRATEGY} \
    --transform_type ${TRANSFORM_TYPE} \
    --train_dataset csv \
    --visualize \
    --use_amp \
    --weighted_kp_align power \
    --backbone truncatedunet \
    --num_levels_for_unet ${NUM_LEVELS_FOR_UNET} \
    --affine_slope -1 \
    --max_random_affine_augment_params 0 0 0 0 \
    --use_wandb \
    --wandb_kwargs project=keymorph name=${JOB_NAME} dir=/midtier/sablab/scratch/alm4065/wandb/ \
    --lr ${LEARNING_RATE} \
    --epochs "$EPOCHS" \
    --data_path "/midtier/sablab/scratch/alm4065/keymorph/dataset/new_data_pairs_preprocessed.csv" \
    --save_dir "/midtier/sablab/scratch/alm4065/keymorph/experiments/train_AbdominalMRI_${NUM_KEYPOINTS}keypoints" \
    --load_path "$PRETRAINED"
