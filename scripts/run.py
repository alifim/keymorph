import os
from pprint import pprint
import torch
import numpy as np
import random
from argparse import ArgumentParser
from pathlib import Path
import wandb
import torchio as tio
import json
from copy import deepcopy
import torch

from keymorph.unet3d.model import UNet2D, UNet3D, TruncatedUNet3D
from keymorph.net import ConvNet
from keymorph.model import KeyMorph
from keymorph import utils as keymorph_utils
from keymorph.viz_tools import imshow_img_and_points_3d

from dataset import csv_dataset, ixi_dataset, oasis_dataset
import scripts.hyperparameters as hps
from scripts.train import run_train
from scripts.val import run_val
from scripts.pretrain import run_pretrain
from scripts.pairwise_register_eval import run_eval
from scripts import script_utils
from scripts.script_utils import (
    ParseKwargs,
    initialize_wandb,
    save_dict_as_json,
)


def parse_args():
    parser = ArgumentParser()

    # I/O
    parser.add_argument(
        "--job_name",
        type=str,
        default="keymorph",
        help="Name of job",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default="./output/",
        help="Path to the folder where outputs are saved",
    )
    parser.add_argument(
        "--load_path", type=str, default=None, help="Load checkpoint at .h5 path"
    )
    parser.add_argument(
        "--resume", action="store_true", help="Resume checkpoint, must set --load_path"
    )
    parser.add_argument(
        "--resume_latest",
        action="store_true",
        help="Resume latest checkpoint available",
    )
    parser.add_argument(
        "--visualize", action="store_true", help="Visualize images and points"
    )
    parser.add_argument(
        "--log_interval", type=int, default=25, help="Frequency of logs"
    )

    # KeyMorph
    parser.add_argument(
        "--num_keypoints", type=int, required=True, help="Number of keypoints"
    )
    parser.add_argument("--loss_fn", type=str, required=True, help="Loss function")
    parser.add_argument(
        "--transform_type", type=str, required=True, help="Type of keypoint alignment"
    )
    parser.add_argument(
        "--max_train_keypoints",
        type=int,
        default=32,
        help="Number of keypoints to subsample TPS, to save memory",
    )
    parser.add_argument(
        "--max_train_seg_channels",
        type=int,
        default=None,
        help="Number of channels to compute Dice loss, to save memory",
    )
    parser.add_argument(
        "--kp_layer",
        type=str,
        default="com",
        choices=["com", "linear"],
        help="Keypoint layer module to use",
    )
    parser.add_argument(
        "--kpconsistency_coeff",
        type=float,
        default=0,
        help="Minimize keypoint consistency loss",
    )
    parser.add_argument(
        "--weighted_kp_align",
        type=str,
        default=None,
        choices=["variance", "power"],
        help="Type of weighting to use for keypoints",
    )
    parser.add_argument(
        "--compute_subgrids_for_tps",
        action="store_true",
        help="Use subgrids for computing TPS",
    )
    parser.add_argument(
        "--num_subgrids",
        type=int,
        default=4,
        help="Number of subgrids for computing TPS",
    )
    parser.add_argument(
        "--max_random_affine_augment_params",
        nargs="*",
        type=float,
        default=(0.0, 0.0, 0.0, 0.0),
        help="Maximum of affine augmentations during training",
    )
    parser.add_argument(
        "--align_keypoints_in_real_world_coords",
        action="store_true",
        help="Align keypoints in real world coordinates",
    )

    # CNN backbone
    parser.add_argument(
        "--backbone",
        type=str,
        default="conv",
        help="Keypoint extractor module to use",
    )
    parser.add_argument(
        "--num_truncated_layers_for_truncatedunet",
        type=int,
        default=1,
        help="Number of truncated layers for truncated unet",
    )
    parser.add_argument(
        "--num_levels_for_unet",
        type=int,
        default=4,
        help="Number of levels for unet",
    )

    # Data
    parser.add_argument(
        "--data_path",
        type=str,
        required=True,
        help="Path to data",
    )
    parser.add_argument(
        "--train_dataset",
        type=str,
        required=True,
        help="Training dataset to use: csv, ixi, or oasis",
    )
    parser.add_argument(
        "--oasis_group_a_spacing",
        type=float,
        nargs=3,
        default=None,
        help="OASIS only: resample group A subjects to this (R, A, S) spacing in mm, e.g. 1 1 2",
    )
    parser.add_argument(
        "--oasis_group_b_spacing",
        type=float,
        nargs=3,
        default=None,
        help="OASIS only: resample group B subjects to this (R, A, S) spacing in mm, e.g. 1 2 1",
    )
    parser.add_argument(
        "--oasis_group_seed",
        type=int,
        default=23,
        help="OASIS only: seed for the deterministic A/B subject split",
    )
    parser.add_argument(
        "--oasis_all_val_pairs",
        action="store_true",
        help="OASIS eval only: score every ordered pair of the validation subjects "
             "instead of the official Learn2Reg pairs (no submission is written)",
    )
    parser.add_argument(
        "--mix_modalities",
        action="store_true",
        help="Whether or not to mix modalities amongst image pairs",
    )
    parser.add_argument("--num_workers", type=int, default=1, help="Num workers")
    parser.add_argument(
        "--num_test_subjects", type=int, default=100, help="Num test subjects"
    )
    parser.add_argument(
        "--aug_strategy",
        type=str,
        default="baseline",
        choices=["baseline", "spatial", "spatial+intensity"],
        help="Which augmentation recipe to use from hyperparameters.py",
    )

    # ML
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size")
    parser.add_argument(
        "--norm_type",
        type=str,
        default="instance",
        choices=["none", "instance", "batch", "group"],
        help="Normalization type",
    )
    parser.add_argument("--lr", type=float, default=3e-6, help="Learning rate")
    parser.add_argument("--epochs", type=int, default=2000, help="Training Epochs")
    parser.add_argument(
        "--steps_per_epoch",
        type=int,
        default=8,
        help="Number of gradient steps per epoch",
    )
    parser.add_argument(
        "--affine_slope",
        type=int,
        default=-1,
        help="Constant to control how slow to increase augmentation. If negative, disabled.",
    )
    parser.add_argument(
        "--loss_alpha", 
        type=float, 
        default=0.5, 
        help="Weighting factor for combined losses (e.g., mse+ssim)"
    )
    parser.add_argument(
        "--lambda_dispersion", 
        type=float, 
        default=0.5, 
        help="Weighting factor for the spatial dispersion loss"
    )
    parser.add_argument(
        "--lambda_mask", 
        type=float, 
        default=0.5, 
        help="Weighting factor for the mask-guided points loss"
    )

    # Miscellaneous
    parser.add_argument(
        "--run_mode",
        required=True,
        choices=["train", "pretrain", "eval"],
        help="Run mode",
    )
    parser.add_argument("--debug_mode", action="store_true", help="Debug mode")
    parser.add_argument(
        "--seed", type=int, default=23, help="Random seed use to sort the training data"
    )
    parser.add_argument("--dim", type=int, default=3)
    parser.add_argument("--use_amp", action="store_true", help="Use AMP")
    parser.add_argument(
        "--training_check", action="store_true",
        help="Check OASIS training losses, gradients, weight updates, and GPU memory",
    )
    parser.add_argument(
        "--early_stop_val_subjects", type=int, default=None,
        help="Limit validation pairs for a short training check; default validates all pairs",
    )
    parser.add_argument(
        "--early_stop_eval_subjects",
        type=int,
        default=None,
        help="Early stop number of test subjects for fast eval",
    )
    parser.add_argument(
        "--num_resolutions_for_itkelastix", type=int, default=4, help="Num resolutions"
    )
    parser.add_argument(
        "--use_checkpoint",
        action="store_true",
        help="Use torch.utils.checkpoint",
    )
    parser.add_argument(
        "--use_profiler",
        action="store_true",
        help="Use torch profiler",
    )
    parser.add_argument(
        "--skip_if_completed",
        action="store_true",
        help="If set, skips the registration if the output exists",
    )

    # Weights & Biases
    parser.add_argument("--use_wandb", action="store_true", help="Use Wandb")
    parser.add_argument(
        "--wandb_api_key_path",
        type=str,
        help="Path to Weights & Biases API Key. If use_wandb is set to True and this argument is not specified, user will be prompted to authenticate.",
    )
    parser.add_argument(
        "--wandb_kwargs",
        nargs="*",
        action=ParseKwargs,
        default={},
        help="keyword arguments for wandb.init() passed as key1=value1 key2=value2",
    )

    args = parser.parse_args()
    if args.training_check and (args.run_mode != "train" or args.train_dataset != "oasis"):
        parser.error("--training_check requires --run_mode train --train_dataset oasis")
    if args.oasis_all_val_pairs and (args.run_mode != "eval" or args.train_dataset != "oasis"):
        parser.error("--oasis_all_val_pairs requires --run_mode eval --train_dataset oasis")
    group_spacings = (args.oasis_group_a_spacing, args.oasis_group_b_spacing)
    if any(spacing is not None for spacing in group_spacings):
        if args.train_dataset != "oasis":
            parser.error("--oasis_group_*_spacing requires --train_dataset oasis")
        if any(spacing is None for spacing in group_spacings):
            parser.error("Give both --oasis_group_a_spacing and --oasis_group_b_spacing")
        if any(value <= 0 for spacing in group_spacings for value in spacing):
            parser.error("OASIS group spacings must be positive")
    if args.early_stop_val_subjects is not None and args.early_stop_val_subjects < 1:
        parser.error("--early_stop_val_subjects must be positive")
    if args.training_check and (args.epochs < 1 or args.steps_per_epoch < 1):
        parser.error("Training checks require positive epochs and steps_per_epoch")
    # OASIS uses voxel centers consistently with grid_sample(align_corners=False).
    # Persist the convention in args.json; older datasets keep their defaults.
    args.voxel_center_coords = args.train_dataset == "oasis"
    # Large-volume OASIS backward passes overflow at the default 65536 scale.
    args.amp_init_scale = 128.0 if args.train_dataset == "oasis" else 65536.0
    args.val_sampling_seed = args.seed if args.train_dataset == "oasis" else None
    return args


def create_dirs(args):
    arg_dict = vars(deepcopy(args))

    # Path to save outputs
    if args.run_mode == "eval":
        prefix = "__eval__"
    elif args.run_mode == "pretrain":
        prefix = "__pretrain__"
    else:
        prefix = "__training__"
    arguments = (
        prefix
        + args.job_name
    )

    args.model_dir = Path(args.save_dir) / arguments
    if not os.path.exists(args.model_dir) and not args.debug_mode:
        print("Creating directory: {}".format(args.model_dir))
        os.makedirs(args.model_dir)

    if args.run_mode == "eval":
        args.model_eval_dir = args.model_dir / "eval"
        if not os.path.exists(args.model_eval_dir) and not args.debug_mode:
            os.makedirs(args.model_eval_dir)

    else:
        args.model_ckpt_dir = args.model_dir / "checkpoints"
        if not os.path.exists(args.model_ckpt_dir) and not args.debug_mode:
            os.makedirs(args.model_ckpt_dir)
        args.model_img_dir = args.model_dir / "train_img"
        if not os.path.exists(args.model_img_dir) and not args.debug_mode:
            os.makedirs(args.model_img_dir)

    # Write arguments to json
    if not args.debug_mode:
        with open(os.path.join(args.model_dir, "args.json"), "w") as outfile:
            json.dump(arg_dict, outfile, sort_keys=True, indent=4)


def set_seed(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)


def get_data(train_transform, val_transform, args):
    if args.train_dataset == "csv":
        dataset = csv_dataset.CSVDataset(args.data_path)
    elif args.train_dataset == "ixi":
        dataset = ixi_dataset.IXIDataset(args.data_path)
    elif args.train_dataset == "oasis":
        if args.max_train_seg_channels is not None:
            raise ValueError("OASIS uses all 36 label channels; omit --max_train_seg_channels")
        group_spacings = None
        if args.oasis_group_a_spacing is not None:
            group_spacings = {"A": tuple(args.oasis_group_a_spacing), "B": tuple(args.oasis_group_b_spacing)}
        dataset = oasis_dataset.OASISDataset(args.data_path, group_spacings=group_spacings,
                                             group_seed=args.oasis_group_seed,
                                             all_val_pairs=args.oasis_all_val_pairs)
        if group_spacings is not None:
            print(f"OASIS group spacings {group_spacings}, subjects per group {dataset.group_counts()}")
    else:
        raise ValueError('Invalid dataset "{}"'.format(args.train_dataset))

    loaders_dict = dataset.get_loaders(
        args.batch_size,
        args.num_workers,
        args.mix_modalities,
        train_transform=train_transform,
        val_transform=val_transform,
        list_of_test_mods=hps.EVAL_UNI_NAMES,
        seed=getattr(args, "seed", 23),
    )
    args.seg_available = dataset.seg_available
    args.num_seg_classes = getattr(dataset, "num_seg_classes", None)
    return loaders_dict


def get_model(args):
    # CNN, i.e. keypoint extractor
    if args.backbone == "conv":
        network = ConvNet(
            args.dim,
            1,
            args.num_keypoints,
            norm_type=args.norm_type,
        )
    elif args.backbone == "unet":
        if args.dim == 2:
            network = UNet2D(
                1,
                args.num_keypoints,
                final_sigmoid=False,
                f_maps=64,
                layer_order="gcr",
                num_groups=8,
                num_levels=args.num_levels_for_unet,
                is_segmentation=False,
                conv_padding=1,
            )
        if args.dim == 3:
            network = UNet3D(
                1,
                args.num_keypoints,
                final_sigmoid=False,
                f_maps=32,  # Used by nnUNet
                layer_order="gcr",
                num_groups=8,
                num_levels=args.num_levels_for_unet,
                is_segmentation=False,
                conv_padding=1,
                use_checkpoint=args.use_checkpoint,
            )
    elif args.backbone == "truncatedunet":
        if args.dim == 3:
            network = TruncatedUNet3D(
                1,
                args.num_keypoints,
                args.num_truncated_layers_for_truncatedunet,
                final_sigmoid=False,
                f_maps=32,  # Used by nnUNet
                layer_order="gcr",
                num_groups=8,
                num_levels=args.num_levels_for_unet,
                is_segmentation=False,
                conv_padding=1,
            )
    else:
        raise ValueError('Invalid keypoint extractor "{}"'.format(args.backbone))
    network = torch.nn.DataParallel(network)

    # Keypoint model
    registration_model = KeyMorph(
        network,
        args.num_keypoints,
        args.dim,
        keypoint_layer=args.kp_layer,
        use_amp=args.use_amp,
        use_checkpoint=args.use_checkpoint,
        max_train_keypoints=args.max_train_keypoints,
        weight_keypoints=args.weighted_kp_align,
        align_keypoints_in_real_world_coords=args.align_keypoints_in_real_world_coords,
        voxel_center_coords=getattr(args, "voxel_center_coords", False),
    )
    registration_model.to(args.device)
    script_utils.summary(registration_model)
    return registration_model


def main():
    args = parse_args()
    if args.debug_mode:
        args.steps_per_epoch = 1
        args.early_stop_eval_subjects = 1
    pprint(vars(args))

    # Create run directories
    create_dirs(args)

    # Select GPU
    if torch.cuda.is_available():
        args.device = torch.device("cuda")
    else:
        print("WARNING! No GPU available, using the CPU instead...")
        args.device = torch.device("cpu")
    print("Number of GPUs: {}".format(torch.cuda.device_count()))
    if args.training_check and args.device.type != "cuda":
        raise RuntimeError("The OASIS training check requires a Slurm GPU allocation")

    # Set seed
    set_seed(args)

    # Data
    preserve_labels = args.train_dataset == "oasis"
    train_transform = hps.get_train_transform(args.aug_strategy, preserve_labels=preserve_labels)
    val_transform = hps.get_train_transform("baseline", preserve_labels=True) if preserve_labels else hps.VAL_TRANSFORM
    loaders = get_data(train_transform, val_transform, args)

    # Model
    registration_model = get_model(args)

    # Optimizer
    optimizer = torch.optim.Adam(registration_model.parameters(), lr=args.lr)

    # Checkpoint loading
    if args.resume_latest:
        args.resume = True
        args.load_path = script_utils.get_latest_epoch_file(args.model_ckpt_dir, args)
        if args.load_path is None:
            raise ValueError(
                f"No checkpoint found to resume from: {args.model_ckpt_dir}"
            )
    if args.load_path is not None:
        print(f"Loading checkpoint from {args.load_path}")
        if args.train_dataset == "oasis" and args.run_mode == "train" and not args.resume:
            ckpt_state, registration_model = script_utils.load_checkpoint(
                args.load_path, registration_model, device=args.device,
            )
            del ckpt_state
            print("Initialized OASIS weights; Adam starts fresh at the requested learning rate.")
        else:
            ckpt_state, registration_model, optimizer = script_utils.load_checkpoint(
                args.load_path,
                registration_model,
                optimizer,
                device=args.device,
            )

    if args.run_mode == "eval":
        assert args.load_path is not None, "Need to load a checkpoint for eval"
        assert args.batch_size == 1, ":("
        registration_model.eval()

        if args.train_dataset == "oasis":
            from scripts.oasis_register_eval import run_oasis_eval

            run_oasis_eval(loaders["eval"], registration_model, args)
            print("\nOASIS 2021 evaluation done!")
            return

        list_of_eval_unimodal_names = hps.EVAL_UNI_NAMES
        list_of_eval_multimodal_names = hps.EVAL_MULTI_NAMES
        list_of_eval_metrics = hps.EVAL_METRICS
        list_of_eval_augs = hps.EVAL_AUGS
        list_of_eval_aligns = hps.EVAL_KP_ALIGNS

        print("\n\nStarting evaluation...")
        # Pairwise Unimodal
        experiment_name = "unimodal"
        json_path = args.model_eval_dir / f"summary_{experiment_name}.json"
        if not os.path.exists(json_path):
            eval_metrics = run_eval(
                loaders["eval"],
                registration_model,
                list_of_eval_metrics,
                list_of_eval_unimodal_names,
                list_of_eval_augs,
                list_of_eval_aligns,
                args,
                save_dir_prefix=experiment_name,
            )
            if not args.debug_mode:
                save_dict_as_json(eval_metrics, json_path)
        else:
            print("-> Skipping eval on", experiment_name)

        # Pairwise Multimodal
        experiment_name = "multimodal"
        json_path = args.model_eval_dir / f"summary_{experiment_name}.json"
        if not os.path.exists(json_path):
            eval_metrics = run_eval(
                loaders["eval"],
                registration_model,
                list_of_eval_metrics,
                list_of_eval_multimodal_names,
                list_of_eval_augs,
                list_of_eval_aligns,
                args,
                save_dir_prefix=experiment_name,
            )
            if not args.debug_mode:
                save_dict_as_json(eval_metrics, json_path)
        else:
            print("-> Skipping eval on", experiment_name)

        print("\nEvaluation done!")

    elif args.run_mode == "pretrain":
        registration_model.train()
        train_loss = []

        if args.use_wandb and not args.debug_mode:
            initialize_wandb(args)

        if args.resume:
            start_epoch = ckpt_state["epoch"] + 1
            # Load random keypoints from checkpoint
            ref_points = ckpt_state["ref_points"]
            # run_pretrain only reads the reference points.
            ref_subject = {"points": ref_points}
        else:
            start_epoch = 1
            # Extract random keypoints from reference subject, which is any random training subject
            ref_subject = next(iter(loaders["pretrain"]))
            ref_img = ref_subject["img"][tio.DATA].float()
            print("sampling random keypoints...")
            if args.align_keypoints_in_real_world_coords:
                ref_points = keymorph_utils.sample_valid_coordinates(
                    ref_img,
                    args.num_keypoints,
                    args.dim,
                    point_space="voxel",
                    indexing="ij",
                )
                affine = ref_subject["img"]["affine"].float().to(ref_img.device)
                voxel_shapes = torch.tensor(ref_img.shape[2:]).to(ref_img)
                ref_points = keymorph_utils.convert_points_voxel2real(
                    ref_points, affine
                )

            else:
                ref_points = keymorph_utils.sample_valid_coordinates(
                    ref_img,
                    args.num_keypoints,
                    args.dim,
                    point_space="norm",
                    indexing="ij",
                )
                ref_points = ref_points * 2 - 1
            ref_points = ref_points.repeat(args.batch_size, 1, 1)
            ref_subject["points"] = ref_points
            if args.visualize:
                if args.align_keypoints_in_real_world_coords:
                    ref_points_viz = keymorph_utils.convert_points_real2norm(
                        ref_points, affine, voxel_shapes
                    )
                else:
                    ref_points_viz = ref_points
                imshow_img_and_points_3d(
                    ref_img[0, 0].cpu().detach().numpy(),
                    ref_points_viz[0].cpu().detach().numpy(),
                    suptitle="Reference subject img and points",
                    projection=True,
                    point_space="norm",
                    keypoint_indexing="ij",
                )

        for epoch in range(start_epoch, args.epochs + 1):
            args.curr_epoch = epoch
            epoch_stats = run_pretrain(
                loaders["pretrain"],
                ref_subject,
                registration_model,
                optimizer,
                args,
            )

            if "loss" in epoch_stats:
                train_loss.append(epoch_stats["loss"])
            else:
                print(f"[Warning] 'loss' not found in epoch_stats at epoch {epoch}. Skipping append.")

            print(f"Epoch {epoch}/{args.epochs}")
            for name, metric in epoch_stats.items():
                print(f"[Train Stat] {name}: {metric:.5f}")

            if args.use_wandb and not args.debug_mode:
                wandb.log(epoch_stats)

            # Save model
            if epoch % args.log_interval == 0 and not args.debug_mode:
                state = {
                    "epoch": epoch,
                    "args": args,
                    "state_dict": registration_model.backbone.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "ref_points": ref_points,
                }
                torch.save(
                    state,
                    os.path.join(
                        args.model_ckpt_dir,
                        "pretrained_epoch{}_model.pth.tar".format(epoch),
                    ),
                )
    else:
        # --- Standard Training Mode ---
        train_loss = []
        best_val_loss = float('inf') # Track the best validation metric
        # Retain the OASIS scaler across epochs so its adaptive state persists.
        training_scaler = (
            torch.amp.GradScaler("cuda", init_scale=args.amp_init_scale)
            if args.use_amp and args.train_dataset == "oasis" else None
        )
        if args.training_check:
            args.training_check_steps = []
            torch.cuda.reset_peak_memory_stats(args.device)

        if args.use_wandb and not args.debug_mode:
            initialize_wandb(args)

        if args.resume:
            start_epoch = ckpt_state["epoch"] + 1
            best_val_loss = ckpt_state.get(
                "best_val_loss", ckpt_state.get("val_loss", float("inf"))
            )
            best_path = os.path.join(args.model_ckpt_dir, "best_val_model.pth.tar")
            if os.path.isfile(best_path):
                best_state = torch.load(best_path, map_location="cpu", weights_only=False)
                best_val_loss = min(best_val_loss, best_state["val_loss"])
            optimizer_steps = sorted({
                int(state["step"]) for state in optimizer.state.values() if "step" in state
            })
            print(f"Resuming at epoch {start_epoch}/{args.epochs}; "
                  f"best validation loss {best_val_loss:.8f}; "
                  f"optimizer steps {optimizer_steps}; "
                  f"learning rates {[group['lr'] for group in optimizer.param_groups]}")
        else:
            start_epoch = 1

        for epoch in range(start_epoch, args.epochs + 1):
            args.curr_epoch = epoch
            print(f"\nEpoch {epoch}/{args.epochs}")
            
            # 1. TRAIN
            registration_model.train()
            epoch_stats = run_train(
                loaders["train"],
                registration_model,
                optimizer,
                args,
                scaler=training_scaler,
            )
            
            # 2. VALIDATE (New Step)
            registration_model.eval()
            val_stats = run_val( # You will need to write this function
                loaders["val"],
                registration_model,
                args,
            )
            if args.training_check:
                for stage, stats in (("training", epoch_stats), ("validation", val_stats)):
                    if "loss" not in stats or not all(np.isfinite(value) for value in stats.values()):
                        raise FloatingPointError(f"Missing or non-finite {stage} metrics: {stats}")
            val_loss = val_stats["loss"]
            is_best = val_loss < best_val_loss
            best_val_loss = min(best_val_loss, val_loss)

            # --- Logging ---
            if "loss" in epoch_stats:
                train_loss.append(epoch_stats["loss"])
            
            for metric_name, metric in epoch_stats.items():
                print(f"[Train Stat] {metric_name}: {metric:.5f}")
            for metric_name, metric in val_stats.items():
                print(f"[Val Stat] {metric_name}: {metric:.5f}")

            if args.use_wandb and not args.debug_mode:
                # Log both train and val stats
                wandb.log({**epoch_stats, **{f"val_{k}": v for k, v in val_stats.items()}})

            # 3. SAVE CHECKPOINTS
            if not args.debug_mode:
                state = {
                    "epoch": epoch,
                    "args": args,
                    "state_dict": registration_model.backbone.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "val_loss": val_loss,
                    "best_val_loss": best_val_loss,
                }

                if args.resume and args.train_dataset == "csv":
                    last_path = args.model_ckpt_dir / "last_model.pth.tar"
                    temporary = last_path.with_suffix(last_path.suffix + ".tmp")
                    torch.save(state, temporary)
                    os.replace(temporary, last_path)
                
                # Save regular interval checkpoint
                if epoch % args.log_interval == 0:
                    torch.save(
                        state,
                        os.path.join(
                            args.model_ckpt_dir,
                            "epoch{}_trained_model.pth.tar".format(epoch),
                        ),
                    )
                
                # Save BEST model based on validation loss
                if is_best:
                    print(f"--> New best validation loss: {best_val_loss:.5f} at epoch {epoch}. Saving model.")
                    torch.save(
                        state,
                        os.path.join(args.model_ckpt_dir, f"best_val_model.pth.tar")
                    )

            if args.training_check:
                torch.cuda.synchronize(args.device)
                validation_count = len(loaders["val"].dataset)
                report = {
                    "complete": epoch == args.epochs,
                    "model": "RKM" if args.align_keypoints_in_real_world_coords else "KM",
                    "num_keypoints": args.num_keypoints,
                    "num_seg_classes": args.num_seg_classes,
                    "loss_fn": args.loss_fn,
                    "transform_type": args.transform_type,
                    "aug_strategy": args.aug_strategy,
                    "seed": args.seed,
                    "initial_checkpoint": args.load_path,
                    "checkpoint": str(args.model_ckpt_dir / "best_val_model.pth.tar"),
                    "epochs": args.epochs,
                    "steps_per_epoch": args.steps_per_epoch,
                    "optimizer_steps": len(args.training_check_steps),
                    "optimizer_lrs": [group["lr"] for group in optimizer.param_groups],
                    "amp_init_scale": args.amp_init_scale if args.use_amp else None,
                    "steps": args.training_check_steps,
                    "validation_pairs": min(validation_count, args.early_stop_val_subjects or validation_count),
                    "train_stats": epoch_stats,
                    "val_stats": val_stats,
                    "gpu": torch.cuda.get_device_name(args.device),
                    "peak_allocated_gib": torch.cuda.max_memory_allocated(args.device) / 2**30,
                    "peak_reserved_gib": torch.cuda.max_memory_reserved(args.device) / 2**30,
                    "gpu_total_gib": torch.cuda.get_device_properties(args.device).total_memory / 2**30,
                }
                save_dict_as_json(report, args.model_dir / "training_check.json")
                print(f"[Training check] Passed {len(args.training_check_steps)} optimizer steps; "
                      f"peak GPU allocation {report['peak_allocated_gib']:.2f} GiB")


if __name__ == "__main__":
    main()
