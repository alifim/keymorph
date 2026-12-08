"""Register OASIS validation pairs and score their 2021 submission fields."""

import json
from pathlib import Path

import torch
import torchio as tio
from scripts.val import validation_random_state

from scripts.oasis_benchmark import (ORIGINAL_SHAPE, evaluator_provenance, frame_transforms,
                                     grid_to_displacement, load_field, load_original_labels, make_submission,
                                     pack_field, save_field, score_field, validation_pairs, write_report)


@torch.no_grad()
def run_oasis_eval(loader, registration_model, args):
    # Match the repeatable TPS draws used during checkpoint selection, even
    # though model initialization and training consumed RNG values beforehand.
    with validation_random_state(args):
        return _run_oasis_eval(loader, registration_model, args)


def _run_oasis_eval(loader, registration_model, args):
    if args.batch_size != 1:
        raise ValueError("OASIS benchmark evaluation requires batch_size=1")
    root = Path(args.data_path).resolve()
    mapping = json.loads((root / "metadata/learn2reg2021_validation_mapping.json").read_text())
    by_path = {(root / "raw/OASIS" / record["image"]).resolve(): (int(case), record)
               for case, record in mapping["subjects"].items()}
    pairs = validation_pairs(root)
    provenance = evaluator_provenance(root)
    registration_model.eval()
    output_dir = Path(args.model_eval_dir)
    prediction_dir = output_dir / "task_03"
    configuration = {"model": "RKM" if args.align_keypoints_in_real_world_coords else "KM",
                     "num_keypoints": args.num_keypoints, "loss_fn": args.loss_fn, "transform_type": args.transform_type,
                     "aug_strategy": args.aug_strategy, "lambda_dispersion": args.lambda_dispersion,
                     "checkpoint": str(args.load_path)}
    configuration["voxel_center_coords"] = getattr(registration_model, "voxel_center_coords", False)
    configuration["group_a_spacing"] = getattr(args, "oasis_group_a_spacing", None)
    configuration["group_b_spacing"] = getattr(args, "oasis_group_b_spacing", None)
    configuration["group_seed"] = getattr(args, "oasis_group_seed", None)
    configuration["sampling_seed"] = getattr(args, "val_sampling_seed", getattr(args, "seed", 23))
    cases = []
    # Invalidate a previous completion marker before a new run, and retain each
    # scored pair if the process stops before finishing the official pair list.
    write_report(cases, output_dir, len(pairs), provenance, configuration)
    for index, (fixed, moving) in enumerate(loader):
        if args.early_stop_eval_subjects is not None and index >= args.early_stop_eval_subjects:
            break
        fixed_id, fixed_record = by_path[Path(fixed["img"]["path"][0]).resolve()]
        moving_id, moving_record = by_path[Path(moving["img"]["path"][0]).resolve()]
        if index >= len(pairs) or (fixed_id, moving_id) != pairs[index]:
            raise ValueError("OASIS loader must retain the original official validation pair order")
        if tuple(fixed_record["original_shape"]) != ORIGINAL_SHAPE or tuple(moving_record["original_shape"]) != ORIGINAL_SHAPE:
            raise ValueError("Unexpected original OASIS shape")
        path = prediction_dir / f"disp_{fixed_id:04d}_{moving_id:04d}.npz"
        tps_lambda = None
        if not (args.skip_if_completed and path.is_file()):
            img_f, img_m = fixed["img"][tio.DATA].float().to(args.device), moving["img"][tio.DATA].float().to(args.device)
            aff_f, aff_m = fixed["img"][tio.AFFINE][0].numpy(), moving["img"][tio.AFFINE][0].numpy()
            result = registration_model(img_f, img_m, transform_type=args.transform_type,
                                        return_aligned_points=False,
                                        aff_f=fixed["img"][tio.AFFINE].to(img_f),
                                        aff_m=moving["img"][tio.AFFINE].to(img_m))[args.transform_type]
            if result.get("tps_lmbda") is not None:
                tps_lambda = result["tps_lmbda"].detach().item()
            grid = result["grid"].detach().float().cpu().numpy()[0]
            original_to_fixed, moving_to_original = frame_transforms(fixed_record, moving_record, aff_f, aff_m)
            displacement = grid_to_displacement(grid, img_m.shape[2:], original_shape=ORIGINAL_SHAPE,
                                                 original_to_fixed=original_to_fixed, moving_to_original=moving_to_original)
            save_field(path, pack_field(displacement))
            del grid, displacement, result, img_f, img_m
        # Reopen the actual saved file: dtype quantization and reconstruction are
        # part of the official score, not an approximation made before exporting.
        scores = score_field(load_field(path), load_original_labels(root, fixed_id), load_original_labels(root, moving_id))
        cases.append({"fixed": fixed_id, "moving": moving_id, "prediction": str(path),
                      "tps_lambda": tps_lambda, **scores})
        report = write_report(cases, output_dir, len(pairs), provenance, configuration)
        print(f"OASIS {fixed_id:04d}->{moving_id:04d}: Dice={scores['DiceCoefficient']:.5f}, HD95={scores['HausdorffDistance95']:.5f}, SDlogJ={scores['LogJacDetStd']:.5f}")
    if not cases:
        raise ValueError("No OASIS validation pairs were evaluated")
    if report["complete"]:
        make_submission(prediction_dir, pairs, output_dir / "submission.zip")
    return report
