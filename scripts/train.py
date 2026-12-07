import os
import torch
import numpy as np
import torchio as tio
import time
import math
from itertools import islice
from torch.profiler import profile, record_function, ProfilerActivity

from keymorph.utils import align_img, one_hot, one_hot_subsampled_pair
from keymorph.viz_tools import imshow_registration_2d, imshow_registration_3d
from keymorph.augmentation import random_affine_augment
import keymorph.loss_ops as loss_ops
from keymorph.pytorch_ssim import SSIM3D,MS_SSIM3D

from scripts.script_utils import aggregate_dicts, aggregate_dicts, compute_metrics_and_loss


def check_gradients(model):
    """Inspect unscaled gradients and retain one weight to verify an update."""
    squared_norm = 0.0
    gradient_tensors = 0
    watched = None
    for name, parameter in model.named_parameters():
        gradient = parameter.grad
        if gradient is None:
            continue
        if not torch.isfinite(gradient).all():
            raise FloatingPointError(f"Non-finite gradient in {name}")
        norm = gradient.detach().float().norm().item()
        squared_norm += norm * norm
        gradient_tensors += 1
        if watched is None and norm > 0:
            watched = (name, parameter, parameter.detach().clone())
    if watched is None or not math.isfinite(squared_norm) or squared_norm == 0:
        raise RuntimeError("Training check requires finite, nonzero parameter gradients")
    return {"gradient_l2": math.sqrt(squared_norm), "gradient_tensors": gradient_tensors}, watched


def check_parameter_update(watched):
    name, parameter, before = watched
    if not torch.isfinite(parameter).all():
        raise FloatingPointError(f"Non-finite parameter after optimizer step: {name}")
    delta = (parameter.detach() - before).abs().max().item()
    if delta == 0:
        raise RuntimeError(f"Optimizer did not update {name}")
    return {"updated_parameter": name, "parameter_update_max": delta}


def print_dimension_info(fixed, moving):
    """Print detailed dimension information for debugging"""
    print("\n=== DIMENSION DEBUGGING INFO ===")
    
    # Print image paths
    print(f"Fixed image path: {fixed['img']['path']}")
    print(f"Moving image path: {moving['img']['path']}")
    
    # Print segmentation paths if available
    if 'seg' in fixed:
        print(f"Fixed segmentation path: {fixed['seg']['path']}")
    if 'seg' in moving:
        print(f"Moving segmentation path: {moving['seg']['path']}")
    
    # Print dimensions
    img_f, img_m = fixed["img"][tio.DATA], moving["img"][tio.DATA]
    print(f"Fixed image dimensions: {img_f.shape}")
    print(f"Moving image dimensions: {img_m.shape}")
    
    if 'seg' in fixed and 'seg' in moving:
        seg_f, seg_m = fixed["seg"][tio.DATA], moving["seg"][tio.DATA]
        print(f"Fixed segmentation dimensions: {seg_f.shape}")
        print(f"Moving segmentation dimensions: {seg_m.shape}")


def run_train(train_loader, registration_model, optimizer, args, scaler=None):
    """Train for one epoch.

    Args:
        train_loader: Dataloader which returns pair of TorchIO subjects per iteration
        registration_model: Registration model
        optimizer: Pytorch optimizer
        args: Other script arguments
    """
    start_time = time.time()

    if args.use_amp and scaler is None:
        scaler = torch.amp.GradScaler("cuda", init_scale=getattr(args, "amp_init_scale", 65536.0))

    registration_model.train()

    res = []

    transform_type = args.transform_type
    loss_fn = args.loss_fn
    max_random_params = args.max_random_affine_augment_params
    training_check = getattr(args, "training_check", False)

    for step_idx, subjects in enumerate(islice(train_loader, args.steps_per_epoch)):
        fixed, moving = subjects
        print_dimension_info(fixed,moving)

        # Get images and segmentations from TorchIO subject
        img_f, img_m = fixed["img"][tio.DATA], moving["img"][tio.DATA]
        aff_f, aff_m = fixed["img"]["affine"], moving["img"]["affine"]
        print("img_f prod:" + str(np.prod(img_f.shape)))
        # if np.prod(img_f.shape) >= 77594624: # TO DELETE
        if np.prod(img_f.shape) >= 24000000: # TO DELETE
            # print("Skipping large image")
            print("LARGE RESOLUTION IMAGE")
            print("img_f path:"+ str(fixed['img']['path']))
            continue

        print("img_m prod:" + str(np.prod(img_m.shape)))
        # if np.prod(img_m.shape) >= 77594624:
        if np.prod(img_m.shape) >= 24000000:
            # print("Skipping large image")
            print("LARGE RESOLUTION IMAGE")
            print("img_m path:"+ str(moving['img']['path']))
            continue
        print("step: " + str(step_idx))

        if args.seg_available:
            seg_f, seg_m = fixed["seg"][tio.DATA], moving["seg"][tio.DATA]
            # One-hot encode segmentations
            if np.prod(seg_f.shape) >= 23000000: # TO DELETE
            # print("Skipping large image")
                print("LARGE RESOLUTION IMAGE")
                print("seg_f path:"+ str(fixed['seg']['path']))
                continue
            # if np.prod(img_m.shape) >= 77594624:
            if np.prod(seg_m.shape) >= 23000000:
                # print("Skipping large image")
                print("LARGE RESOLUTION IMAGE")
                print("seg_m path:"+ str(moving['seg']['path']))
                continue
            print("seg_f shape before one-hot: " + str(seg_f.shape))
            print("seg_m shape before one-hot: " + str(seg_m.shape))

            if getattr(args, "num_seg_classes", None) is not None:
                seg_f = one_hot(seg_f, num_classes=args.num_seg_classes)
                seg_m = one_hot(seg_m, num_classes=args.num_seg_classes)
            elif args.max_train_seg_channels is not None:
                seg_f, seg_m = one_hot_subsampled_pair(
                    seg_f.long(), seg_m.long(), args.max_train_seg_channels
                )
            else:
                if len(np.unique(seg_f)) == 13 or len(np.unique(seg_m)) == 13:
                    print("something is wrong...")
                    print("number of classes: " + str(len(np.unique(seg_f))))
                    print("number of classes: " + str(len(np.unique(seg_m))))
                    seg_f = one_hot(seg_f)
                    seg_m = one_hot(seg_m)
                    continue
                # else:
                #     print("Seg doesn't have 4 organs..")
                #     print("number of classes: " + str(len(np.unique(seg_f))))
                #     print("number of classes: " + str(len(np.unique(seg_m))))

                #     print("Shape seg fixed " + str(seg_f.size()))
                #     print("Shape seg moving " + str(seg_m.size()))
                #     print("Shape image fixed " + str(img_f.size()))
                #     print("Shape image moving " + str(img_m.size()))

                #     seg_f = one_hot(seg_f)
                #     seg_m = one_hot(seg_m)
                #     print("Shape seg fixed " + str(seg_f.size()))
                #     print("Shape seg moving " + str(seg_m.size()))
                #     continue
                

        assert (
            img_f.shape[1] == 1
        ), f"Fixed image must have 1 channel:\n --> {fixed['img']['path']}: {img_f.shape}"
        assert (
            img_m.shape[1] == 1
        ), f"Moving image must have 1 channel:\n--> {moving['img']['path']}: {img_m.shape}"

        # Move to device
        img_f = img_f.float().to(args.device)
        img_m = img_m.float().to(args.device)
        aff_f = aff_f.float().to(args.device)
        aff_m = aff_m.float().to(args.device)
        if args.seg_available:
            seg_f = seg_f.float().to(args.device)
            seg_m = seg_m.float().to(args.device)

        # Explicitly augment moving image # TODO COMMENTED IT. YET, DIDN'T TRAIN AFTER COMMENTING
        # if args.affine_slope >= 0:
        #     scale_augment = np.clip(args.curr_epoch / args.affine_slope, None, 1)
        # else:
        #     scale_augment = 1
        scale_augment = 1
        if getattr(args, "train_dataset", None) == "oasis":
            # TorchIO already applies the selected OASIS augmentation while
            # retaining physical geometry. The legacy extra warp uses endpoint
            # grids and would resample even an identity augmentation.
            if any(max_random_params):
                raise ValueError("Use --aug_strategy for OASIS spatial augmentation; keep --max_random_affine_augment_params at zero")
        elif args.seg_available:
            print("max random params: "+str(max_random_params))
            img_m, seg_m, aug_affine = random_affine_augment(
                img_m,
                seg=seg_m,
                max_random_params=max_random_params,
                scale_params=scale_augment,
                return_affine_matrix=True,
            )
        else:
            img_m, aug_affine = random_affine_augment(
                img_m,
                max_random_params=max_random_params,
                scale_params=scale_augment,
                return_affine_matrix=True,
            )
        # # New moving affine matrix is the composition of the original affine matrix and the augmentation matrix
        if getattr(args, "train_dataset", None) != "oasis":
            aff_m = torch.bmm(aff_m, aug_affine)

        optimizer.zero_grad()
        with torch.set_grad_enabled(True):
            if args.use_profiler:
                with profile(
                    enabled=args.use_profiler,
                    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                    with_stack=True,
                    profile_memory=True,
                    experimental_config=torch._C._profiler._ExperimentalConfig(
                        verbose=True
                    ),
                ) as prof:
                    with record_function("model_inference"):
                        registration_results = registration_model(
                            img_f,
                            img_m,
                            transform_type=transform_type,
                            return_aligned_points=args.visualize,
                            aff_f=aff_f,
                            aff_m=aff_m,
                        )[transform_type]
                print(
                    prof.key_averages(group_by_stack_n=5).table(
                        sort_by="self_cuda_memory_usage"
                    )
                )
            else:
                registration_results = registration_model(
                    img_f,
                    img_m,
                    transform_type=transform_type,
                    return_aligned_points=args.visualize,
                    aff_f=aff_f,
                    aff_m=aff_m,
                )[transform_type]
            grid = registration_results["grid"]
            align_type = transform_type
            tps_lmbda = registration_results["tps_lmbda"]
            points_m = registration_results["points_m"]
            points_f = registration_results["points_f"]
            if "points_a" in registration_results:
                points_a = registration_results["points_a"]
            points_weights = registration_results["points_weights"]

            img_a = align_img(grid, img_m)
            if args.seg_available:
                seg_a = align_img(
                    grid, seg_m
                )  # Note we use bilinear interpolation here so that backprop works

            # Compute unified metrics and loss
            metrics, loss = compute_metrics_and_loss(
                args, img_f, img_a, 
                seg_f=seg_f if args.seg_available else None, 
                seg_a=seg_a if args.seg_available else None, 
                seg_m=seg_m if args.seg_available else None,
                points_f=points_f, 
                points_m=points_m
            )

        # Perform backward pass
        if training_check and not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite training loss at step {step_idx}")
        if args.use_amp:
            print("LOSS :" + str(loss))
            scaler.scale(loss).backward()
            if training_check:
                scaler.unscale_(optimizer)
        else:
            print("LOSS :" + str(loss))
            loss.backward()

        if training_check:
            gradient_stats, watched = check_gradients(registration_model)

        if args.use_amp:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        if training_check:
            update_stats = check_parameter_update(watched)
            check = {"epoch": args.curr_epoch, "step": step_idx + 1,
                     "loss": loss.detach().item(), **gradient_stats, **update_stats,
                     "fixed": str(fixed["img"]["path"][0]),
                     "moving": str(moving["img"]["path"][0]),
                     "amp_scale": scaler.get_scale() if args.use_amp else None,
                     "tps_lambda": None if tps_lmbda is None else tps_lmbda.detach().item()}
            args.training_check_steps.append(check)
            print(f"[Training check] {check}")
            del watched

        # Keypoint consistency loss
        # if args.kpconsistency_coeff > 0:
        #     mods = np.random.choice(len(moving_loaders), size=2, replace=False)
        #     rand_subject = np.random.randint(0, len(moving_iter))
        #     sub1 = moving_loaders[mods[0]].dataset[rand_subject]
        #     sub2 = moving_loaders[mods[1]].dataset[rand_subject]

        #     sub1 = sub1["img"][tio.DATA].float().to(args.device).unsqueeze(0)
        #     sub2 = sub2["img"][tio.DATA].float().to(args.device).unsqueeze(0)
        #     sub1, sub2 = random_affine_augment_pair(
        #         sub1, sub2, scale_params=scale_augment
        #     )

        #     optimizer.zero_grad()
        #     with torch.set_grad_enabled(True):
        #         points1, points2 = registration_model.extract_keypoints_step(sub1, sub2)

        #     kploss = args.kpconsistency_coeff * loss_ops.MSELoss()(points1, points2)
        #     kploss.backward()
        #     optimizer.step()
        #     metrics["kploss"] = kploss

        end_time = time.time()
        metrics["epoch_time"] = end_time - start_time

        # Convert metrics to numpy
        metrics = {
            k: torch.as_tensor(v).detach().cpu().numpy().item()
            for k, v in metrics.items()
        }
        res.append(metrics)

        if args.debug_mode:
            print("\nDebugging info:")
            print(f"-> Alignment: {align_type} ")
            print(f"-> Max random params: {max_random_params} ")
            print(f"-> TPS lambda: {tps_lmbda} ")
            print(f"-> Loss: {loss_fn}")
            print(f"-> Img shapes: {img_f.shape}, {img_m.shape}")
            print(f"-> Point shapes: {points_f.shape}, {points_m.shape}")
            # print(f"-> Point weights: {points_weights}")
            print(f"-> Float16: {args.use_amp}")
            if args.seg_available:
                print(f"-> Seg shapes: {seg_f.shape}, {seg_m.shape}")

        if args.visualize:
            if args.dim == 2:
                imshow_registration_2d(
                    img_m[0, 0].cpu().detach().numpy(),
                    img_f[0, 0].cpu().detach().numpy(),
                    img_a[0, 0].cpu().detach().numpy(),
                    points_m[0].cpu().detach().numpy(),
                    points_f[0].cpu().detach().numpy(),
                    points_a[0].cpu().detach().numpy(),
                )
                if args.seg_available:
                    imshow_registration_2d(
                        seg_m[0, 0].cpu().detach().numpy(),
                        seg_f[0, 0].cpu().detach().numpy(),
                        seg_a[0, 0].cpu().detach().numpy(),
                        points_m[0].cpu().detach().numpy(),
                        points_f[0].cpu().detach().numpy(),
                        points_a[0].cpu().detach().numpy(),
                    )
            else:
                imshow_registration_3d(
                    img_m[0, 0].cpu().detach().numpy(),
                    img_f[0, 0].cpu().detach().numpy(),
                    img_a[0, 0].cpu().detach().numpy(),
                    points_m[0].cpu().detach().numpy(),
                    points_f[0].cpu().detach().numpy(),
                    points_a[0].cpu().detach().numpy(),
                    projection=True,
                    save_path=(
                        None
                        if args.debug_mode
                        else os.path.join(
                            args.model_img_dir, f"img_{args.curr_epoch}.png"
                        )
                    ),
                )
                imshow_registration_3d(
                    img_m[0, 0].cpu().detach().numpy(),
                    img_f[0, 0].cpu().detach().numpy(),
                    img_a[0, 0].cpu().detach().numpy(),
                    points_m[0].cpu().detach().numpy(),
                    points_f[0].cpu().detach().numpy(),
                    points_a[0].cpu().detach().numpy(),
                    projection=True,
                    resize=(256, 256, 256),
                    save_path=(
                        None
                        if args.debug_mode
                        else os.path.join(
                            args.model_img_dir, f"img_256x256x256_{args.curr_epoch}.png"
                        )
                    ),
                )
                if args.seg_available:
                    imshow_registration_3d(
                        seg_m.argmax(1)[0].cpu().detach().numpy(),
                        seg_f.argmax(1)[0].cpu().detach().numpy(),
                        seg_a.argmax(1)[0].cpu().detach().numpy(),
                        points_m[0].cpu().detach().numpy(),
                        points_f[0].cpu().detach().numpy(),
                        points_a[0].cpu().detach().numpy(),
                        save_path=(
                            None
                            if args.debug_mode
                            else os.path.join(
                                args.model_img_dir, f"seg_{args.curr_epoch}.png"
                            )
                        ),
                    )
    if training_check and len(res) != args.steps_per_epoch:
        raise RuntimeError(f"Expected {args.steps_per_epoch} optimizer steps; got {len(res)}")
    return aggregate_dicts(res)
