import os
import copy
import gc
import random
import time
import numpy as np

import torch
import torch.nn.functional as F

# Import your V-JEPA components 
from app.vjepa_2_1.models.utils.masks_dist import compute_mask_distance
from app.vjepa_2_1.models.utils.modules import Lambda_LinearWarmupHold
from app.vjepa_2_1.transforms import make_transforms
from app.vjepa_2_1.utils import (
    init_opt,
    init_video_model,
    load_checkpoint,
    normalize_nested,
)
from src.masks.multiseq_multiblock3d import MaskCollator
from src.masks.utils import apply_masks
from src.utils.logging import AverageMeter, CSVLogger, get_logger, gpu_timer

from src.datasets.pde_dataset import make_pdedataset

_GLOBAL_SEED = 0
random.seed(_GLOBAL_SEED)
np.random.seed(_GLOBAL_SEED)
torch.manual_seed(_GLOBAL_SEED)
torch.backends.cudnn.benchmark = True

logger = get_logger(__name__, force=True)

def main(args, resume_preempt=False):
    # ----------------------------------------------------------------------- #
    #  SINGLE GPU SETUP
    # ----------------------------------------------------------------------- #
    world_size = 1
    rank = 0
    if not torch.cuda.is_available():
        device = torch.device("cpu")
    else:
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)
        
    logger.info("Initialized Single GPU Training for PDE Dataset")

    # ----------------------------------------------------------------------- #
    #  PASSED IN PARAMS FROM CONFIG FILE
    # ----------------------------------------------------------------------- #
    folder = args.get("folder", "./logs")
    os.makedirs(folder, exist_ok=True)
    
    cfgs_meta = args.get("meta")
    load_model = cfgs_meta.get("load_checkpoint") or resume_preempt
    use_sdpa = cfgs_meta.get("use_sdpa", False)
    
    which_dtype = cfgs_meta.get("dtype", "float32")
    if which_dtype.lower() == "bfloat16":
        dtype = torch.bfloat16
        mixed_precision = True
    elif which_dtype.lower() == "float16":
        dtype = torch.float16
        mixed_precision = True
    else:
        dtype = torch.float32
        mixed_precision = False

    cfgs_mask = args.get("mask")
    cfgs_model = args.get("model")
    model_name = cfgs_model.get("model_name")
    pred_depth = cfgs_model.get("pred_depth")
    pred_num_heads = cfgs_model.get("pred_num_heads", None)
    pred_embed_dim = cfgs_model.get("pred_embed_dim")
    
    if model_name == "vit_pde_small":
        embed_dim_encoder = 384
    elif model_name == "vit_pde_base":
        embed_dim_encoder = 768
    elif model_name == "vit_base":
        embed_dim_encoder = 768
    elif model_name == "unet_small":
        embed_dim_encoder = 384
    else:
        embed_dim_encoder = 384 # Default fallback

    # -- DATA
    cfgs_data = args.get("data")
    dataset_paths = cfgs_data.get("datasets", [])
    dataset_fpcs = cfgs_data.get("dataset_fpcs")
    max_num_frames = max(dataset_fpcs)
    batch_size = cfgs_data.get("batch_size")
    tubelet_size = cfgs_data.get("tubelet_size")
    crop_size = cfgs_data.get("crop_size", 64)
    patch_size = cfgs_data.get("patch_size", 4)
    grid_size = crop_size // patch_size
    num_workers = cfgs_data.get("num_workers", 4)
    pin_mem = cfgs_data.get("pin_mem", True)

    cfgs_loss = args.get("loss")
    loss_exp = cfgs_loss.get("loss_exp", 1.0)
    predict_all = cfgs_loss.get("predict_all", True)
    
    cfgs_opt = args.get("optimization")
    ipe_scale = cfgs_opt.get("ipe_scale", 1.0)
    num_epochs = cfgs_opt.get("epochs")
    ema = cfgs_opt.get("ema")
    lambda_value = cfgs_model.get("lambda_value_vid", 0.5)

    # -- log/checkpointing paths
    log_file = os.path.join(folder, f"log_r{rank}.csv")
    latest_path = os.path.join(folder, f"{model_name}_latest.pth.tar")

    print(f"Latest path: {latest_path}")

    csv_logger = CSVLogger(
        log_file, ("%d", "epoch"), ("%d", "itr"), ("%.5f", "loss")
    )

    # -- init model
    encoder, predictor = init_video_model(
        uniform_power=cfgs_model.get("uniform_power", False),
        use_mask_tokens=cfgs_model.get("use_mask_tokens", True),
        num_mask_tokens=int(len(cfgs_mask) * len(dataset_fpcs)),
        zero_init_mask_tokens=cfgs_model.get("zero_init_mask_tokens", True),
        device=device,
        patch_size=patch_size,
        max_num_frames=max_num_frames,
        tubelet_size=tubelet_size,
        model_name=model_name,
        crop_size=crop_size,
        pred_depth=pred_depth,
        pred_num_heads=pred_num_heads,
        pred_embed_dim=pred_embed_dim,
        use_sdpa=use_sdpa,
        return_all_tokens=predict_all,
        modality_embedding=False,
        use_rope=cfgs_model.get("use_rope", True),
        interpolate_rope=cfgs_model.get("interpolate_rope", False)
    )
    target_encoder = copy.deepcopy(encoder)

    mask_collator = MaskCollator(
        cfgs_mask=cfgs_mask,
        dataset_fpcs=dataset_fpcs,
        crop_size=crop_size,
        patch_size=patch_size,
        tubelet_size=tubelet_size,
    )

    transform = make_transforms(
        random_horizontal_flip=False, # Disable for strict physics
        crop_size=crop_size,
    )

    # -- init custom PDE data-loaders 
    dataset, unsupervised_loader, unsupervised_sampler = make_pdedataset(
        mat_file_path=dataset_paths[0],
        batch_size=batch_size,
        t_in=dataset_fpcs[0],
        num_clips=1,
        transform=transform,
        rank=rank,
        world_size=world_size,
        collator=mask_collator,
        num_workers=num_workers,
        pin_mem=pin_mem,
    )
    
    ipe = len(unsupervised_loader)
    logger.info(f"Using batch size {batch_size}, PDE Timeframes {dataset_fpcs[0]}")

    # -- init optimizer
    optimizer, scaler, scheduler, wd_scheduler = init_opt(
        is_anneal=False,
        encoder=encoder,
        predictor=predictor,
        wd=float(cfgs_opt.get("weight_decay")),
        final_wd=float(cfgs_opt.get("final_weight_decay")),
        start_lr=cfgs_opt.get("start_lr"),
        ref_lr=cfgs_opt.get("lr"),
        final_lr=cfgs_opt.get("final_lr"),
        iterations_per_epoch=ipe,
        warmup=cfgs_opt.get("warmup"),
        num_epochs=num_epochs,
        ipe_scale=ipe_scale,
        mixed_precision=mixed_precision,
    )

    # CRITICAL: Removed DistributedDataParallel Wrappers 
    for p in target_encoder.parameters():
        p.requires_grad = False

    momentum_scheduler = (
        ema[0] + i * (ema[1] - ema[0]) / (ipe * num_epochs * ipe_scale)
        for i in range(int(ipe * num_epochs) + 1)
    )

    start_epoch = 0

    def save_checkpoint(epoch, path):
        save_dict = {
            "encoder": encoder.state_dict(),
            "predictor": predictor.state_dict(),
            "opt": optimizer.state_dict(),
            "scaler": None if scaler is None else scaler.state_dict(),
            "target_encoder": target_encoder.state_dict(),
            "epoch": epoch,
            "loss": loss_meter.avg,
        }
        torch.save(save_dict, path)

    unsupervised_sampler.set_epoch(start_epoch)
    loader = iter(unsupervised_loader)

    # -- TRAINING LOOP
    for epoch in range(start_epoch, num_epochs):
        logger.info(f"Epoch {epoch + 1}")
        loss_meter = AverageMeter()

        for itr in range(ipe):
            try:
                sample = next(loader)
            except StopIteration:
                unsupervised_sampler.set_epoch(epoch)
                loader = iter(unsupervised_loader)
                sample = next(loader)

            # V-JEPA nested list structure extraction
            all_clips, all_masks_enc, all_masks_pred = [], [], []
            for fpc_sample in sample:
                udata, masks_enc, masks_pred = fpc_sample
                all_clips += [udata[0][0].to(device, non_blocking=True)]
                all_masks_enc += [[m.to(device, non_blocking=True) for m in masks_enc]]
                all_masks_pred += [[m.to(device, non_blocking=True) for m in masks_pred]]

            def train_step():
                scheduler.step()
                wd_scheduler.step()

                def forward_target(c):
                    with torch.no_grad():
                        h = target_encoder(c, gram_mode=False, training_mode=True)
                        new_h = [F.layer_norm(hi, (hi.size(-1),)) for hi in h] 
                        return new_h

                def forward_context(clips):
                    z = encoder(clips, all_masks_enc, gram_mode=False, training_mode=True)
                    z_pred, z_context = predictor(z, all_masks_enc, all_masks_pred, mod="video") 
                    return z_pred, z_context

                def loss_fn(z, h, masks_to_apply):
                    h = [apply_masks(hi, mi, concat=False) for hi, mi in zip(h, masks_to_apply)] 
                    loss, n = 0, 0
                    for zi, hi in zip(z, h):
                        for zij, hij in zip(zi, hi):
                            loss += torch.mean(torch.abs(zij - hij) ** loss_exp) / loss_exp 
                            n += 1
                    return loss / n

                # Step 1. Forward 
                with torch.amp.autocast(device_type='cuda', dtype=dtype, enabled=mixed_precision):
                    h = forward_target(all_clips)
                    z_pred, z_context = forward_context(all_clips)
                    
                    loss = loss_fn(z_pred, h, all_masks_pred)
                    if predict_all:
                        loss_context = loss_fn(z_context, h, all_masks_enc)
                        loss += loss_context * lambda_value

                # Step 2. Backward & step 
                if mixed_precision:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
                optimizer.zero_grad()

                # Step 3. momentum update of target encoder 
                m = min(next(momentum_scheduler), ema[1])
                with torch.no_grad():
                    for param_q, param_k in zip(encoder.parameters(), target_encoder.parameters()): 
                        param_k.data.mul_(m).add_((1 - m) * param_q.detach().data)

                return float(loss)

            loss = train_step()
            loss_meter.update(loss)

            if itr % 10 == 0:
                logger.info(f"[{epoch + 1}, {itr}] loss: {loss_meter.avg:.3f}")

        logger.info(f"avg. loss {loss_meter.avg:.3f}")
        save_checkpoint(epoch + 1, latest_path)