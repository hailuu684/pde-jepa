import os
import copy
import gc
import random
import time

import numpy as np
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F
from app.vjepa_2_1.models.utils.masks_dist import compute_mask_distance
from app.vjepa_2_1.models.utils.modules import Lambda_LinearWarmupHold
from app.vjepa_2_1.transforms import make_transforms
from app.vjepa_2_1.utils import (
    init_opt,
    init_video_model,
    load_checkpoint,
    normalize_nested,
    visualize_latents_pca
)
from src.datasets.data_manager import init_data
from src.masks.multiseq_multiblock3d import MaskCollator
from src.masks.utils import apply_masks
from src.utils.distributed import init_distributed
from src.utils.logging import AverageMeter, CSVLogger, get_logger, gpu_timer
from src.datasets.pde_dataset import make_pdedataset

log_timings = True
log_freq = 10
CHECKPOINT_FREQ = 1
GARBAGE_COLLECT_ITR_FREQ = 50
MAX_REPEAT_COUNTS = 10

_GLOBAL_SEED = 0
random.seed(_GLOBAL_SEED)
np.random.seed(_GLOBAL_SEED)
torch.manual_seed(_GLOBAL_SEED)
torch.backends.cudnn.benchmark = True


logger = get_logger(__name__, force=True)


def main(args, resume_preempt=False):
    # ----------------------------------------------------------------------- #
    #  PASSED IN PARAMS FROM CONFIG FILE
    # ----------------------------------------------------------------------- #

    if not torch.cuda.is_available():
        device = torch.device("cpu")
    else:
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)

    # -- META
    folder = args.get("folder")
    cfgs_meta = args.get("meta")
    load_model = cfgs_meta.get("load_checkpoint") or resume_preempt
    r_file = cfgs_meta.get("read_checkpoint", None)
    seed = cfgs_meta.get("seed", _GLOBAL_SEED)
    save_every_freq = cfgs_meta.get("save_every_freq", -1)
    skip_batches = cfgs_meta.get("skip_batches", -1)
    use_sdpa = cfgs_meta.get("use_sdpa", False)
    sync_gc = cfgs_meta.get("sync_gc", False)
    logger.info(f"LD_PRELOAD: {os.environ.get('LD_PRELOAD')}")
    which_dtype = cfgs_meta.get("dtype")
    world_size = 1
    rank = 0

    logger.info(f"{which_dtype}")
    if which_dtype.lower() == "bfloat16":
        dtype = torch.bfloat16
        mixed_precision = True
    elif which_dtype.lower() == "float16":
        dtype = torch.float16
        mixed_precision = True
    else:
        dtype = torch.float32
        mixed_precision = False

    # -- MASK
    cfgs_mask = args.get("mask")

    # -- MODEL
    cfgs_model = args.get("model")
    compile_model = cfgs_model.get("compile_model", False)
    use_activation_checkpointing = cfgs_model.get("use_activation_checkpointing", False)
    model_name = cfgs_model.get("model_name")
    pred_depth = cfgs_model.get("pred_depth")
    pred_num_heads = cfgs_model.get("pred_num_heads", None)
    pred_embed_dim = cfgs_model.get("pred_embed_dim")
    uniform_power = cfgs_model.get("uniform_power", False)
    use_mask_tokens = cfgs_model.get("use_mask_tokens", False)
    zero_init_mask_tokens = cfgs_model.get("zero_init_mask_tokens", True)
    use_rope = cfgs_model.get("use_rope", False)
    use_silu = cfgs_model.get("use_silu", False)
    use_pred_silu = cfgs_model.get("use_pred_silu", False)
    wide_silu = cfgs_model.get("wide_silu", True)
    is_causal = cfgs_model.get("is_causal", False)
    pred_is_causal = cfgs_model.get("pred_is_causal", False)
    init_type = cfgs_model.get("init_type", "default")
    img_temporal_dim_size = cfgs_model.get("img_temporal_dim_size", None)
    n_registers = cfgs_model.get("n_registers", 0)
    has_cls_first = cfgs_model.get("has_cls_first", False)
    interpolate_rope = cfgs_model.get("interpolate_rope", False)
    lambda_value_img = cfgs_model.get("lambda_value_img", 0.0)
    lambda_value_vid = cfgs_model.get("lambda_value_vid", 0.0)
    n_registers_predictor = cfgs_model.get("n_registers_predictor", 0)
    lambda_progressive = cfgs_model.get("lambda_progressive", True)
    normalize_predictor = cfgs_model.get("normalize_predictor", False)
    modality_embedding = cfgs_model.get("modality_embedding", False)
    levels_predictor = cfgs_model.get("levels_predictor", 4)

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
    dataset_type = cfgs_data.get("dataset_type", "PDEdataset")
    dataset_paths = cfgs_data.get("datasets", [])
    datasets_weights = cfgs_data.get("datasets_weights")
    dataset_fpcs = cfgs_data.get("dataset_fpcs")
    max_num_frames = max(dataset_fpcs)
    batch_size = cfgs_data.get("batch_size")
    tubelet_size = cfgs_data.get("tubelet_size")
    fps = cfgs_data.get("fps")
    crop_size = cfgs_data.get("crop_size", 64)
    patch_size = cfgs_data.get("patch_size")
    grid_size = crop_size // patch_size
    pin_mem = cfgs_data.get("pin_mem", False)
    num_workers = cfgs_data.get("num_workers", 1)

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
    transform = make_transforms(random_horizontal_flip=False, crop_size=cfgs_data.get("crop_size", 64))

    _, train_loader, _ = make_pdedataset(
        mat_file_path=cfgs_data.get("datasets")[0], batch_size=cfgs_data.get("batch_size"),
        t_in=args["data"]["dataset_fpcs"][0], num_clips=1, transform=transform, training=True, 
        rank=0, world_size=1, num_workers=num_workers, pin_mem=pin_mem, collator=mask_collator
    )
    
    _, val_loader, _ = make_pdedataset(
        mat_file_path=cfgs_data.get("datasets")[0], batch_size=cfgs_data.get("batch_size"),
        t_in=args["data"]["dataset_fpcs"][0], num_clips=1, transform=transform, training=False, rank=0, world_size=1, 
        num_workers=num_workers, pin_mem=pin_mem, collator=mask_collator
    )

    logger.info(f"Using batch size {batch_size}, PDE Timeframes {dataset_fpcs[0]}")

    # -- LOSS
    cfgs_loss = args.get("loss")
    loss_exp = cfgs_loss.get("loss_exp")
    shift_by_n = cfgs_loss.get("shift_by_n")
    predict_all = cfgs_loss.get("predict_all", True)
    weight_distance_loss = cfgs_loss.get("weight_distance_loss", False)
    offset_context_loss = cfgs_loss.get("offset_context_loss", False)

    # -- OPTIMIZATION
    cfgs_opt = args.get("optimization")
    is_anneal = cfgs_opt.get("is_anneal", False)
    anneal_ckpt = cfgs_opt.get("anneal_ckpt", None)
    if is_anneal and anneal_ckpt is None:
        raise ValueError("Must specify anneal_ckpt if is_anneal is True")
    resume_anneal = cfgs_opt.get("resume_anneal", False) or (
        is_anneal and resume_preempt
    )
    ipe = len(train_loader)
    ipe_scale = cfgs_opt.get("ipe_scale", 1.0)
    wd = float(cfgs_opt.get("weight_decay"))
    final_wd = float(cfgs_opt.get("final_weight_decay"))
    num_epochs = cfgs_opt.get("epochs")
    warmup = cfgs_opt.get("warmup")
    start_lr = cfgs_opt.get("start_lr")
    lr = cfgs_opt.get("lr")
    final_lr = cfgs_opt.get("final_lr")
    ema = cfgs_opt.get("ema")
    use_radamw = cfgs_opt.get("use_radamw", False)
    betas = cfgs_opt.get("betas", (0.9, 0.999))
    eps = cfgs_opt.get("eps", 1.0e-8)
    loss_reg_std_mult = cfgs_opt.get("loss_reg_std_mult", None)
    loss_reg_num_tracking_steps = cfgs_opt.get("loss_reg_num_tracking_steps", 300)
    loss_reg_min_epoch = cfgs_opt.get("loss_reg_min_epoch", 50)
    if loss_reg_std_mult is not None:
        logger.info("Loss regulation activated")
    # ----------------------------------------------------------------------- #

    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = True

    # -- log/checkpointing paths
    log_file = os.path.join(folder, f"log_r{rank}.csv")
    latest_file = "latest.pth.tar"
    latest_path = os.path.join(folder, latest_file)

    load_path = None
    if load_model:
        if is_anneal:
            if os.path.exists(latest_path) and resume_anneal:
                load_path = latest_path
            else:
                load_path = anneal_ckpt
                resume_anneal = False
        else:
            load_path = r_file if r_file is not None else latest_path
        if not os.path.exists(load_path):
            load_path = None
            load_model = False

    # -- make csv_logger
    csv_logger = CSVLogger(
        log_file,
        ("%d", "epoch"),
        ("%d", "itr"),
        ("%.5f", "loss"),
        ("%d", "iter-time(ms)"),
        ("%d", "gpu-time(ms)"),
        ("%d", "dataload-time(ms)"),
    )


    # -- init model
    model_fpcs = dataset_fpcs
    model_cfgs_mask = cfgs_mask
    model_tubelet_size = tubelet_size

    encoder, predictor = init_video_model(
        uniform_power=uniform_power,
        use_mask_tokens=use_mask_tokens,
        num_mask_tokens=int(len(model_cfgs_mask) * len(model_fpcs)),
        zero_init_mask_tokens=zero_init_mask_tokens,
        device=device,
        patch_size=patch_size,
        max_num_frames=max_num_frames,
        tubelet_size=model_tubelet_size,
        model_name=model_name,
        crop_size=crop_size,
        pred_depth=pred_depth,
        pred_num_heads=pred_num_heads,
        pred_embed_dim=pred_embed_dim,
        is_causal=is_causal,
        pred_is_causal=pred_is_causal,
        use_sdpa=use_sdpa,
        use_silu=use_silu,
        use_pred_silu=use_pred_silu,
        wide_silu=wide_silu,
        use_rope=use_rope,
        use_activation_checkpointing=use_activation_checkpointing,
        return_all_tokens=predict_all,
        chop_last_n_tokens=shift_by_n,
        init_type=init_type,
        img_temporal_dim_size=img_temporal_dim_size,
        n_registers=n_registers,
        n_registers_predictor=n_registers_predictor,
        has_cls_first=has_cls_first,
        interpolate_rope=interpolate_rope,
        modality_embedding=modality_embedding,
    )

    target_encoder = copy.deepcopy(encoder)

    
    # -- init optimizer and scheduler
    optimizer, scaler, scheduler, wd_scheduler = init_opt(
        is_anneal=is_anneal,
        encoder=encoder,
        predictor=predictor,
        use_radamw=use_radamw,
        wd=wd,
        final_wd=final_wd,
        start_lr=start_lr,
        ref_lr=lr,
        final_lr=final_lr,
        iterations_per_epoch=ipe,
        warmup=warmup,
        num_epochs=num_epochs,
        ipe_scale=ipe_scale,
        mixed_precision=mixed_precision,
        betas=betas,
        eps=eps,
    )

    for p in target_encoder.parameters():
        p.requires_grad = False

    # -- momentum schedule
    momentum_scheduler = (
        ema[0] + i * (ema[1] - ema[0]) / (ipe * num_epochs * ipe_scale)
        for i in range(int(ipe * num_epochs) + 1)
    )

    lambda_sched = Lambda_LinearWarmupHold(lambda_value=lambda_value_vid)


    def save_checkpoint(epoch, path):
        if rank != 0:
            return
        save_dict = {
            "encoder": encoder.state_dict(),
            "predictor": predictor.state_dict(),
            "opt": optimizer.state_dict(),
            "scaler": None if scaler is None else scaler.state_dict(),
            "target_encoder": target_encoder.state_dict(),
            "epoch": epoch,
            "loss": train_loss_meter.avg,
            "batch_size": batch_size,
            "world_size": world_size,
            "lr": lr,
        }
        try:
            torch.save(save_dict, path)
        except Exception as e:
            logger.info(f"Encountered exception when saving checkpoint: {e}")
    


    # ==========================================
    # CORE V-JEPA 2.1 FORWARD & LOSS FUNCTIONS
    # ==========================================
    def forward_target(c):
        with torch.no_grad():
            h = target_encoder(c, gram_mode=False, training_mode=True)
            new_h = []
            for hi in h:
                if levels_predictor > 1:
                    # LayerNorm across the concatenated dimensions for Deep Supervision
                    chunks = [F.layer_norm(hi[:, :, i*embed_dim_encoder : (i+1)*embed_dim_encoder], (embed_dim_encoder,)) for i in range(levels_predictor)]
                    new_h.append(torch.cat(chunks, dim=2))
                else:
                    new_h.append(F.layer_norm(hi, (hi.size(-1),)))
            return new_h

    def forward_context(clips, masks_enc, masks_pred):
        z = encoder(clips, masks_enc, gram_mode=False, training_mode=True)
        z_pred, z_context = predictor(z, masks_enc, masks_pred, mod="video")
        
        if normalize_predictor:
            z_pred = normalize_nested(z_pred, embed_dim_encoder)
            if predict_all:
                z_context = normalize_nested(z_context, embed_dim_encoder)
        return z_pred, z_context

    def loss_fn(z, h, masks_to_apply, d_weights=None):
        h_masked = [apply_masks(hi, mi, concat=False) for hi, mi in zip(h, masks_to_apply)]
        loss, n = 0, 0
        
        if d_weights is not None:
            for zi, hi, d_i in zip(z, h_masked, d_weights):
                for zij, hij, d_ij in zip(zi, hi, d_i):
                    loss_n = torch.abs(zij - hij) ** loss_exp * (1 / d_ij.unsqueeze(2))
                    loss += torch.mean(loss_n) / loss_exp
                    n += 1
        else:
            for zi, hi in zip(z, h_masked):
                for zij, hij in zip(zi, hi):
                    loss += torch.mean(torch.abs(zij - hij) ** loss_exp) / loss_exp
                    n += 1
                    
        return loss / max(n, 1)
    
    # ==========================================
    # TRAINING & VALIDATION LOOP
    # ==========================================
    logger.info("Starting V-JEPA 2.1 Training Loop...")
    for epoch in range(num_epochs):
        encoder.train()
        predictor.train()
        
        train_loss_meter = AverageMeter()
        val_loss_meter = AverageMeter()
        
        # -- TRAIN PHASE
        for itr, batch in enumerate(train_loader):
            _new_lr = scheduler.step()
            _new_wd = wd_scheduler.step()

            # Unpack MaskCollator output
            udata, masks_enc_raw, masks_pred_raw = batch[0]
            clips = [udata[0][0].to(device, non_blocking=True)]
            
            B = clips[0].shape[0] # Get current batch size
            
            # ---------------------------------------------------------
            # FIX: Restore the V-JEPA nested structure (Crops -> Blocks -> Tensors)
            # by wrapping the expanded tensors in an inner list.
            # ---------------------------------------------------------
            masks_enc = [
                [m.unsqueeze(0).expand(B, -1).to(device, non_blocking=True) if m.dim() == 1 
                 else m.to(device, non_blocking=True)]
                for m in masks_enc_raw
            ]
            
            masks_pred = [
                [m.unsqueeze(0).expand(B, -1).to(device, non_blocking=True) if m.dim() == 1 
                 else m.to(device, non_blocking=True)]
                for m in masks_pred_raw
            ]

            optimizer.zero_grad()

            with torch.amp.autocast('cuda', dtype=dtype, enabled=mixed_precision):
                h = forward_target(clips)
                z_pred, z_context = forward_context(clips, masks_enc, masks_pred)
                
                # ---------------------------------------------------------
                # DEBUG: PRINT TENSOR DIMENSIONS ON VERY FIRST BATCH
                # ---------------------------------------------------------
                if epoch == 0 and itr == 0:
                    logger.info("==========================================")
                    logger.info("     PIPELINE TENSOR DIMENSION CHECK      ")
                    logger.info("==========================================")
                    # 1. Input Fluid Tensor
                    logger.info(f"1. Input Data (clips)       : {clips[0].shape}")
                    
                    # 2. Masks (Crops -> Blocks -> Tensor)
                    logger.info(f"2. Visible Mask (masks_enc) : {masks_enc[0][0].shape}")
                    logger.info(f"3. Target Mask (masks_pred) : {masks_pred[0][0].shape}")
                    
                    # 3. Ground Truth Target Manifold
                    # 'h' is a List[Tensor] (one per target level)
                    logger.info(f"4. Ground Truth 'h' (L=12)  : {h[-1].shape}")
                    
                    # 4. Predictor Outputs
                    # Wrappers return List[List[Tensor]] (Crops -> Blocks -> Tensor)
                    logger.info(f"5. z_context (Visible)      : {z_context[0][0].shape}")
                    logger.info(f"6. z_pred (Hidden Future)   : {z_pred[0][0].shape}")
                    logger.info("==========================================")
                # ---------------------------------------------------------
                    
                # 1. Prediction Loss (on masked tokens)
                loss = loss_fn(z_pred, h, masks_pred)
                
                # 2. Context Loss (on visible tokens - Dense Feature Unlocking)
                if predict_all:
                    distance_weights = compute_mask_distance(masks_pred, masks_enc, grid_size, offset_context_loss)
                    d_weights = distance_weights if weight_distance_loss else None
                    
                    loss_context = loss_fn(z_context, h, masks_enc, d_weights=d_weights)
                    lambda_val = lambda_sched.value(epoch * ipe + itr) if lambda_progressive else lambda_value_vid
                    
                    loss += (loss_context * lambda_val)

            
            if mixed_precision:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            
            # EMA Update Target Encoder (Optimized Foreach version)
            m = min(next(momentum_scheduler), ema[1])
            with torch.no_grad():
                params_k = []
                params_q = []
                for param_q, param_k in zip(encoder.parameters(), target_encoder.parameters()):
                    params_k.append(param_k)
                    params_q.append(param_q)
                torch._foreach_mul_(params_k, m)
                torch._foreach_add_(params_k, params_q, alpha=1 - m)
                    
            train_loss_meter.update(loss.item())

        # -- VALIDATION PHASE
        encoder.eval()
        predictor.eval()
        with torch.no_grad():
            for itr, batch in enumerate(val_loader):
                # Unpack MaskCollator output for validation
                udata, masks_enc_raw, masks_pred_raw = batch[0]
                clips = [udata[0][0].to(device, non_blocking=True)]
                
                B = clips[0].shape[0] # Get current batch size
                
                # ---------------------------------------------------------
                # FIX 1: Restore the V-JEPA nested structure for Validation
                # ---------------------------------------------------------
                masks_enc = [
                    [m.unsqueeze(0).expand(B, -1).to(device, non_blocking=True) if m.dim() == 1 
                     else m.to(device, non_blocking=True)]
                    for m in masks_enc_raw
                ]
                
                masks_pred = [
                    [m.unsqueeze(0).expand(B, -1).to(device, non_blocking=True) if m.dim() == 1 
                     else m.to(device, non_blocking=True)]
                    for m in masks_pred_raw
                ]

                # ---------------------------------------------------------
                # FIX 2: Updated PyTorch 2.x autocast syntax
                # ---------------------------------------------------------
                with torch.amp.autocast('cuda', dtype=dtype, enabled=mixed_precision):
                    h = forward_target(clips)
                    z_pred, z_context = forward_context(clips, masks_enc, masks_pred)
                    
                    val_loss = loss_fn(z_pred, h, masks_pred)
                    
                    if predict_all:
                        distance_weights = compute_mask_distance(masks_pred, masks_enc, grid_size, offset_context_loss)
                        d_weights = distance_weights if weight_distance_loss else None
                        val_loss_ctx = loss_fn(z_context, h, masks_enc, d_weights=d_weights)
                        val_loss += (val_loss_ctx * lambda_value_vid)
                        
                val_loss_meter.update(val_loss.item())
        
        # -- LOGGING & VISUALIZATION
        logger.info(f"Epoch [{epoch+1}/{num_epochs}] | Train Loss: {train_loss_meter.avg:.4f} | Val Loss: {val_loss_meter.avg:.4f} | LR: {_new_lr:.2e}")
        
        if (epoch + 1) % 2 == 0:
            logger.info("Generating PCA Latent Visualizations...")
            # Visualize using the last batch from the validation loop
            visualize_latents_pca(z_pred, h, epoch + 1, folder)

        if (epoch + 1) % CHECKPOINT_FREQ == 0 or epoch == (num_epochs - 1):
            save_checkpoint(epoch + 1, latest_path)