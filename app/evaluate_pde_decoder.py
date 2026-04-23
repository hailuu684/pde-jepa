import os
import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from app.vjepa_2_1.utils import init_video_model
from src.datasets.pde_dataset import make_pdedataset

# ==========================================
# 1. DECODER ARCHITECTURES
# ==========================================
class TemporalLatentPredictor(nn.Module):
    def __init__(self, embed_dim=384, num_layers=4, num_heads=6):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dim_feedforward=embed_dim * 4,
            batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
    def forward(self, z_past, num_temporal_tokens):
        B, Total_Tokens, D = z_past.shape
        N_spatial = Total_Tokens // num_temporal_tokens
        z_reshaped = z_past.view(B, num_temporal_tokens, N_spatial, D)
        z_reshaped = z_reshaped.permute(0, 2, 1, 3).reshape(B * N_spatial, num_temporal_tokens, D)
        causal_mask = nn.Transformer.generate_square_subsequent_mask(num_temporal_tokens).to(z_past.device)
        z_future = self.transformer(z_reshaped, mask=causal_mask)
        z_next = z_future[:, -1, :].reshape(B, 1, N_spatial, D)
        return z_next

class PDESpatialDecoder(nn.Module):
    def __init__(self, embed_dim=384, out_channels=1):
        super().__init__()
        # The new Bilinear architecture (No up1 or up2 layers!)
        self.conv1 = nn.Sequential(nn.Conv2d(embed_dim, 128, kernel_size=3, padding=1), nn.GELU(), nn.BatchNorm2d(128))
        self.conv2 = nn.Sequential(nn.Conv2d(128, 64, kernel_size=3, padding=1), nn.GELU(), nn.BatchNorm2d(64))
        self.head = nn.Conv2d(64, out_channels, kernel_size=3, padding=1)

    def forward(self, z):
        B, T, N, D = z.shape
        grid_size = int(N ** 0.5) 
        z = z.view(B * T, grid_size, grid_size, D).permute(0, 3, 1, 2)
        x = F.interpolate(z, scale_factor=2.0, mode='bilinear', align_corners=False)
        x = self.conv1(x) 
        x = F.interpolate(x, scale_factor=2.0, mode='bilinear', align_corners=False)
        x = self.conv2(x) 
        x = self.head(x)            
        x = x.view(B, x.shape[1], T, x.shape[-2], x.shape[-1])
        return x

# ==========================================
# 2. MAIN EVALUATION SCRIPT
# ==========================================
def main():
    config_path = "/home/luutunghai@gmail.com/projects/physics_informed_ML/vjepa2/configs/train_2_1/vitb16/train_pde_64px.yaml"
    with open(config_path, "r") as f:
        cfgs = yaml.load(f, Loader=yaml.FullLoader)
        
    vis_dir = "./visualization"
    Path(vis_dir).mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    encoder_ckpt_path = "./logs/vjepa_pde_run1/latest.pth.tar"
    decoder_ckpt_path = "./logs/decoder_run/decoder_latest.pth.tar"

    original_frames = cfgs.get("data").get("dataset_fpcs")[0]
    tubelet_size = cfgs.get("data").get("tubelet_size", 2)
    
    # We will predict 6 steps into the future
    num_future_steps = 6 
    eval_frames = original_frames + num_future_steps

    # --- 1. Rebuild and Load Frozen Encoder ---
    cfgs_model = cfgs.get("model")
    encoder, _ = init_video_model(
        uniform_power=cfgs_model.get("uniform_power", True),
        use_mask_tokens=False, num_mask_tokens=0, zero_init_mask_tokens=True,
        device=device, patch_size=cfgs.get("data").get("patch_size", 4), 
        max_num_frames=original_frames, tubelet_size=tubelet_size,
        model_name=cfgs_model.get("model_name"), crop_size=cfgs.get("data").get("crop_size", 64), 
        pred_depth=cfgs_model.get("pred_depth"), pred_num_heads=cfgs_model.get("pred_num_heads"), 
        pred_embed_dim=cfgs_model.get("pred_embed_dim"), use_sdpa=cfgs.get("meta").get("use_sdpa", True), 
        return_all_tokens=True, use_rope=cfgs_model.get("use_rope", True)
    )
    encoder.load_state_dict(torch.load(encoder_ckpt_path, map_location=device)['target_encoder']) 
    encoder.eval()

    # --- 2. Rebuild and Load Complete Decoder Pipeline ---
    embed_dim = 384 if cfgs_model.get("model_name") == "vit_pde_small" else 768
    temporal_model = TemporalLatentPredictor(embed_dim=embed_dim).to(device)
    spatial_decoder = PDESpatialDecoder(embed_dim=embed_dim, out_channels=1).to(device)
    
    decoder_ckpt = torch.load(decoder_ckpt_path, map_location=device)
    temporal_model.load_state_dict(decoder_ckpt['temporal_model'])
    spatial_decoder.load_state_dict(decoder_ckpt['spatial_decoder'])
    
    temporal_model.eval()
    spatial_decoder.eval()
    print("Weights loaded successfully!")

    # --- 3. Load Test Dataset ---
    _, test_loader, _ = make_pdedataset(
        mat_file_path=cfgs.get("data").get("datasets")[0],
        batch_size=4, t_in=eval_frames, num_clips=1, 
        transform=None, training=False, rank=0, world_size=1, collator=None
    )

    buffer = next(iter(test_loader))
    x_tensor = buffer[0][0].float().to(device)
    
    # Split into Context and Ground Truth Future
    x_past = x_tensor[:, :, :original_frames, :, :]   
    x_future_gt = x_tensor[:, :, original_frames:, :, :]

    # --- 4. The Full World Model Pipeline ---
    print("Running Autoregressive Inference...")
    with torch.no_grad():
        with torch.amp.autocast(device_type='cuda', dtype=torch.float32):
            
            # Encode Context
            z_outputs = encoder([x_past], gram_mode=False, training_mode=False)[0]
            z_past = z_outputs[-1] if isinstance(z_outputs, list) else z_outputs
            
            B, Total_Tokens, D = z_past.shape
            num_temporal_tokens = original_frames // tubelet_size 
            N_spatial = Total_Tokens // num_temporal_tokens
            
            # Autoregressive Rollout
            current_z = z_past.clone()
            z_preds = []
            
            for step in range(num_future_steps):
                input_z = current_z[:, -(num_temporal_tokens * N_spatial):, :]
                z_next = temporal_model(input_z, num_temporal_tokens=num_temporal_tokens)
                z_preds.append(z_next)
                
                z_next_flat = z_next.view(B, N_spatial, D)
                current_z = torch.cat([current_z, z_next_flat], dim=1)
                
            z_pred_all = torch.cat(z_preds, dim=1) 

            # Decode Future Predictions
            x_pred_all = spatial_decoder(z_pred_all) 

    # --- 5. Format Data for Plotting ---
    # Convert to standard float32 for NumPy. Shapes: [Batch, Time, Height, Width]
    x_future_gt_np = x_future_gt[:, 0, :, :, :].float().cpu().numpy()
    x_pred_all_np = x_pred_all[:, 0, :, :, :].float().cpu().numpy()

    # --- 6. Visualization Plot (GT vs Pred vs Diff) ---
    print("Generating Plot...")
    
    # -------------------------------------------------------------
    # CRITICAL FIX: Choose which of the 6 future steps to visualize
    # 0 = First predicted step, 5 = Last predicted step
    step_to_plot = 0 
    # -------------------------------------------------------------
    
    # Extract just that specific step to map cleanly to the 2D plot
    target_frame = x_future_gt_np[:, step_to_plot, :, :]
    pred_frame = x_pred_all_np[:, step_to_plot, :, :]

    error_np = np.abs(target_frame - pred_frame)
    num_samples = target_frame.shape[0] 
    
    fig, axes = plt.subplots(3, num_samples, figsize=(5 * num_samples, 12))
    fig.suptitle(f"Navier-Stokes: Ground Truth vs. Prediction (Future Step {step_to_plot + 1})", fontsize=20)

    for i in range(num_samples):
        ax_gt = axes[0, i] if num_samples > 1 else axes[0]
        ax_pred = axes[1, i] if num_samples > 1 else axes[1]
        ax_diff = axes[2, i] if num_samples > 1 else axes[2]

        sample_mae = np.mean(error_np[i, :, :])
        sample_max_err = np.max(error_np[i, :, :])

        # Extract the true physical range from the Ground Truth ONLY
        vmin_gt = target_frame[i].min()
        vmax_gt = target_frame[i].max()

        # Row 1: Ground Truth
        im_gt = ax_gt.imshow(target_frame[i, :, :], cmap='viridis', vmin=vmin_gt, vmax=vmax_gt)
        ax_gt.set_title(f"Sample {i}: Ground Truth\n(Range: {vmin_gt:.2f} to {vmax_gt:.2f})")
        ax_gt.axis('off')

        # Row 2: Prediction (Forced to use Ground Truth's color scale)
        im_pred = ax_pred.imshow(pred_frame[i, :, :], cmap='viridis', vmin=vmin_gt, vmax=vmax_gt)
        ax_pred.set_title(f"Sample {i}: Prediction\n(True Range: {pred_frame[i].min():.2f} to {pred_frame[i].max():.2f})")
        ax_pred.axis('off')

        # Row 3: Absolute Error
        im_diff = ax_diff.imshow(error_np[i, :, :], cmap='magma')
        ax_diff.set_title(f"Sample {i}: Absolute Error\nMAE: {sample_mae:.4f} | Max Err: {sample_max_err:.2f}")
        ax_diff.axis('off')
        
        # Add colorbars for the last column to act as a legend
        if i == num_samples - 1:
            fig.colorbar(im_gt, ax=ax_gt, fraction=0.046, pad=0.04)
            fig.colorbar(im_pred, ax=ax_pred, fraction=0.046, pad=0.04)
            fig.colorbar(im_diff, ax=ax_diff, fraction=0.046, pad=0.04)

    plt.tight_layout()
    save_path = os.path.join(vis_dir, "decoder_evaluation_scaled.png")
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    
    print(f"Success! Visualization saved to {save_path}")

if __name__ == "__main__":
    main()

    # python -m app.evaluate_pde_decoder