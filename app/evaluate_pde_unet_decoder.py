import yaml
import torch
from app.vjepa_2_1.utils import init_video_model
from src.datasets.pde_dataset import make_pdedataset
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import os

class TemporalLatentPredictor(nn.Module):
    def __init__(self, embed_dim=384, num_layers=6, num_heads=6): # Bumped default layers to 6
        super().__init__()
        # Standard Transformer, but we will pass it the FULL Spatio-Temporal sequence
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dim_feedforward=embed_dim * 4,
            batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
    def forward(self, z_past, num_temporal_tokens):
        # z_past shape: [Batch, Time * Space, Embed_Dim]
        B, Total_Tokens, D = z_past.shape
        N_spatial = Total_Tokens // num_temporal_tokens
        
        # Create a "Block Causal Mask"
        # This ensures that Time Step 2 can look at all spatial patches from Time Step 1,
        # but CANNOT look at anything from Time Step 3.
        mask = torch.zeros(Total_Tokens, Total_Tokens, device=z_past.device)
        for t_target in range(num_temporal_tokens):
            for t_source in range(num_temporal_tokens):
                if t_source > t_target:
                    # Block out future timesteps
                    target_start = t_target * N_spatial
                    target_end = (t_target + 1) * N_spatial
                    source_start = t_source * N_spatial
                    source_end = (t_source + 1) * N_spatial
                    
                    mask[target_start:target_end, source_start:source_end] = float('-inf')
        
        # Process the entire spatio-temporal grid at once
        z_future = self.transformer(z_past, mask=mask)
        
        # Extract only the representations from the LAST time step to use as our prediction
        z_next = z_future[:, -N_spatial:, :].reshape(B, 1, N_spatial, D)
        return z_next


class PDESpatialDecoder(nn.Module):
    def __init__(self, embed_dim=384, out_channels=1):
        super().__init__()
        self.embed_dim = embed_dim
        
        # Block 1: 16x16 -> 32x32
        self.block1 = nn.Sequential(
            nn.Conv2d(embed_dim + embed_dim, 256, kernel_size=3, padding=1, padding_mode='circular'),
            nn.GroupNorm(8, 256), 
            nn.GELU(),
            nn.Conv2d(256, 128, kernel_size=3, padding=1, padding_mode='circular'),
            nn.GroupNorm(8, 128),
            nn.GELU()
        )
        
        # Block 2: 32x32 -> 64x64
        self.block2 = nn.Sequential(
            nn.Conv2d(128 + 64, 64, kernel_size=3, padding=1, padding_mode='circular'),
            nn.GroupNorm(4, 64),
            nn.GELU(),
            nn.Conv2d(64, 32, kernel_size=3, padding=1, padding_mode='circular'),
            nn.GroupNorm(4, 32),
            nn.GELU()
        )
        
        self.head = nn.Conv2d(32, out_channels, kernel_size=3, padding=1, padding_mode='circular')

    def forward(self, z_pred, skip_16, skip_32):
        B, T, N, D = z_pred.shape
        grid_size = int(N ** 0.5) 
        
        # 1. Format the Latent Prediction (Starts at 16x16)
        x = z_pred.view(B * T, grid_size, grid_size, D).permute(0, 3, 1, 2)
        
        # 2. CONCATENATE skip_16 FIRST (Both are currently 16x16)
        skip_16_expanded = skip_16.unsqueeze(1).expand(-1, T, -1, -1, -1).reshape(B * T, self.embed_dim, 16, 16)
        x = torch.cat([x, skip_16_expanded], dim=1)
        
        # 3. THEN scale both up to 32x32 and process
        x = F.interpolate(x, scale_factor=2.0, mode='bilinear', align_corners=False)
        x = self.block1(x) 
        
        # 4. CONCATENATE skip_32 FIRST (Both are currently 32x32)
        skip_32_expanded = skip_32.unsqueeze(1).expand(-1, T, -1, -1, -1).reshape(B * T, 64, 32, 32)
        x = torch.cat([x, skip_32_expanded], dim=1)
        
        # 5. THEN scale both up to 64x64 and process
        x = F.interpolate(x, scale_factor=2.0, mode='bilinear', align_corners=False)
        x = self.block2(x) 
        
        # 6. Final output projection
        x = self.head(x)            
        x = x.view(B, x.shape[1], T, x.shape[-2], x.shape[-1])
        return x


def main():
    config_path = "/home/luutunghai@gmail.com/projects/physics_informed_ML/vjepa2/configs/train_2_1/vitb16/train_pde_64px.yaml"
    with open(config_path, "r") as f:
        cfgs = yaml.load(f, Loader=yaml.FullLoader)
        
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    encoder_ckpt_path = "./logs/vjepa_pde_run1/unet_small_latest.pth.tar" # Updated to match your train script
    decoder_ckpt_path = "./logs/decoder_run/unet_small_decoder_latest.pth.tar"

    original_frames = 10 # Hardcoded to match train script
    tubelet_size = cfgs.get("data").get("tubelet_size", 2)
    
    # We need exactly 2 future frames to create 1 future V-JEPA tubelet token
    eval_frames = original_frames + 2 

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

    # --- 2. Rebuild and Load U-NET Decoder Pipeline ---
    embed_dim = 384 if cfgs_model.get("model_name") in ["vit_pde_small", "unet_small"] else 768
    temporal_model = TemporalLatentPredictor(embed_dim=embed_dim).to(device)
    
    # NOTE: Ensure you copied the U-Net version of PDESpatialDecoder 
    # from your train script into this evaluate script!
    spatial_decoder = PDESpatialDecoder(embed_dim=embed_dim, out_channels=1, padding_mode=cfgs_model.get('padding')).to(device) 
    
    decoder_ckpt = torch.load(decoder_ckpt_path, map_location=device)
    temporal_model.load_state_dict(decoder_ckpt['temporal_model'])
    spatial_decoder.load_state_dict(decoder_ckpt['spatial_decoder'])
    
    temporal_model.eval()
    spatial_decoder.eval()

    # --- 3. Load Test Dataset ---
    _, test_loader, _ = make_pdedataset(
        mat_file_path=cfgs.get("data").get("datasets")[0],
        batch_size=4, t_in=eval_frames, num_clips=1, 
        transform=None, training=False, rank=0, world_size=1, collator=None
    )

    buffer = next(iter(test_loader))
    x_tensor = buffer[0][0].float().to(device)
    
    # Split into Past (10 frames) and exactly 1 Future Tubelet (2 frames)
    x_past = x_tensor[:, :, :original_frames, :, :]   
    x_future_2frames = x_tensor[:, :, original_frames:original_frames+2, :, :]

    # --- 4. THE LATENT VERIFICATION PIPELINE ---
    print("\n=== LATENT SPACE VERIFICATION ===")
    with torch.no_grad():
        with torch.amp.autocast(device_type='cuda', dtype=torch.float32):
            
            # A. Get Past Latents & U-Net Skips
            z_outputs = encoder([x_past], gram_mode=False, training_mode=False)[0]
            z_past = z_outputs[-1] if isinstance(z_outputs, list) else z_outputs
            
            h = x_past
            for i in range(3): h = encoder.backbone.compressor[i](h)
            skip_32 = h[:, :, -1, :, :] 
            for i in range(3, 6): h = encoder.backbone.compressor[i](h)
            skip_16 = h[:, :, -1, :, :] 
            
            # B. Get GROUND TRUTH Future Latent
            # We pass the actual future 2 frames through the frozen encoder
            x_shifted = x_tensor[:, :, 2:original_frames+2, :, :]

            z_shifted_outputs = encoder([x_shifted], gram_mode=False, training_mode=False)[0]
            z_shifted = z_shifted_outputs[-1] if isinstance(z_shifted_outputs, list) else z_shifted_outputs
            
            # C. PREDICT Future Latent
            num_temporal_tokens = original_frames // tubelet_size 
            N_spatial = z_shifted.shape[1] // num_temporal_tokens
            z_future_gt = z_shifted[:, -N_spatial:, :]
            
            z_pred = temporal_model(z_past, num_temporal_tokens=num_temporal_tokens)
            
            # D. Shape Alignment
            B, N_spatial, D = z_pred.shape[0], z_pred.shape[2], z_pred.shape[3]
            z_pred_flat = z_pred.reshape(B, -1, D)
            z_gt_flat = z_future_gt.reshape(B, -1, D)

            # E. Calculate Latent Metrics
            latent_mse = F.mse_loss(z_pred_flat, z_gt_flat).item()
            latent_cosine = F.cosine_similarity(z_pred_flat.reshape(B, -1), z_gt_flat.reshape(B, -1), dim=1).mean().item()
            
            print(f"Latent MSE (Z-Space): {latent_mse:.6f}")
            print(f"Latent Cosine Sim : {latent_cosine:.4f} (1.0 is perfect alignment)")
            
            if latent_cosine < 0.5:
                print("WARNING: Temporal predictor is poorly aligned. U-Net is likely cheating via skip connections.")
            else:
                print("SUCCESS: Temporal predictor has learned physical dynamics in the latent space!")

            # F. Decode for final pixel verification
            x_pred = spatial_decoder(z_pred, skip_16, skip_32)
            
            # Verify Pixel Space (Comparing only the first frame of the predicted tubelet)
            x_target_pixel = x_future_2frames[:, 0:1, 0:1, :, :]
            pixel_mse = F.mse_loss(x_pred, x_target_pixel).item()
            print(f"Pixel MSE (X-Space):  {pixel_mse:.6f}")

            # --- 5. Format LATENT Data for Spatial Plotting ---
            # Reshape from [Batch, 256, Embed_Dim] -> [Batch, 16, 16, Embed_Dim]
            grid_size = int(N_spatial ** 0.5)
            z_gt_spatial = z_gt_flat.reshape(B, grid_size, grid_size, D)
            z_pred_spatial = z_pred_flat.reshape(B, grid_size, grid_size, D)

            # A. Calculate the Magnitude (L2 Norm) of the latent vectors for each patch
            z_gt_mag = torch.norm(z_gt_spatial, p=2, dim=-1).float().cpu().numpy()
            z_pred_mag = torch.norm(z_pred_spatial, p=2, dim=-1).float().cpu().numpy()

            # B. Calculate Cosine Similarity for each specific patch [Batch, 16, 16]
            # This tells us exactly WHERE in the fluid the predictor succeeded or failed
            patch_cos_sim = F.cosine_similarity(z_gt_spatial, z_pred_spatial, dim=-1).float().cpu().numpy()

    # --- 6. Generate PURE LATENT Space Plot ---
    print("\nGenerating Direct Latent Space Visualization...")
    vis_dir = "./visualization"
    os.makedirs(vis_dir, exist_ok=True)
    
    num_samples = min(4, z_gt_mag.shape[0]) 
    fig, axes = plt.subplots(3, num_samples, figsize=(5 * num_samples, 12))
    model_name = cfgs_model.get("model_name", "unet")
    fig.suptitle(f"Direct Latent Space Comparison: {model_name.upper()} (Frame 11)", fontsize=20, y=0.98)

    for i in range(num_samples):
        # Handle 1D array of axes if batch size is 1
        ax_gt = axes[0, i] if num_samples > 1 else axes[0]
        ax_pred = axes[1, i] if num_samples > 1 else axes[1]
        ax_sim = axes[2, i] if num_samples > 1 else axes[2]

        # Lock the magnitude scale to the Ground Truth
        vmin_mag, vmax_mag = z_gt_mag[i].min(), z_gt_mag[i].max()

        # Row 1: Ground Truth Latent Magnitude (Using 'plasma' to differentiate from pixels)
        im_gt = ax_gt.imshow(z_gt_mag[i], cmap='plasma', vmin=vmin_mag, vmax=vmax_mag)
        ax_gt.set_title(f"Sample {i}: GT Latent Magnitude\n(16x16 Grid)")
        ax_gt.axis('off')
        
        # Row 2: Predicted Latent Magnitude
        im_pred = ax_pred.imshow(z_pred_mag[i], cmap='plasma', vmin=vmin_mag, vmax=vmax_mag)
        ax_pred.set_title(f"Sample {i}: Predicted Magnitude\n(16x16 Grid)")
        ax_pred.axis('off')

        # Row 3: Patch-by-Patch Cosine Similarity
        # Scale is strictly locked from -1 to 1 
        im_sim = ax_sim.imshow(patch_cos_sim[i], cmap='RdYlGn', vmin=-1.0, vmax=1.0)
        ax_sim.set_title(f"Sample {i}: Spatial Cosine Sim\n(Dark Green = Perfect Match)")
        ax_sim.axis('off')
        
        # Add colorbars to the final column
        if i == num_samples - 1:
            fig.colorbar(im_gt, ax=ax_gt, fraction=0.046, pad=0.04, label='Vector Magnitude')
            fig.colorbar(im_pred, ax=ax_pred, fraction=0.046, pad=0.04, label='Vector Magnitude')
            fig.colorbar(im_sim, ax=ax_sim, fraction=0.046, pad=0.04, label='Cosine Similarity')

    plt.tight_layout()
    save_path = os.path.join(vis_dir, f"{model_name}_pure_latent_comparison.png")
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    
    print(f"Success! Pure Latent Space plot saved securely to: {save_path}")


def evaluate_future_frames():
    config_path = "/home/luutunghai@gmail.com/projects/physics_informed_ML/vjepa2/configs/train_2_1/vitb16/train_pde_64px.yaml"
    with open(config_path, "r") as f:
        cfgs = yaml.load(f, Loader=yaml.FullLoader)
        
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    encoder_ckpt_path = "./logs/vjepa_pde_run1/unet_small_latest.pth.tar" 
    decoder_ckpt_path = "./logs/decoder_run/unet_small_decoder_latest.pth.tar"

    original_frames = 10 
    tubelet_size = cfgs.get("data").get("tubelet_size", 2)
    eval_frames = original_frames + 2 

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

    # --- 2. Rebuild and Load U-NET Decoder ---
    embed_dim = 384 if cfgs_model.get("model_name") in ["vit_pde_small", "unet_small"] else 768
    temporal_model = TemporalLatentPredictor(embed_dim=embed_dim).to(device)
    spatial_decoder = PDESpatialDecoder(embed_dim=embed_dim, out_channels=1).to(device) 
    
    decoder_ckpt = torch.load(decoder_ckpt_path, map_location=device)
    temporal_model.load_state_dict(decoder_ckpt['temporal_model'])
    spatial_decoder.load_state_dict(decoder_ckpt['spatial_decoder'])
    
    temporal_model.eval()
    spatial_decoder.eval()

    # --- 3. Load Test Dataset ---
    _, test_loader, _ = make_pdedataset(
        mat_file_path=cfgs.get("data").get("datasets")[0],
        batch_size=4, t_in=eval_frames, num_clips=1, 
        transform=None, training=False, rank=0, world_size=1, collator=None
    )

    buffer = next(iter(test_loader))
    x_tensor = buffer[0][0].float().to(device)
    
    x_past = x_tensor[:, :, :original_frames, :, :]   
    x_future_2frames = x_tensor[:, :, original_frames:original_frames+2, :, :]

    # --- 4. PREDICTION PIPELINE ---
    print("\n=== RUNNING PREDICTION ===")
    with torch.no_grad():
        with torch.amp.autocast(device_type='cuda', dtype=torch.float32):
            
            # A. Get Past Latents & Skips
            z_outputs = encoder([x_past], gram_mode=False, training_mode=False)[0]
            z_past = z_outputs[-1] if isinstance(z_outputs, list) else z_outputs
            
            h = x_past
            for i in range(3): h = encoder.backbone.compressor[i](h)
            skip_32 = h[:, :, -1, :, :] 
            for i in range(3, 6): h = encoder.backbone.compressor[i](h)
            skip_16 = h[:, :, -1, :, :] 
            
            # B. Predict Future Latent
            num_temporal_tokens = original_frames // tubelet_size 
            z_pred = temporal_model(z_past, num_temporal_tokens=num_temporal_tokens)
            
            # C. Decode to Pixels
            x_pred = spatial_decoder(z_pred, skip_16, skip_32)
            
            # D. Isolate Target Frame
            x_target_pixel = x_future_2frames[:, 0:1, 0:1, :, :]
            pixel_mse = F.mse_loss(x_pred, x_target_pixel).item()
            print(f"Raw Pixel MSE (Before Scaling): {pixel_mse:.6f}")

    # --- 5. GENERATE PIXEL VISUALIZATION ---
    print("\nGenerating Future Frame Prediction Plot...")
    vis_dir = "./visualization"
    os.makedirs(vis_dir, exist_ok=True)
    
    # 1. Convert both to standard float32 NumPy arrays FIRST
    x_target_np = x_target_pixel[:, 0, 0, :, :].float().cpu().numpy()
    x_pred_raw_np = x_pred[:, 0, 0, :, :].float().cpu().numpy()

    # 2. Match the mean and standard deviation of the GT
    # Using axis=(1, 2) because shape is [Batch, Height, Width]
    gt_mean = x_target_np.mean(axis=(1, 2), keepdims=True)
    gt_std = x_target_np.std(axis=(1, 2), keepdims=True)

    pred_mean = x_pred_raw_np.mean(axis=(1, 2), keepdims=True)
    pred_std = x_pred_raw_np.std(axis=(1, 2), keepdims=True)
    
    # Safety catch to avoid division by zero
    pred_std = np.where(pred_std == 0, 1e-8, pred_std)

    # 3. Shift and scale the prediction using NumPy math
    x_pred_np = ((x_pred_raw_np - pred_mean) / pred_std) * gt_std + gt_mean
    
    num_samples = min(4, x_target_np.shape[0]) 
    fig, axes = plt.subplots(2, num_samples, figsize=(4 * num_samples, 8))
    
    model_name = cfgs_model.get("model_name", "unet").upper()
    fig.suptitle(f"{model_name}: Ground Truth vs. Post-Processed Prediction (Step 11)", fontsize=18)

    for i in range(num_samples):
        ax_gt = axes[0, i] if num_samples > 1 else axes[0]
        ax_pred = axes[1, i] if num_samples > 1 else axes[1]
        
        vmin_gt = x_target_np[i].min()
        vmax_gt = x_target_np[i].max()
        
        # Row 1: Ground Truth
        ax_gt.imshow(x_target_np[i], cmap='viridis', vmin=vmin_gt, vmax=vmax_gt)
        ax_gt.set_title(f"Sample {i}: Ground Truth\n(Range: {vmin_gt:.2f} to {vmax_gt:.2f})")
        ax_gt.axis('off')
        
        # Row 2: Prediction (Now sharing the exact same scale)
        vmin_pred = x_pred_np[i].min()
        vmax_pred = x_pred_np[i].max()
        ax_pred.imshow(x_pred_np[i], cmap='viridis', vmin=vmin_pred, vmax=vmax_pred)
        ax_pred.set_title(f"Sample {i}: Prediction\n(Scaled Range: {vmin_pred:.2f} to {vmax_pred:.2f})")
        ax_pred.axis('off')
        
    plt.tight_layout()
    save_path = os.path.join(vis_dir, f"{model_name}_pde_future_prediction.png")
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    
    print(f"Success! Prediction plot saved to: {save_path}")


if __name__ == "__main__":
    # main()
    evaluate_future_frames()
    # cd vjepa2
    # python -m app.evaluate_pde_unet_decoder