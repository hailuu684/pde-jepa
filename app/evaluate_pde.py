import os
import yaml
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from pathlib import Path

# Import your custom V-JEPA modules
from app.vjepa_2_1.utils import init_video_model
from src.datasets.pde_dataset import make_pdedataset
import torch.nn as nn
import torch.nn.functional as F

# ==========================================
# 1. TEMPORAL PREDICTOR ONLY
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
        self.up1 = nn.ConvTranspose2d(embed_dim, 128, kernel_size=2, stride=2)
        self.conv1 = nn.Sequential(nn.Conv2d(128, 128, kernel_size=3, padding=1), nn.GELU(), nn.BatchNorm2d(128))
        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.conv2 = nn.Sequential(nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.GELU(), nn.BatchNorm2d(64))
        self.head = nn.Conv2d(64, out_channels, kernel_size=3, padding=1)

    def forward(self, z):
        B, T, N, D = z.shape
        grid_size = int(N ** 0.5) 
        z = z.view(B * T, grid_size, grid_size, D).permute(0, 3, 1, 2)
        x = self.conv1(self.up1(z)) 
        x = self.conv2(self.up2(x)) 
        x = self.head(x)            
        x = x.view(B, x.shape[1], T, x.shape[-2], x.shape[-1])
        return x


def visualize_current_latent_feature():
    # 1. Setup paths and parameters
    config_path = "/home/luutunghai@gmail.com/projects/physics_informed_ML/vjepa2/configs/train_2_1/vitb16/train_pde_64px.yaml"
    with open(config_path, "r") as f:
        cfgs = yaml.load(f, Loader=yaml.FullLoader)
        
    folder = cfgs.get("folder", "./logs/vjepa_pde_run1")
    checkpoint_path = os.path.join(folder, "latest.pth.tar")
    vis_dir = "./visualization"
    
    # Create visualization directory if it doesn't exist
    Path(vis_dir).mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Loading checkpoint from: {checkpoint_path}")

    # 2. Rebuild the Encoder
    cfgs_model = cfgs.get("model")
    encoder, _ = init_video_model(
        uniform_power=cfgs_model.get("uniform_power", True),
        use_mask_tokens=False, # No masks needed for pure inference!
        num_mask_tokens=0,
        zero_init_mask_tokens=True,
        device=device,
        patch_size=cfgs.get("data").get("patch_size", 4),
        max_num_frames=max(cfgs.get("data").get("dataset_fpcs")),
        tubelet_size=cfgs.get("data").get("tubelet_size", 2),
        model_name=cfgs_model.get("model_name"),
        crop_size=cfgs.get("data").get("crop_size", 64),
        pred_depth=cfgs_model.get("pred_depth"),
        pred_num_heads=cfgs_model.get("pred_num_heads"),
        pred_embed_dim=cfgs_model.get("pred_embed_dim"),
        use_sdpa=cfgs.get("meta").get("use_sdpa", True),
        return_all_tokens=True,
        use_rope=cfgs_model.get("use_rope", True),
        interpolate_rope=cfgs_model.get("interpolate_rope", False)
    )

    # 3. Load the Weights
    checkpoint = torch.load(checkpoint_path, map_location=device)
    # The target_encoder usually holds the most stable moving-average weights
    encoder.load_state_dict(checkpoint['target_encoder']) 
    encoder.eval()
    print("Weights loaded successfully!")

    # 4. Load the TEST Dataset (Remaining 20% of the data)
    print("Loading Test Dataset...")
    _, test_loader, _ = make_pdedataset(
        mat_file_path=cfgs.get("data").get("datasets")[0],
        batch_size=4, # Small batch for visualization
        t_in=cfgs.get("data").get("dataset_fpcs")[0],
        num_clips=1,
        transform=None, # We'll handle tensor conversion manually here for clarity
        training=False, # CRITICAL: This pulls the Test Split!
        rank=0,
        world_size=1,
    )

    # 5. Grab a batch and run inference
    # PDEDataset returns (buffer, label, clip_indices). Buffer is a list of clips.
    buffer, _, _ = next(iter(test_loader))
    
    # buffer[0] shape from our dataset: [Batch, T, H, W, 3] as numpy arrays
    # raw_numpy_batch = buffer[0] 

    raw_tensor_batch = buffer[0]
    
    x_tensor = raw_tensor_batch.float().to(device)

    # Just permute the existing tensor to [B, C, T, H, W] and send to GPU
    # x_tensor = raw_tensor_batch.permute(0, 4, 1, 2, 3).float().to(device)
    
    # Keep a numpy copy on the CPU for Matplotlib plotting later
    raw_numpy_batch = raw_tensor_batch.permute(0, 2, 3, 4, 1).cpu().numpy()
    
    with torch.no_grad():
        with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):
            # 1. Wrap x_tensor in a list because MultiSeqWrapper expects multiple crops 
            # 2. Change 'training' to 'training_mode' 
            features_list = encoder([x_tensor], gram_mode=False, training_mode=False)
            
            # MultiSeqWrapper returns a list of outputs corresponding to our list of inputs.
            # Grab the output for our first (and only) input crop.
            features = features_list[0]
            
            # V-JEPA might output a list of hierarchical layers. We take the final layer [-1].
            if isinstance(features, list):
                features = features[-1]

    # features shape: [Batch, Sequence_Length, Embed_Dim] 
    # Example: [4, 1280, 384]
    B, SeqLen, Dim = features.shape
    features_np = features.float().cpu().numpy()

    # 6. Apply PCA to the Latent Space
    print("Applying PCA to Latent Representations...")
    features_flat = features_np.reshape(-1, Dim) # Flatten everything for global PCA
    pca = PCA(n_components=3)
    pca_proj = pca.fit_transform(features_flat)
    
    # Normalize PCA components to [0, 1] for RGB visualization
    pca_proj = (pca_proj - pca_proj.min(axis=0)) / (pca_proj.max(axis=0) - pca_proj.min(axis=0))
    
    # Reshape back to [Batch, TimeTokens, HeightTokens, WidthTokens, 3]
    # For patch=4, tubelet=2: Time=5, H=16, W=16
    T_tokens = cfgs.get("data").get("dataset_fpcs")[0] // cfgs.get("data").get("tubelet_size", 2)
    H_tokens = cfgs.get("data").get("crop_size", 64) // cfgs.get("data").get("patch_size", 4)
    W_tokens = H_tokens
    
    pca_video = pca_proj.reshape(B, T_tokens, H_tokens, W_tokens, 3)

    # 7. Plotting! 
    # We will plot the 1st test sample in the batch.
    sample_idx = 0
    num_timesteps_to_plot = T_tokens

    fig, axes = plt.subplots(2, num_timesteps_to_plot, figsize=(3 * num_timesteps_to_plot, 6))
    fig.suptitle("V-JEPA PDE Inference: Raw Physics vs. Latent Features", fontsize=16)

    for t in range(num_timesteps_to_plot):
        # Top Row: Raw Input Data
        # We plot the first channel [0] of the corresponding original timeframe
        # Since tubelet=2, token t corresponds to raw frame t*2
        ax_raw = axes[0, t]
        raw_frame = raw_numpy_batch[sample_idx, t * 2, :, :, 0] 
        ax_raw.imshow(raw_frame, cmap='viridis')
        ax_raw.set_title(f"Raw Input (t={t*2})")
        ax_raw.axis('off')

        # Bottom Row: PCA of Latent Space
        ax_pca = axes[1, t]
        latent_frame = pca_video[sample_idx, t, :, :, :]
        # Use nearest interpolation to clearly see the 16x16 patch boundaries
        ax_pca.imshow(latent_frame, interpolation='nearest') 
        ax_pca.set_title(f"Latent PCA (token t={t})")
        ax_pca.axis('off')

    plt.tight_layout()
    save_path = os.path.join(vis_dir, "pde_latent_evaluation.png")
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    
    print(f"Success! Visualization saved to {save_path}")


def visualize_future_latent():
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
    patch_size = cfgs.get("data").get("patch_size", 4)
    crop_size = cfgs.get("data").get("crop_size", 64)

    # --- 1. Rebuild and Load Frozen Encoder ---
    cfgs_model = cfgs.get("model")
    encoder, _ = init_video_model(
        uniform_power=cfgs_model.get("uniform_power", True),
        use_mask_tokens=False, num_mask_tokens=0, zero_init_mask_tokens=True,
        device=device, patch_size=patch_size, max_num_frames=original_frames, tubelet_size=tubelet_size,
        model_name=cfgs_model.get("model_name"), crop_size=crop_size, pred_depth=cfgs_model.get("pred_depth"),
        pred_num_heads=cfgs_model.get("pred_num_heads"), pred_embed_dim=cfgs_model.get("pred_embed_dim"), 
        use_sdpa=cfgs.get("meta").get("use_sdpa", True), return_all_tokens=True, 
        use_rope=cfgs_model.get("use_rope", True), interpolate_rope=cfgs_model.get("interpolate_rope", False)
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
    print("Weights loaded successfully matching checkpoint architecture!")

    # --- 3. Load Test Dataset ---
    _, test_loader, _ = make_pdedataset(
        mat_file_path=cfgs.get("data").get("datasets")[0],
        batch_size=4, t_in=original_frames, num_clips=1, 
        transform=None, training=False, rank=0, world_size=1, collator=None
    )

    buffer = next(iter(test_loader))
    x_tensor = buffer[0][0].float().to(device)
    x_past = x_tensor[:, :, :original_frames, :, :]   

    # --- 4. The Full World Model Pipeline ---
    print("Running Full Physics World Model...")
    with torch.no_grad():
        with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):
            
            # A. Encode Context to Latents
            z_outputs = encoder([x_past], gram_mode=False, training_mode=False)[0]
            z_past = z_outputs[-1] if isinstance(z_outputs, list) else z_outputs
            
            B, Total_Tokens, D = z_past.shape
            num_temporal_tokens = original_frames // tubelet_size 
            N_spatial = Total_Tokens // num_temporal_tokens
            
            # B. Autoregressive Rollout in Latent Space
            current_z = z_past.clone()
            z_preds = []
            num_future_steps = 6 # Predict 6 steps into the future
            
            for step in range(num_future_steps):
                input_z = current_z[:, -(num_temporal_tokens * N_spatial):, :]
                z_next = temporal_model(input_z, num_temporal_tokens=num_temporal_tokens)
                z_preds.append(z_next)
                
                z_next_flat = z_next.view(B, N_spatial, D)
                current_z = torch.cat([current_z, z_next_flat], dim=1)
                
            # Combine all 6 predicted latent steps
            z_pred_all = torch.cat(z_preds, dim=1) 

            # C. Decode ALL Predicted Latents back to Pixels
            x_pred_all = spatial_decoder(z_pred_all) 

    # --- 5. Format for Plotting ---
    # .float() ensures no NumPy BFloat16 crash!
    x_past_np = x_past[:, 0, :, :, :].float().cpu().numpy() 
    x_pred_np = x_pred_all[:, 0, :, :, :].float().cpu().numpy() 

    # --- 6. Plotting ---
    print("Generating Plot...")
    sample_idx = 0 
    
    fig, axes = plt.subplots(2, 6, figsize=(24, 8))
    fig.suptitle("Full Pipeline: Context Pixels vs. Autoregressive Pixel Predictions", fontsize=20)

    # Row 1: Context Pixels
    for t in range(6):
        ax = axes[0, t]
        if t < num_temporal_tokens: 
            raw_frame = x_past_np[sample_idx, t * tubelet_size, :, :]
            ax.imshow(raw_frame, cmap='viridis')
            ax.set_title(f"Context Frame {t * tubelet_size + 1}")
        else:
            ax.set_title("Target ->") 
        ax.axis('off')

    # Row 2: Decoded Future Pixels
    for t in range(6):
        ax = axes[1, t]
        pred_frame = x_pred_np[sample_idx, t, :, :]
        ax.imshow(pred_frame, cmap='viridis')
        ax.set_title(f"Predicted Future Step {t + 1}")
        ax.axis('off')

    plt.tight_layout()
    save_path = os.path.join(vis_dir, "full_pipeline_rollout.png")
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    
    print(f"Success! Visualization saved to {save_path}")

    

if __name__ == "__main__":
    visualize_future_latent()

    # python -m app.evaluate_pde