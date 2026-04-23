import os
import random
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

# Import V-JEPA components
from app.vjepa_2_1.transforms import make_transforms
from app.vjepa_2_1.utils import init_video_model
from src.utils.logging import AverageMeter, CSVLogger, get_logger, gpu_timer
import matplotlib.pyplot as plt
from physicsnemo.models.fno import FNO
from src.datasets.pde_dataset import make_pdedataset

_GLOBAL_SEED = 0
random.seed(_GLOBAL_SEED)
np.random.seed(_GLOBAL_SEED)
torch.manual_seed(_GLOBAL_SEED)
torch.backends.cudnn.benchmark = True

logger = get_logger(__name__, force=True)

# ==========================================
# 1. THE DECODER ARCHITECTURES & LOSS
# ==========================================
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
    def __init__(self, embed_dim=384, out_channels=1, padding_mode='replicate'):
        super().__init__()
        self.embed_dim = embed_dim
        
        # Block 1: 16x16 -> 32x32
        self.block1 = nn.Sequential(
            nn.Conv2d(embed_dim + embed_dim, 256, kernel_size=3, padding=1, padding_mode=padding_mode), # circular
            nn.GroupNorm(8, 256), 
            nn.GELU(),
            nn.Conv2d(256, 128, kernel_size=3, padding=1, padding_mode=padding_mode),
            nn.GroupNorm(8, 128),
            nn.GELU()
        )
        
        # Block 2: 32x32 -> 64x64
        self.block2 = nn.Sequential(
            nn.Conv2d(128 + 64, 64, kernel_size=3, padding=1, padding_mode=padding_mode),
            nn.GroupNorm(4, 64),
            nn.GELU(),
            nn.Conv2d(64, 32, kernel_size=3, padding=1, padding_mode=padding_mode),
            nn.GroupNorm(4, 32),
            nn.GELU()
        )
        
        self.head = nn.Conv2d(32, out_channels, kernel_size=3, padding=1, padding_mode=padding_mode)

    def forward(self, z_pred, skip_16, skip_32):
        B, T, N, D = z_pred.shape
        grid_size = int(N ** 0.5) 
        
        # 1. Format the Latent Prediction (Starts at 16x16)
        x = z_pred.reshape(B * T, grid_size, grid_size, D).permute(0, 3, 1, 2)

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


# ==========================================
# 1. FNO-based models
# ==========================================
    
class TemporalLatentPredictor_10Step(nn.Module):
    """Predicts 5 future latent steps (10 frames) with proper spatial embeddings."""
    def __init__(self, embed_dim=384, num_layers=6, num_heads=6, future_steps=5, num_patches=256): 
        super().__init__()
        self.future_steps = future_steps
        self.embed_dim = embed_dim
        
        # 1. Temporal Positional Encoding (Which frame is this?)
        self.mask_tokens = nn.Parameter(torch.zeros(1, future_steps, 1, embed_dim))
        nn.init.normal_(self.mask_tokens, std=0.02) 
        
        # 2. NEW: Spatial Positional Encoding (Where is this on the 16x16 grid?)
        self.spatial_pos_embed = nn.Parameter(torch.zeros(1, 1, num_patches, embed_dim))
        nn.init.normal_(self.spatial_pos_embed, std=0.02)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dim_feedforward=embed_dim * 4,
            batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
    def forward(self, z_past, num_temporal_tokens):
        B, Total_Tokens, D = z_past.shape
        N_spatial = Total_Tokens // num_temporal_tokens
        
        # Reshape past latents
        z_past_reshaped = z_past.view(B, num_temporal_tokens, N_spatial, D)
        
        # Expand Temporal Masks
        future_masks = self.mask_tokens.expand(B, self.future_steps, N_spatial, D)
        
        # NEW: Add Spatial unique coordinates to break the symmetry!
        future_masks = future_masks + self.spatial_pos_embed
        
        z_full = torch.cat([z_past_reshaped, future_masks], dim=1)
        total_t = num_temporal_tokens + self.future_steps
        z_full_flat = z_full.view(B, total_t * N_spatial, D)
        
        # Causal Mask
        mask = torch.zeros(total_t * N_spatial, total_t * N_spatial, device=z_past.device)
        for t_target in range(total_t):
            for t_source in range(total_t):
                if t_source > t_target:
                    target_start = t_target * N_spatial
                    target_end = (t_target + 1) * N_spatial
                    source_start = t_source * N_spatial
                    source_end = (t_source + 1) * N_spatial
                    mask[target_start:target_end, source_start:source_end] = float('-inf')
                    
        z_out = self.transformer(z_full_flat, mask=mask)
        z_future = z_out[:, -(self.future_steps * N_spatial):, :]
        z_next = z_future.reshape(B, self.future_steps, N_spatial, D)
        return z_next


class SpectralConv2d(nn.Module):
    """2D Fourier Layer based on the author's 3D implementation."""
    def __init__(self, in_channels, out_channels, modes1, modes2):
        super(SpectralConv2d, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1 
        self.modes2 = modes2

        self.scale = (1 / (in_channels * out_channels))
        self.weights1 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2, dtype=torch.cfloat))
        self.weights2 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2, dtype=torch.cfloat))

    def forward(self, x):
        batchsize = x.shape[0]
        x_ft = torch.fft.rfft2(x, norm='ortho')

        out_ft = torch.zeros(batchsize, self.out_channels,  x.size(-2), x.size(-1)//2 + 1, dtype=torch.cfloat, device=x.device)
        out_ft[:, :, :self.modes1, :self.modes2] = \
            torch.einsum("bixy,ioxy->boxy", x_ft[:, :, :self.modes1, :self.modes2], self.weights1)
        out_ft[:, :, -self.modes1:, :self.modes2] = \
            torch.einsum("bixy,ioxy->boxy", x_ft[:, :, -self.modes1:, :self.modes2], self.weights2)

        x = torch.fft.irfft2(out_ft, s=(x.size(-2), x.size(-1)), norm='ortho')
        return x


class LatentFNO2d(nn.Module):
    """
    CNN-FNO Hybrid Autoregressive Decoder.
    Uses learned Transposed Convolutions to reconstruct high frequencies 
    before enforcing spectral physics.
    """
    def __init__(self, embed_dim=384, modes=12, width=32, out_channels=1, S=64):
        super(LatentFNO2d, self).__init__()
        self.S = S
        self.embed_dim = embed_dim
        self.width = width
        
        # ==========================================
        # 1. LEARNED UPSAMPLER (16x16 -> 64x64)
        # ==========================================
        self.spatial_upsampler = nn.Sequential(
            # Layer 1: 16x16 -> 32x32
            nn.ConvTranspose2d(embed_dim, 128, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            # Layer 2: 32x32 -> 64x64
            nn.ConvTranspose2d(128, width, kernel_size=4, stride=2, padding=1),
            nn.GELU()
        )
        
        # ==========================================
        # 2. FNO SPECTRAL DECODER
        # ==========================================
        # `width` (from upsampler) + 2 (X, Y) + 1 (Previous Frame) = width + 3
        self.fc0 = nn.Linear(width + 3, width) 

        self.conv0 = SpectralConv2d(width, width, modes, modes)
        self.conv1 = SpectralConv2d(width, width, modes, modes)
        self.conv2 = SpectralConv2d(width, width, modes, modes)
        self.conv3 = SpectralConv2d(width, width, modes, modes)
        
        self.w0 = nn.Conv2d(width, width, 1)
        self.w1 = nn.Conv2d(width, width, 1)
        self.w2 = nn.Conv2d(width, width, 1)
        self.w3 = nn.Conv2d(width, width, 1)

        self.fc1 = nn.Linear(width, 128)
        self.fc2 = nn.Linear(128, out_channels)

    def forward(self, z_t, x_prev):
        # z_t    : [Batch, N_spatial(256), Dim(384)]
        # x_prev : [Batch, 1, 64, 64]
        B, N, D = z_t.shape
        grid_size = int(N ** 0.5) # 16
        
        # 1. Reshape latents for Convolution [B, 384, 16, 16]
        x_latent = z_t.reshape(B, grid_size, grid_size, D).permute(0, 3, 1, 2)
        
        # 2. Learned Upsampling -> [B, width, 64, 64]
        x_upsampled = self.spatial_upsampler(x_latent)
        
        # Permute for Grid Concatenation -> [B, 64, 64, width]
        x = x_upsampled.permute(0, 2, 3, 1) 
        
        # 3. Spatial Grids (X, Y)
        grid1d = torch.linspace(0, 1, self.S, device=x.device)
        Y, X = torch.meshgrid(grid1d, grid1d, indexing='ij')
        gridx = X.reshape(1, self.S, self.S, 1).expand(B, -1, -1, 1)
        gridy = Y.reshape(1, self.S, self.S, 1).expand(B, -1, -1, 1)
        
        # 4. Format previous frame -> [B, 64, 64, 1]
        x_prev_permuted = x_prev.permute(0, 2, 3, 1) 
        
        # 5. Combine everything: [B, 64, 64, width + 3]
        x = torch.cat((x, gridx, gridy, x_prev_permuted), dim=-1) 
        
        # Project and permute back for Spectral Layers -> [B, width, 64, 64]
        x = self.fc0(x).permute(0, 3, 1, 2) 
        
        # 6. FNO Spectral Math
        x1 = self.conv0(x)
        x2 = self.w0(x)
        x = F.gelu(x1 + x2)
        
        x1 = self.conv1(x)
        x2 = self.w1(x)
        x = F.gelu(x1 + x2)
        
        x1 = self.conv2(x)
        x2 = self.w2(x)
        x = F.gelu(x1 + x2)
        
        x1 = self.conv3(x)
        x2 = self.w3(x)
        x = x1 + x2

        # 7. Final Pixel Projection
        x = x.permute(0, 2, 3, 1)
        x = F.gelu(self.fc1(x))
        x = self.fc2(x) 
        
        # Output shape: [Batch, Channels(1), X(64), Y(64)]
        return x.permute(0, 3, 1, 2)


class NvidiaLatentFNO2d(nn.Module):
    """
    Wrapper for NVIDIA's enterprise FNO.
    Takes the previous pixel frame and the current latent step to predict the next frame.
    """
    def __init__(self, embed_dim=384, modes=12, width=32, out_channels=1, S=64):
        super().__init__()
        self.S = S
        
        # 384 (Latent z_t) + 2 (X, Y Grids) + 1 (Previous Frame x_t-1) = 387 channels
        total_in_channels = embed_dim + 3
        
        # Initialize NVIDIA's Hardened FNO
        self.nvidia_fno = FNO(
            in_channels=total_in_channels,
            out_channels=out_channels,
            dimension=2,                # Explicitly tell PhysicsNeMo to use 2D FFTs
            latent_channels=width,      # Width of the internal spectral layers
            num_fno_layers=4,           # 4 Spectral blocks
            num_fno_modes=[modes, modes] # Frequencies to keep in X and Y
        )

    def forward(self, z_t, x_prev):
        # z_t    : [Batch, N_spatial(256), Dim(384)]
        # x_prev : [Batch, 1, 64, 64]
        B, N, D = z_t.shape
        grid_size = int(N ** 0.5) 
        
        # 1. Upsample the single latent step to 64x64
        x = z_t.reshape(B, grid_size, grid_size, D).permute(0, 3, 1, 2)
        x = F.interpolate(x, size=(self.S, self.S), mode='bilinear', align_corners=False)
        # x shape: [B, 384, 64, 64]
        
        # 2. Spatial Grids (X, Y)
        grid1d = torch.linspace(0, 1, self.S, device=x.device)
        Y, X = torch.meshgrid(grid1d, grid1d, indexing='ij')
        
        # Shape: [B, 1, 64, 64]
        gridx = X.reshape(1, 1, self.S, self.S).expand(B, -1, -1, -1)
        gridy = Y.reshape(1, 1, self.S, self.S).expand(B, -1, -1, -1)
        
        # 3. Concatenate everything along the Channel dimension for NVIDIA
        # Channels: 384 + 1 + 1 + 1 = 387
        x_in = torch.cat((x, gridx, gridy, x_prev), dim=1) 
        
        # 4. Pass directly into NVIDIA's API
        x_out = self.nvidia_fno(x_in)
        
        return x_out


class RelativeLpLoss(nn.Module):
    """Calculates the Relative L2 error across the predicted 10 frames."""
    def __init__(self, p=2):
        super(RelativeLpLoss, self).__init__()
        self.p = p

    def forward(self, x, y):
        num_examples = x.size(0)
        diff_norms = torch.norm(x.reshape(num_examples,-1) - y.reshape(num_examples,-1), self.p, 1)
        y_norms = torch.norm(y.reshape(num_examples,-1), self.p, 1)
        return torch.mean(diff_norms / y_norms)


class GaussianNormalizer(object):
    """Normalizes high-frequency data to stabilize FNO training."""
    def __init__(self, x, eps=0.00001):
        super(GaussianNormalizer, self).__init__()
        self.mean = torch.mean(x)
        self.std = torch.std(x)
        self.eps = eps

    def encode(self, x):
        return (x - self.mean) / (self.std + self.eps)

    def decode(self, x):
        return (x * (self.std + self.eps)) + self.mean

    def cuda(self):
        self.mean = self.mean.cuda()
        self.std = self.std.cuda()


def spatial_gradient_loss(pred, target):
    pred_dx = pred[:, :, :, :, 1:] - pred[:, :, :, :, :-1]
    target_dx = target[:, :, :, :, 1:] - target[:, :, :, :, :-1]
    pred_dy = pred[:, :, :, 1:, :] - pred[:, :, :, :-1, :]
    target_dy = target[:, :, :, 1:, :] - target[:, :, :, :-1, :]
    return F.mse_loss(pred_dx, target_dx) + F.mse_loss(pred_dy, target_dy)


# ==========================================
# 3. THE PHYSICS LOSS FUNCTION
# ==========================================

def calc_physics_conservation_loss(pred, target):
    """Penalizes violations of global conservation and structural variance."""
    
    # 1. Global Conservation (CHANGE .sum TO .mean)
    # This prevents the MSE from exploding across the 4096 pixels
    pred_mass = torch.mean(pred, dim=[-1, -2])
    target_mass = torch.mean(target, dim=[-1, -2])
    loss_mass = F.mse_loss(pred_mass, target_mass)
    
    # 2. Structural Variance (This is naturally stable)
    pred_var = torch.var(pred, dim=[-1, -2])
    target_var = torch.var(target, dim=[-1, -2])
    loss_variance = F.mse_loss(pred_var, target_var)
    
    return loss_mass + loss_variance


# ==========================================
# 4. FOURIER LOSS FUNCTION TO CAPTURE HIGH-FREQUENCY DETAILS
# ==========================================
def calc_high_freq_fourier_loss(pred, target):
    """
    Transforms predictions to the frequency domain and heavily penalizes 
    errors in the high-frequency spectrum (small vortices and sharp edges).
    """
    # 1. Cast to float32 (FFT operations can be unstable in bfloat16)
    pred_f = pred.float()
    target_f = target.float()
    
    # 2. Apply 2D Real Fast Fourier Transform across the spatial grid (last two dims)
    fft_pred = torch.fft.rfft2(pred_f, dim=(-2, -1), norm="ortho")
    fft_target = torch.fft.rfft2(target_f, dim=(-2, -1), norm="ortho")
    
    # 3. Extract the Amplitude (Magnitude) of the frequencies
    mag_pred = torch.abs(fft_pred)
    mag_target = torch.abs(fft_target)
    
    # 4. Create a High-Frequency Weighting Mask
    # This maps the distance of each frequency component from the center (0,0)
    H, W = pred.shape[-2], pred.shape[-1]
    freq_y = torch.fft.fftfreq(H).view(-1, 1).to(pred.device)
    freq_x = torch.fft.rfftfreq(W).view(1, -1).to(pred.device)
    
    # Calculate radial distance (k = sqrt(kx^2 + ky^2))
    radial_freq = torch.sqrt(freq_x**2 + freq_y**2)
    
    # 5. Calculate Weighted MSE
    # Multiplying by radial_freq means low frequencies (near 0) get ignored, 
    # and high frequencies get a massive multiplier.
    loss_fourier = torch.mean(radial_freq * (mag_pred - mag_target)**2)
    
    return loss_fourier


# ==========================================
# 4. THE MAIN TRAINING SCRIPT
# ==========================================
def main(args, resume_preempt=False):
    # Dynamic config overrides
    args["folder"] = "./logs/decoder_run"
    original_frames = args["data"]["dataset_fpcs"][0]
    args["data"]["dataset_fpcs"] = [original_frames + 2]
    
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    logger.info("Initialized Single GPU Training for PDE Decoder")

    folder = args.get("folder")
    os.makedirs(folder, exist_ok=True)
    
    cfgs_meta = args.get("meta")
    cfgs_model = args.get("model")
    cfgs_data = args.get("data")
    cfgs_opt = args.get("optimization")

    dtype = torch.bfloat16 if cfgs_meta.get("dtype", "float32").lower() == "bfloat16" else torch.float32
    mixed_precision = dtype != torch.float32

    # --- 1. INITIALIZE & LOAD V-JEPA ENCODER ---
    encoder, _ = init_video_model(
        uniform_power=cfgs_model.get("uniform_power", False),
        use_mask_tokens=False, num_mask_tokens=0, zero_init_mask_tokens=True,
        device=device, patch_size=cfgs_data.get("patch_size", 4),
        max_num_frames=original_frames, tubelet_size=cfgs_data.get("tubelet_size", 2),
        model_name=cfgs_model.get("model_name"), crop_size=cfgs_data.get("crop_size", 64),
        pred_depth=cfgs_model.get("pred_depth"), pred_num_heads=cfgs_model.get("pred_num_heads"),
        pred_embed_dim=cfgs_model.get("pred_embed_dim"), use_sdpa=cfgs_meta.get("use_sdpa", False),
        return_all_tokens=True, use_rope=cfgs_model.get("use_rope", True)
    )

    pretrained_path = "./logs/vjepa_pde_run1/latest.pth.tar" 
    logger.info(f"Loading Frozen V-JEPA weights from {pretrained_path}")
    checkpoint = torch.load(pretrained_path, map_location=device)
    encoder.load_state_dict(checkpoint['target_encoder'])
    encoder.eval()
    for param in encoder.parameters():
        param.requires_grad = False

    # --- 2. INITIALIZE DECODER MODELS ---
    embed_dim = 384 if cfgs_model.get("model_name") == "vit_pde_small" else 768
    temporal_model = TemporalLatentPredictor(embed_dim=embed_dim).to(device)
    spatial_decoder = PDESpatialDecoder(embed_dim=embed_dim, out_channels=1, padding_mode=cfgs_model.get('padding')).to(device)

    # --- 3. DATA LOADERS ---
    transform = make_transforms(random_horizontal_flip=False, crop_size=cfgs_data.get("crop_size", 64))
    
    # Training Loader
    _, train_loader, _ = make_pdedataset(
        mat_file_path=cfgs_data.get("datasets")[0],
        batch_size=cfgs_data.get("batch_size"),
        t_in=cfgs_data.get("dataset_fpcs")[0], 
        num_clips=1, transform=transform, collator=None,
        training=True, rank=0, world_size=1,
    )

    # Validation Loader (training=False)
    _, val_loader, _ = make_pdedataset(
        mat_file_path=cfgs_data.get("datasets")[0],
        batch_size=cfgs_data.get("batch_size"),
        t_in=cfgs_data.get("dataset_fpcs")[0], 
        num_clips=1, transform=transform, collator=None,
        training=False, rank=0, world_size=1,
    )

    # --- 4. OPTIMIZER ---
    optimizer = torch.optim.AdamW(
        list(temporal_model.parameters()) + list(spatial_decoder.parameters()),
        lr=cfgs_opt.get("lr", 1e-4),
        weight_decay=cfgs_opt.get("weight_decay", 0.05)
    )
    scaler = torch.cuda.amp.GradScaler() if mixed_precision else None

    # --- 5. TRAINING LOOP ---
    num_epochs = cfgs_opt.get("epochs", 50) 
    
    # Updated CSV Logger to track Validation MSE
    log_file = os.path.join(folder, "decoder_log.csv")
    csv_logger = CSVLogger(log_file, ("%d", "epoch"), ("%.5f", "train_total_loss"), ("%.5f", "train_mse"), ("%.5f", "val_mse"))
    
    for epoch in range(num_epochs):
        logger.info(f"--- Decoder Epoch {epoch + 1} ---")
        
        # Tracking Meters
        train_loss_meter = AverageMeter()
        train_mse_meter = AverageMeter()
        val_mse_meter = AverageMeter()

        # ==========================================
        # TRAINING PHASE
        # ==========================================
        temporal_model.train()
        spatial_decoder.train()

        for itr, batch in enumerate(train_loader):
            clips = batch[0][0].to(device, non_blocking=True)
            x_past = clips[:, :, :original_frames, :, :]   
            x_target = clips[:, 0:1, original_frames:original_frames+1, :, :] 
            
            optimizer.zero_grad()

            with torch.amp.autocast(device_type='cuda', dtype=dtype, enabled=mixed_precision):
                with torch.no_grad():
                    z_outputs = encoder([x_past], gram_mode=False, training_mode=False)[0]
                    z_past = z_outputs[-1] if isinstance(z_outputs, list) else z_outputs
                
                num_temporal_tokens = original_frames // cfgs_data.get("tubelet_size", 2)
                z_pred = temporal_model(z_past, num_temporal_tokens=num_temporal_tokens)
                x_pred = spatial_decoder(z_pred)

                loss_mse = F.mse_loss(x_pred, x_target)
                loss_grad = spatial_gradient_loss(x_pred, x_target)
                total_loss = loss_mse + 0.7 * loss_grad

            if mixed_precision:
                scaler.scale(total_loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                total_loss.backward()
                optimizer.step()

            # Update training tracking
            train_loss_meter.update(total_loss.item())
            train_mse_meter.update(loss_mse.item())

            if itr % 10 == 0:
                logger.info(f"Train [{epoch + 1}, {itr}] | Total Loss: {train_loss_meter.avg:.5f} | MSE: {train_mse_meter.avg:.5f}")

        # ==========================================
        # VALIDATION PHASE
        # ==========================================
        temporal_model.eval()
        spatial_decoder.eval()
        
        with torch.no_grad():
            for val_batch in val_loader:
                clips = val_batch[0][0].to(device, non_blocking=True)
                x_past = clips[:, :, :original_frames, :, :]   
                x_target = clips[:, 0:1, original_frames:original_frames+1, :, :] 

                with torch.amp.autocast(device_type='cuda', dtype=dtype, enabled=mixed_precision):
                    z_outputs = encoder([x_past], gram_mode=False, training_mode=False)[0]
                    z_past = z_outputs[-1] if isinstance(z_outputs, list) else z_outputs
                    
                    num_temporal_tokens = original_frames // cfgs_data.get("tubelet_size", 2)
                    z_pred = temporal_model(z_past, num_temporal_tokens=num_temporal_tokens)
                    x_pred = spatial_decoder(z_pred)

                    # We only care about tracking Pure MSE for validation evaluation
                    val_mse = F.mse_loss(x_pred, x_target)
                
                val_mse_meter.update(val_mse.item())

        # ==========================================
        # LOGGING & SAVING
        # ==========================================
        logger.info(f"Epoch {epoch + 1} Summary | Train MSE: {train_mse_meter.avg:.5f} | Val MSE: {val_mse_meter.avg:.5f}")
        csv_logger.log(epoch + 1, train_loss_meter.avg, train_mse_meter.avg, val_mse_meter.avg)

        save_dict = {
            "temporal_model": temporal_model.state_dict(),
            "spatial_decoder": spatial_decoder.state_dict(),
            "epoch": epoch + 1,
            "train_mse": train_mse_meter.avg,
            "val_mse": val_mse_meter.avg,
        }
        torch.save(save_dict, os.path.join(folder, "decoder_latest.pth.tar"))

    # ==========================================
    # 6. FINAL END-OF-TRAINING VISUALIZATION
    # ==========================================
    logger.info("Generating final validation visualization...")
    vis_dir = "./visualization"
    os.makedirs(vis_dir, exist_ok=True)
    
    temporal_model.eval()
    spatial_decoder.eval()
    
    with torch.no_grad():
        # Grab just ONE batch from the validation set
        for val_batch in val_loader:
            clips = val_batch[0][0].to(device, non_blocking=True)
            x_past = clips[:, :, :original_frames, :, :]   
            x_target = clips[:, 0:1, original_frames:original_frames+1, :, :] 
            
            with torch.amp.autocast(device_type='cuda', dtype=dtype, enabled=mixed_precision):
                z_outputs = encoder([x_past], gram_mode=False, training_mode=False)[0]
                z_past = z_outputs[-1] if isinstance(z_outputs, list) else z_outputs
                
                num_temporal_tokens = original_frames // cfgs_data.get("tubelet_size", 2)
                z_pred = temporal_model(z_past, num_temporal_tokens=num_temporal_tokens)
                x_pred = spatial_decoder(z_pred)
            break # Exit the loop after one batch

    # Convert to standard float32 for NumPy
    x_target_np = x_target[:, 0, 0, :, :].float().cpu().numpy()
    x_pred_np = x_pred[:, 0, 0, :, :].float().cpu().numpy()
    
    # Plot up to 4 samples from the batch
    num_samples = min(4, x_target_np.shape[0]) 
    fig, axes = plt.subplots(2, num_samples, figsize=(4 * num_samples, 8))
    fig.suptitle("End of Training: Ground Truth vs. Predicted Validation Frame", fontsize=18)
    
    for i in range(num_samples):
        # Handle indexing if batch size is 1
        ax_gt = axes[0, i] if num_samples > 1 else axes[0]
        ax_pred = axes[1, i] if num_samples > 1 else axes[1]
        
        vmin_gt = x_target_np[i].min()
        vmax_gt = x_target_np[i].max()
        
        # Top Row: Ground Truth
        ax_gt.imshow(x_target_np[i], cmap='viridis', vmin=vmin_gt, vmax=vmax_gt)
        ax_gt.set_title(f"Sample {i}: Ground Truth\n(Range: {vmin_gt:.2f} to {vmax_gt:.2f})")
        ax_gt.axis('off')
        
        # Bottom Row: Prediction (matching GT scale)
        ax_pred.imshow(x_pred_np[i], cmap='viridis', vmin=vmin_gt, vmax=vmax_gt)
        ax_pred.set_title(f"Sample {i}: Prediction\n(True Range: {x_pred_np[i].min():.2f} to {x_pred_np[i].max():.2f})")
        ax_pred.axis('off')
        
    plt.tight_layout()
    save_path = os.path.join(vis_dir, "final_val_prediction.png")
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Final validation visualization saved to {save_path}")


# U-net training
def main_unet(args, resume_preempt=False):
    args["folder"] = "./logs/decoder_run"
    original_frames = 10 
    num_future_steps = 3
    args["data"]["dataset_fpcs"] = [original_frames + num_future_steps]

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    logger.info("Initialized Single GPU Training for PDE Decoder")

    folder = args.get("folder")
    os.makedirs(folder, exist_ok=True)

    cfgs_meta = args.get("meta")
    cfgs_model = args.get("model")
    cfgs_data = args.get("data")
    cfgs_opt = args.get("optimization")
    model_name = cfgs_model.get("model_name")
    dtype = torch.bfloat16 if cfgs_meta.get("dtype", "float32").lower() == "bfloat16" else torch.float32
    mixed_precision = dtype != torch.float32

    # --- 1. INITIALIZE & LOAD V-JEPA ENCODER ---
    encoder, _ = init_video_model(
        uniform_power=cfgs_model.get("uniform_power", False),
        use_mask_tokens=False, num_mask_tokens=0, zero_init_mask_tokens=True,
        device=device, patch_size=cfgs_data.get("patch_size", 4),
        max_num_frames=original_frames, 
        tubelet_size=cfgs_data.get("tubelet_size", 2),
        model_name=cfgs_model.get("model_name"), crop_size=cfgs_data.get("crop_size", 64),
        pred_depth=cfgs_model.get("pred_depth"), pred_num_heads=cfgs_model.get("pred_num_heads"),
        pred_embed_dim=cfgs_model.get("pred_embed_dim"), use_sdpa=cfgs_meta.get("use_sdpa", False),
        return_all_tokens=True, use_rope=cfgs_model.get("use_rope", True)
    )

    pretrained_path = f"./logs/vjepa_pde_run1/{cfgs_model.get('model_name')}_latest.pth.tar"
    logger.info(f"Loading Frozen V-JEPA weights from {pretrained_path}")
    checkpoint = torch.load(pretrained_path, map_location=device)
    encoder.load_state_dict(checkpoint['target_encoder'])
    encoder.eval()
    for param in encoder.parameters():
        param.requires_grad = False

    embed_dim = 384 if model_name in ["vit_pde_small", "unet_small"] else 768
    temporal_model = TemporalLatentPredictor(embed_dim=embed_dim).to(device)
    spatial_decoder = PDESpatialDecoder(embed_dim=embed_dim, out_channels=1, padding_mode=cfgs_model.get('padding')).to(device)

    transform = make_transforms(random_horizontal_flip=False, crop_size=cfgs_data.get("crop_size", 64))

    _, train_loader, _ = make_pdedataset(
        mat_file_path=cfgs_data.get("datasets")[0], batch_size=cfgs_data.get("batch_size"),
        t_in=cfgs_data.get("dataset_fpcs")[0], num_clips=1, transform=transform, collator=None,
        training=True, rank=0, world_size=1,
    )

    _, val_loader, _ = make_pdedataset(
        mat_file_path=cfgs_data.get("datasets")[0], batch_size=cfgs_data.get("batch_size"),
        t_in=cfgs_data.get("dataset_fpcs")[0], num_clips=1, transform=transform, collator=None,
        training=False, rank=0, world_size=1,
    )

    optimizer = torch.optim.AdamW(
        list(temporal_model.parameters()) + list(spatial_decoder.parameters()),
        lr=cfgs_opt.get("lr", 1e-4), weight_decay=cfgs_opt.get("weight_decay", 0.05)
    )
    scaler = torch.cuda.amp.GradScaler() if mixed_precision else None

    num_epochs = cfgs_opt.get("epochs", 50) 
    log_file = os.path.join(folder, f"{cfgs_model.get('model_name')}_decoder_log.csv")
    
    # NEW: Tracking Mean Error and Latent Error in the CSV
    csv_logger = CSVLogger(
        log_file, 
        ("%d", "epoch"), 
        ("%.5f", "train_total_loss"), 
        ("%.5f", "train_mse"), 
        ("%.5f", "train_mean_err"), 
        ("%.5f", "train_latent"),
        ("%.5f", "val_mse")
    )

    for epoch in range(num_epochs):
        logger.info(f"--- Decoder Epoch {epoch + 1} ---")
        train_loss_meter = AverageMeter()
        train_mse_meter = AverageMeter()
        train_mean_meter = AverageMeter()
        train_latent_meter = AverageMeter()
        val_mse_meter = AverageMeter()

        # --- TRAINING PHASE ---
        temporal_model.train()
        spatial_decoder.train()

        for itr, batch in enumerate(train_loader):
            clips = batch[0][0].to(device, non_blocking=True)
            x_past = clips[:, :, :original_frames, :, :]   
            
            # UPDATE 2: Grab the next 3 continuous frames as the target
            x_target = clips[:, 0:1, original_frames:original_frames+1, :, :] 
            
            optimizer.zero_grad()

            with torch.amp.autocast(device_type='cuda', dtype=dtype, enabled=mixed_precision):
                with torch.no_grad():
                    # 1. Past Latents & Skips (Identical)
                    z_outputs = encoder([x_past], gram_mode=False, training_mode=False)[0]
                    z_past = z_outputs[-1] if isinstance(z_outputs, list) else z_outputs
                    
                    h = x_past
                    for i in range(3): h = encoder.backbone.compressor[i](h)
                    skip_32 = h[:, :, -1, :, :] 
                    for i in range(3, 6): h = encoder.backbone.compressor[i](h)
                    skip_16 = h[:, :, -1, :, :] 

                    # 2. GT Future Latents 
                    # To save heavy compute, we only calculate the latent ground-truth 
                    # for the FIRST future step to act as an anchor.
                    x_shifted = clips[:, :, 1:original_frames+1, :, :]
                    z_target_outputs = encoder([x_shifted], gram_mode=False, training_mode=False)[0]
                    z_target_full = z_target_outputs[-1] if isinstance(z_target_outputs, list) else z_target_outputs
                    num_temporal_tokens = original_frames // cfgs_data.get("tubelet_size", 2)
                    N_spatial = z_target_full.shape[1] // num_temporal_tokens
                    z_target_future_step1 = z_target_full[:, -N_spatial:, :]
                    
                # 3. Predict ALL 3 steps & Decode
                z_pred = temporal_model(z_past, num_temporal_tokens=num_temporal_tokens)
                x_pred = spatial_decoder(z_pred, skip_16, skip_32) # Outputs shape: [B, 1, 3, H, W]
                # x_pred = spatial_decoder(z_pred)

                # 4. CALCULATE LOSSES ACROSS ALL 3 FRAMES
                loss_mse = F.mse_loss(x_pred, x_target)
                loss_grad = spatial_gradient_loss(x_pred, x_target)
                loss_mean = F.mse_loss(x_pred.mean(dim=[-1, -2]), x_target.mean(dim=[-1, -2]))
                
                # --- CRITICAL FIX: LATENT NORMALIZATION & COSINE LOSS ---
                B, D = z_pred.shape[0], z_pred.shape[-1]
                z_pred_step1 = z_pred[:, 0, :, :] 
                
                # 1. Apply V-JEPA's required LayerNorm before calculating loss
                z_target_normed = F.layer_norm(z_target_future_step1, (D,))
                z_pred_normed = F.layer_norm(z_pred_step1, (D,))
                
                # 2. Use Cosine Similarity (1.0 - cos_sim) to focus on feature alignment
                # cos_sim = F.cosine_similarity(
                #     z_pred_normed.reshape(-1, D), 
                #     z_target_normed.reshape(-1, D), 
                #     dim=-1
                # )
                # loss_latent = 1.0 - cos_sim.mean()
                loss_latent = F.mse_loss(
                    z_pred_normed.reshape(-1, D), 
                    z_target_normed.reshape(-1, D)
                )
                
                # REBALANCED WEIGHTS:
                # With Cosine loss, the latent error will be strictly bounded between 0.0 and 2.0.
                # We can safely bump its weight to force the U-Net to pay attention to it.
                total_loss = 10.0 * loss_mse + 10.0 * loss_mean + 0.1 * loss_grad + 0.5 * loss_latent


                # # Scale up the pixel and gradient losses so the spatial decoder actually learns
                # total_loss = (loss_mse * 1000.0) + (0.05 * loss_grad * 1000.0) + (1.0 * loss_latent)

                
            if mixed_precision:
                scaler.scale(total_loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                total_loss.backward()
                optimizer.step()

            train_loss_meter.update(total_loss.item())
            train_mse_meter.update(loss_mse.item())
            train_mean_meter.update(loss_mean.item())
            train_latent_meter.update(loss_latent.item())

            if itr % 10 == 0:
                logger.info(f"Train [{epoch + 1}, {itr}] | Tot: {train_loss_meter.avg:.4f} | MSE: {train_mse_meter.avg:.4f} | Mean: {train_mean_meter.avg:.4f} | Latent: {train_latent_meter.avg:.4f}")

        # --- VALIDATION PHASE ---
        temporal_model.eval()
        spatial_decoder.eval()
        
        with torch.no_grad():
            for val_batch in val_loader:
                clips = val_batch[0][0].to(device, non_blocking=True)
                x_past = clips[:, :, :original_frames, :, :]   

                # Get 3 future frames
                x_target = clips[:, 0:1, original_frames:original_frames+1, :, :] 

                with torch.amp.autocast(device_type='cuda', dtype=dtype, enabled=mixed_precision):
                    z_outputs = encoder([x_past], gram_mode=False, training_mode=False)[0]
                    z_past = z_outputs[-1] if isinstance(z_outputs, list) else z_outputs
                    
                    h = x_past
                    for i in range(3): h = encoder.backbone.compressor[i](h)
                    skip_32 = h[:, :, -1, :, :] 
                    for i in range(3, 6): h = encoder.backbone.compressor[i](h)
                    skip_16 = h[:, :, -1, :, :] 
                    
                    num_temporal_tokens = original_frames // cfgs_data.get("tubelet_size", 2)
                    z_pred = temporal_model(z_past, num_temporal_tokens=num_temporal_tokens)
                    x_pred = spatial_decoder(z_pred, skip_16, skip_32)
                    # x_pred = spatial_decoder(z_pred)

                    # Calculates MSE across all 3 frames automatically
                    val_mse = F.mse_loss(x_pred, x_target)
                
                val_mse_meter.update(val_mse.item())

        logger.info(f"Epoch {epoch + 1} Summary | Train MSE: {train_mse_meter.avg:.5f} | Val MSE: {val_mse_meter.avg:.5f}")
        csv_logger.log(epoch + 1, train_loss_meter.avg, train_mse_meter.avg, train_mean_meter.avg, train_latent_meter.avg, val_mse_meter.avg)

        save_dict = {
            "temporal_model": temporal_model.state_dict(),
            "spatial_decoder": spatial_decoder.state_dict(),
            "epoch": epoch + 1,
            "train_mse": train_mse_meter.avg,
            "val_mse": val_mse_meter.avg,
        }
        torch.save(save_dict, os.path.join(folder, f"{cfgs_model.get('model_name')}_decoder_latest.pth.tar"))

        # --- FINAL VISUALIZATION ---
        logger.info("Generating final validation visualization...")
        vis_dir = "./visualization"
        os.makedirs(vis_dir, exist_ok=True)

        with torch.no_grad():
            for val_batch in val_loader:
                clips = val_batch[0][0].to(device, non_blocking=True)
                x_past = clips[:, :, :original_frames, :, :]   
                x_target = clips[:, 0:1, original_frames:original_frames+1, :, :] 
                
                # NEW: Explicit float32 cast to avoid visualization quantization
                with torch.amp.autocast(device_type='cuda', dtype=torch.float32):
                    z_outputs = encoder([x_past], gram_mode=False, training_mode=False)[0]
                    z_past = z_outputs[-1] if isinstance(z_outputs, list) else z_outputs
                    
                    h = x_past
                    for i in range(3): h = encoder.backbone.compressor[i](h)
                    skip_32 = h[:, :, -1, :, :] 
                    for i in range(3, 6): h = encoder.backbone.compressor[i](h)
                    skip_16 = h[:, :, -1, :, :] 
                    
                    num_temporal_tokens = original_frames // cfgs_data.get("tubelet_size", 2)
                    z_pred = temporal_model(z_past, num_temporal_tokens=num_temporal_tokens)
                    x_pred = spatial_decoder(z_pred, skip_16, skip_32)
                break

        x_target_np = x_target[:, 0, 0, :, :].float().cpu().numpy()
        x_pred_np = x_pred[:, 0, 0, :, :].float().cpu().numpy()
        num_samples = min(4, x_target_np.shape[0]) 
        fig, axes = plt.subplots(2, num_samples, figsize=(4 * num_samples, 8))
        fig.suptitle(f"{model_name.upper()}: Ground Truth vs. Predicted Validation Frame", fontsize=18)

        for i in range(num_samples):
            ax_gt = axes[0, i] if num_samples > 1 else axes[0]
            ax_pred = axes[1, i] if num_samples > 1 else axes[1]
            
            # Using specific ranges to verify the DC bias is actually gone
            vmin_gt = x_target_np[i].min()
            vmax_gt = x_target_np[i].max()
            
            ax_gt.imshow(x_target_np[i], cmap='viridis', vmin=vmin_gt, vmax=vmax_gt)
            ax_gt.set_title(f"Sample {i}: Ground Truth\n(Range: {vmin_gt:.2f} to {vmax_gt:.2f})")
            ax_gt.axis('off')
            
            vmin_pred = x_pred_np[i].min()
            vmax_pred = x_pred_np[i].max()
            
            ax_pred.imshow(x_pred_np[i], cmap='viridis', vmin=vmin_pred, vmax=vmax_pred)
            ax_pred.set_title(f"Sample {i}: Prediction\n(True Range: {vmin_pred:.2f} to {vmax_pred:.2f})")
            ax_pred.axis('off')
            
        plt.tight_layout()
        save_path = os.path.join(vis_dir, f"{model_name}_final_val_prediction_latent_mse-loss.png")
        plt.savefig(save_path, dpi=200, bbox_inches='tight')
        plt.close()
        logger.info(f"Final validation visualization saved to {save_path}")


def main_pi_unet(args):
    """A standalone training loop for the Physics-Informed U-Net."""
    args["folder"] = "./logs/decoder_run_PI"
    
    # Strictly 10 past frames + 2 future frames (to form 1 V-JEPA tubelet target)
    original_frames = 10 
    args["data"]["dataset_fpcs"] = [12]

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    folder = args.get("folder")
    os.makedirs(folder, exist_ok=True)
    
    cfgs_meta = args.get("meta")
    cfgs_model = args.get("model")
    cfgs_data = args.get("data")
    cfgs_opt = args.get("optimization")
    model_name = cfgs_model.get("model_name", "unet")

    dtype = torch.bfloat16 if cfgs_meta.get("dtype", "float32").lower() == "bfloat16" else torch.float32
    mixed_precision = dtype != torch.float32

    # --- 1. Load Encoder (Assumes `init_video_model` is imported) ---
    encoder, _ = init_video_model(
        uniform_power=cfgs_model.get("uniform_power", False),
        use_mask_tokens=False, num_mask_tokens=0, zero_init_mask_tokens=True,
        device=device, patch_size=cfgs_data.get("patch_size", 4),
        max_num_frames=original_frames, tubelet_size=cfgs_data.get("tubelet_size", 2),
        model_name=cfgs_model.get("model_name"), crop_size=cfgs_data.get("crop_size", 64),
        pred_depth=cfgs_model.get("pred_depth"), pred_num_heads=cfgs_model.get("pred_num_heads"),
        pred_embed_dim=cfgs_model.get("pred_embed_dim"), use_sdpa=cfgs_meta.get("use_sdpa", False),
        return_all_tokens=True, use_rope=cfgs_model.get("use_rope", True)
    )

    # Note: Update path if needed
    encoder.load_state_dict(torch.load(f"./logs/vjepa_pde_run1/{cfgs_model.get('model_name')}_latest.pth.tar", map_location=device)['target_encoder'])
    encoder.eval()
    for p in encoder.parameters(): p.requires_grad = False

    # --- 2. Initialize NEW PI Models ---
    embed_dim = 384 if cfgs_model.get("model_name") in ["vit_pde_small", "unet_small"] else 768
    temporal_model = TemporalLatentPredictor(embed_dim=embed_dim).to(device)
    spatial_decoder = PDESpatialDecoder(embed_dim=embed_dim, out_channels=1, padding_mode=cfgs_model.get('padding')).to(device)

    # --- Data Loaders & Optimizers (Assumes `make_pdedataset` is imported) ---

    transform = make_transforms(random_horizontal_flip=False, crop_size=cfgs_data.get("crop_size", 64))

    _, train_loader, _ = make_pdedataset(
        mat_file_path=cfgs_data.get("datasets")[0], batch_size=cfgs_data.get("batch_size"),
        t_in=args["data"]["dataset_fpcs"][0], num_clips=1, transform=transform, training=True, rank=0, world_size=1
    )

    _, val_loader, _ = make_pdedataset(
        mat_file_path=cfgs_data.get("datasets")[0], batch_size=cfgs_data.get("batch_size"),
        t_in=args["data"]["dataset_fpcs"][0], num_clips=1, transform=transform, training=False, rank=0, world_size=1
    )

    optimizer = torch.optim.AdamW(
        list(temporal_model.parameters()) + list(spatial_decoder.parameters()),
        lr=cfgs_opt.get("lr", 1e-4), weight_decay=cfgs_opt.get("weight_decay", 0.05)
    )
    scaler = torch.cuda.amp.GradScaler() if mixed_precision else None

    # --- 4. TRAINING & VALIDATION LOOP ---
    num_epochs = cfgs_opt.get("epochs", 50)
    for epoch in range(num_epochs):
        logger.info(f"--- PI Decoder Epoch {epoch + 1} ---")
        train_mse_meter = AverageMeter()
        val_mse_meter = AverageMeter()
        val_phys_meter = AverageMeter()

        # ==========================================
        # TRAINING PHASE
        # ==========================================
        temporal_model.train()
        spatial_decoder.train()

        for itr, batch in enumerate(train_loader):
            clips = batch[0][0].to(device, non_blocking=True)
            x_past = clips[:, :, :original_frames, :, :]   
            x_target = clips[:, 0:1, original_frames:original_frames+1, :, :] 
            
            optimizer.zero_grad()

            with torch.amp.autocast(device_type='cuda', dtype=dtype, enabled=mixed_precision):
                with torch.no_grad():
                    z_outputs = encoder([x_past], gram_mode=False, training_mode=False)[0]
                    z_past = z_outputs[-1] if isinstance(z_outputs, list) else z_outputs
                    
                    x_shifted = clips[:, :, 2:original_frames+2, :, :]
                    z_target_outputs = encoder([x_shifted], gram_mode=False, training_mode=False)[0]
                    z_target_full = z_target_outputs[-1] if isinstance(z_target_outputs, list) else z_target_outputs
                    
                    num_temporal_tokens = original_frames // cfgs_data.get("tubelet_size", 2)
                    N_spatial = z_target_full.shape[1] // num_temporal_tokens
                    z_target_future = z_target_full[:, -N_spatial:, :]
                    
                    h = x_past
                    for i in range(3): h = encoder.backbone.compressor[i](h)
                    skip_32 = h[:, :, -1, :, :] 
                    for i in range(3, 6): h = encoder.backbone.compressor[i](h)
                    skip_16 = h[:, :, -1, :, :] 

                z_pred = temporal_model(z_past, num_temporal_tokens=num_temporal_tokens)
                x_pred = spatial_decoder(z_pred, skip_16, skip_32)

                # LOSSES
                loss_mse = F.mse_loss(x_pred, x_target)
                
                B, D = z_pred.shape[0], z_pred.shape[-1]
                z_pred_normed = F.layer_norm(z_pred.reshape(-1, D), (D,))
                z_target_normed = F.layer_norm(z_target_future.reshape(-1, D), (D,))
                loss_latent = F.mse_loss(z_pred_normed, z_target_normed)

                loss_physics = calc_physics_conservation_loss(x_pred, x_target)
                
                loss_fourier = calc_high_freq_fourier_loss(x_pred, x_target)

                total_loss = (loss_mse * 5.0) + (1.0 * loss_latent) + (0.5 * loss_physics) + (loss_fourier * 10.0)

            if mixed_precision:
                scaler.scale(total_loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                total_loss.backward()
                optimizer.step()

            train_mse_meter.update(loss_mse.item())

            if itr % 20 == 0:
                logger.info(f"Train Ep {epoch+1} [{itr}] | MSE: {loss_mse.item():.5f} | Latent: {loss_latent.item():.5f} | Phys: {loss_physics.item():.5f} | Fourier: {loss_fourier.item():.5f}")

        # ==========================================
        # VALIDATION PHASE
        # ==========================================
        temporal_model.eval()
        spatial_decoder.eval()
        
        with torch.no_grad():
            for val_batch in val_loader:
                clips = val_batch[0][0].to(device, non_blocking=True)
                x_past = clips[:, :, :original_frames, :, :]   
                x_target = clips[:, 0:1, original_frames:original_frames+1, :, :] 

                with torch.amp.autocast(device_type='cuda', dtype=dtype, enabled=mixed_precision):
                    z_outputs = encoder([x_past], gram_mode=False, training_mode=False)[0]
                    z_past = z_outputs[-1] if isinstance(z_outputs, list) else z_outputs
                    
                    h = x_past
                    for i in range(3): h = encoder.backbone.compressor[i](h)
                    skip_32 = h[:, :, -1, :, :] 
                    for i in range(3, 6): h = encoder.backbone.compressor[i](h)
                    skip_16 = h[:, :, -1, :, :] 
                    
                    num_temporal_tokens = original_frames // cfgs_data.get("tubelet_size", 2)
                    z_pred = temporal_model(z_past, num_temporal_tokens=num_temporal_tokens)
                    x_pred = spatial_decoder(z_pred, skip_16, skip_32)

                    val_mse = F.mse_loss(x_pred, x_target)
                    val_phys = calc_physics_conservation_loss(x_pred, x_target)
                
                val_mse_meter.update(val_mse.item())
                val_phys_meter.update(val_phys.item())

        logger.info(f"Epoch {epoch + 1} Summary | Train MSE: {train_mse_meter.avg:.5f} | Val MSE: {val_mse_meter.avg:.5f} | Val Phys: {val_phys_meter.avg:.5f}")

        torch.save({
            "temporal_model": temporal_model.state_dict(),
            "spatial_decoder": spatial_decoder.state_dict(),
        }, os.path.join(folder, f"{model_name}_pi_decoder_latest.pth.tar"))

    # ==========================================
    # 5. FINAL VISUALIZATION
    # ==========================================
    logger.info("Generating final PI validation visualization...")
    vis_dir = "./visualization"
    os.makedirs(vis_dir, exist_ok=True)
    temporal_model.eval()
    spatial_decoder.eval()

    with torch.no_grad():
        for val_batch in val_loader:
            clips = val_batch[0][0].to(device, non_blocking=True)
            x_past = clips[:, :, :original_frames, :, :]   
            x_target = clips[:, 0:1, original_frames:original_frames+1, :, :] 
            
            with torch.amp.autocast(device_type='cuda', dtype=dtype, enabled=mixed_precision):
                z_outputs = encoder([x_past], gram_mode=False, training_mode=False)[0]
                z_past = z_outputs[-1] if isinstance(z_outputs, list) else z_outputs
                
                h = x_past
                for i in range(3): h = encoder.backbone.compressor[i](h)
                skip_32 = h[:, :, -1, :, :] 
                for i in range(3, 6): h = encoder.backbone.compressor[i](h)
                skip_16 = h[:, :, -1, :, :] 
                
                num_temporal_tokens = original_frames // cfgs_data.get("tubelet_size", 2)
                z_pred = temporal_model(z_past, num_temporal_tokens=num_temporal_tokens)
                x_pred = spatial_decoder(z_pred, skip_16, skip_32)
            break

    x_target_np = x_target[:, 0, 0, :, :].float().cpu().numpy()
    x_pred_np = x_pred[:, 0, 0, :, :].float().cpu().numpy()
    
    num_samples = min(4, x_target_np.shape[0]) 
    fig, axes = plt.subplots(2, num_samples, figsize=(4 * num_samples, 8))
    fig.suptitle(f"PI-JEPA End of Training: Ground Truth vs. Predicted ({model_name})", fontsize=18)

    for i in range(num_samples):
        ax_gt = axes[0, i] if num_samples > 1 else axes[0]
        ax_pred = axes[1, i] if num_samples > 1 else axes[1]
        vmin_gt, vmax_gt = x_target_np[i].min(), x_target_np[i].max()
        
        ax_gt.imshow(x_target_np[i], cmap='viridis', vmin=vmin_gt, vmax=vmax_gt)
        ax_gt.set_title(f"Sample {i}: Ground Truth\n(Range: {vmin_gt:.2f} to {vmax_gt:.2f})")
        ax_gt.axis('off')
        
        ax_pred.imshow(x_pred_np[i], cmap='viridis', vmin=vmin_gt, vmax=vmax_gt)
        ax_pred.set_title(f"Sample {i}: Prediction\n(True Range: {x_pred_np[i].min():.2f} to {x_pred_np[i].max():.2f})")
        ax_pred.axis('off')
        
    plt.tight_layout()
    save_path = os.path.join(vis_dir, f"{model_name}_pi_final_val_prediction.png")
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    logger.info(f"Final PI validation visualization saved to {save_path}")


def main_fno_based(args):
    """Training loop for the CNN-FNO Autoregressive Hybrid."""
    args["folder"] = "./logs/decoder_run_FNO_hybrid"
    
    # --- 1. SET DATALOADER TO 20 FRAMES ---
    original_frames = 10 
    future_frames = 10
    args["data"]["dataset_fpcs"] = [original_frames + future_frames]

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    folder = args.get("folder")
    vis_dir = os.path.join(folder, "visualizations")
    os.makedirs(folder, exist_ok=True)
    os.makedirs(vis_dir, exist_ok=True) 
    
    cfgs_meta = args.get("meta")
    cfgs_model = args.get("model")
    cfgs_data = args.get("data")
    cfgs_opt = args.get("optimization")
    model_name = cfgs_model.get("model_name", "unet")
    
    dtype = torch.bfloat16 if cfgs_meta.get("dtype", "float32").lower() == "bfloat16" else torch.float32
    mixed_precision = dtype != torch.float32

    # --- 2. LOAD FROZEN ENCODER ---
    encoder, _ = init_video_model(
        uniform_power=cfgs_model.get("uniform_power", False),
        use_mask_tokens=False, num_mask_tokens=0, zero_init_mask_tokens=True,
        device=device, patch_size=cfgs_data.get("patch_size", 4),
        max_num_frames=original_frames, tubelet_size=cfgs_data.get("tubelet_size", 2),
        model_name=cfgs_model.get("model_name"), crop_size=cfgs_data.get("crop_size", 64),
        pred_depth=cfgs_model.get("pred_depth"), pred_num_heads=cfgs_model.get("pred_num_heads"),
        pred_embed_dim=cfgs_model.get("pred_embed_dim"), use_sdpa=cfgs_meta.get("use_sdpa", False),
        return_all_tokens=True, use_rope=cfgs_model.get("use_rope", True)
    )
    
    encoder.load_state_dict(torch.load(f"./logs/vjepa_pde_run1/{model_name}_latest.pth.tar", map_location=device)['target_encoder'])
    encoder.eval()
    for p in encoder.parameters(): p.requires_grad = False

    # --- 3. INITIALIZE ARCHITECTURE ---
    embed_dim = 384 if model_name in ["vit_pde_small", "unet_small"] else 768
    temporal_model = TemporalLatentPredictor_10Step(embed_dim=embed_dim, future_steps=future_frames//2).to(device)
    spatial_decoder = LatentFNO2d(embed_dim=embed_dim, modes=12, width=32).to(device)
    
    criterion_mse = nn.MSELoss().to(device)

    # --- 4. DATALOADERS ---
    transform = make_transforms(random_horizontal_flip=False, crop_size=cfgs_data.get("crop_size", 64))
    _, train_loader, _ = make_pdedataset(
        mat_file_path=cfgs_data.get("datasets")[0], batch_size=cfgs_data.get("batch_size"),
        t_in=args["data"]["dataset_fpcs"][0], num_clips=1, transform=transform, training=True, rank=0, world_size=1
    )
    _, val_loader, _ = make_pdedataset(
        mat_file_path=cfgs_data.get("datasets")[0], batch_size=cfgs_data.get("batch_size"),
        t_in=args["data"]["dataset_fpcs"][0], num_clips=1, transform=transform, training=False, rank=0, world_size=1
    )
    
    # --- 5. FIT GAUSSIAN NORMALIZER ---
    logger.info("Fitting Gaussian Normalizer on first batch...")
    for batch in train_loader:
        init_clips = batch[0][0]
        x_target_init = init_clips[:, 0:1, original_frames:original_frames+future_frames, :, :] 
        normalizer = GaussianNormalizer(x_target_init)
        normalizer.cuda()
        break

    optimizer = torch.optim.AdamW(
        list(temporal_model.parameters()) + list(spatial_decoder.parameters()),
        lr=cfgs_opt.get("lr", 1e-4), weight_decay=cfgs_opt.get("weight_decay", 0.05)
    )
    scaler = torch.cuda.amp.GradScaler() if mixed_precision else None

    # --- 6. TRAINING LOOP ---
    num_epochs = cfgs_opt.get("epochs", 50)
    for epoch in range(num_epochs):
        logger.info(f"--- Epoch {epoch + 1}/{num_epochs} ---")
        
        # Train Meters
        train_mse_meter, train_latent_meter = AverageMeter(), AverageMeter()
        temporal_model.train()
        spatial_decoder.train()

        for itr, batch in enumerate(train_loader):
            clips = batch[0][0].to(device, non_blocking=True)
            x_past = clips[:, :, :original_frames, :, :]   
            x_target_pixels = clips[:, 0:1, original_frames:original_frames+future_frames, :, :] 
            x_last_frame = x_past[:, 0:1, -1, :, :] 
            
            optimizer.zero_grad()

            with torch.amp.autocast(device_type='cuda', dtype=dtype, enabled=mixed_precision):
                # 1. Extract Latents
                with torch.no_grad():
                    z_outputs = encoder([x_past], gram_mode=False, training_mode=False)[0]
                    z_past = z_outputs[-1] if isinstance(z_outputs, list) else z_outputs
                    
                    x_future = clips[:, :, original_frames:original_frames+future_frames, :, :]
                    z_target_outputs = encoder([x_future], gram_mode=False, training_mode=False)[0]
                    z_target_latents = z_target_outputs[-1] if isinstance(z_target_outputs, list) else z_target_outputs
                    num_temporal_tokens = original_frames // cfgs_data.get("tubelet_size", 2)

                # 2. Predict Future Latents
                z_pred = temporal_model(z_past, num_temporal_tokens=num_temporal_tokens)
                
                # 3. Temporal Interpolation
                B, T_latent, N, D = z_pred.shape
                z_pred_3d = z_pred.permute(0, 2, 3, 1).reshape(B * N, D, T_latent)
                z_pred_interp = F.interpolate(z_pred_3d, size=future_frames, mode='linear', align_corners=False)
                z_pred_10_steps = z_pred_interp.reshape(B, N, D, future_frames).permute(0, 3, 1, 2)

                # Optional: Latent Noise Injection (Helps autoregressive stability)
                latent_std = torch.std(z_pred_10_steps).detach()
                z_pred_10_steps = z_pred_10_steps + (torch.randn_like(z_pred_10_steps) * latent_std * 0.05)

                # 4. Autoregressive Rollout
                # x_preds = []
                # x_curr = normalizer.encode(x_last_frame)
                
                # for t in range(future_frames):
                #     z_t = z_pred_10_steps[:, t, :, :] 
                #     x_next = spatial_decoder(z_t, x_curr)
                #     x_preds.append(x_next)
                #     x_curr = x_next 
                
                # x_pred_stack = torch.stack(x_preds, dim=2) 
                
                # # 5. Losses
                # x_target_normed = normalizer.encode(x_target_pixels)
                # loss_mse = criterion_mse(x_pred_stack, x_target_normed)
                
                # cos_sim = F.cosine_similarity(z_pred.reshape(-1, D), z_target_latents.reshape(-1, D), dim=-1)
                # loss_latent = 1.0 - cos_sim.mean()

                # total_loss = loss_mse + (2.0 * loss_latent) 

                # ==========================================

                # --- AUTOREGRESSIVE ROLLOUT ---
                x_preds = []
                x_curr = x_last_frame # No normalizer needed, use raw pixels
                
                for t in range(future_frames):
                    z_t = z_pred_10_steps[:, t, :, :] 
                    x_next = spatial_decoder(z_t, x_curr)
                    x_preds.append(x_next)
                    x_curr = x_next 
                
                x_pred_stack = torch.stack(x_preds, dim=2) 
                
                # ==========================================
                # 5. LOSSES
                # ==========================================
                # 1. Pixel Loss (Direct MSE on raw values)
                loss_mse = criterion_mse(x_pred_stack, x_target_pixels)
                
                # 2. Latent Loss (MSE between the Global Means)
                # Average across Temporal (dim=1) and Spatial (dim=2) tokens
                z_pred_mean = z_pred.mean(dim=(1, 2)) 
                z_target_mean = z_target_latents.mean(dim=(1, 2))
                
                loss_latent = F.mse_loss(z_pred_mean, z_target_mean)

                # Combine losses (You may need to tune the 2.0 multiplier)
                total_loss = loss_mse + (2.0 * loss_latent)
                # ==========================================
                
            # Backprop
            if mixed_precision:
                scaler.scale(total_loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                total_loss.backward()
                optimizer.step()

            train_mse_meter.update(loss_mse.item())
            train_latent_meter.update(loss_latent.item())

        logger.info(f"Train Ep {epoch+1} | MSE: {train_mse_meter.avg:.5f} | Latent: {train_latent_meter.avg:.5f}")

        # ==========================================
        # 7. VALIDATION LOOP
        # ==========================================
        val_mse_meter, val_latent_meter = AverageMeter(), AverageMeter()
        temporal_model.eval()
        spatial_decoder.eval()

        with torch.no_grad():
            for val_batch in val_loader:
                clips = val_batch[0][0].to(device, non_blocking=True)
                x_past = clips[:, :, :original_frames, :, :]   
                x_target_pixels = clips[:, 0:1, original_frames:original_frames+future_frames, :, :] 
                x_last_frame = x_past[:, 0:1, -1, :, :]
                
                with torch.amp.autocast(device_type='cuda', dtype=dtype, enabled=mixed_precision):
                    z_outputs = encoder([x_past], gram_mode=False, training_mode=False)[0]
                    z_past = z_outputs[-1] if isinstance(z_outputs, list) else z_outputs
                    
                    x_future = clips[:, :, original_frames:original_frames+future_frames, :, :]
                    z_target_outputs = encoder([x_future], gram_mode=False, training_mode=False)[0]
                    z_target_latents = z_target_outputs[-1] if isinstance(z_target_outputs, list) else z_target_outputs
                    num_temporal_tokens = original_frames // cfgs_data.get("tubelet_size", 2)
                    
                    z_pred = temporal_model(z_past, num_temporal_tokens=num_temporal_tokens)
                    
                    B, T_latent, N, D = z_pred.shape
                    z_pred_3d = z_pred.permute(0, 2, 3, 1).reshape(B * N, D, T_latent)
                    z_pred_interp = F.interpolate(z_pred_3d, size=future_frames, mode='linear', align_corners=False)
                    z_pred_10_steps = z_pred_interp.reshape(B, N, D, future_frames).permute(0, 3, 1, 2)

                    x_preds = []
                    x_curr = normalizer.encode(x_last_frame)
                    
                    for t in range(future_frames):
                        z_t = z_pred_10_steps[:, t, :, :]
                        x_next = spatial_decoder(z_t, x_curr)
                        x_preds.append(x_next)
                        x_curr = x_next
                    
                    x_pred_stack = torch.stack(x_preds, dim=2) 
                    
                    x_target_normed = normalizer.encode(x_target_pixels)
                    loss_mse = criterion_mse(x_pred_stack, x_target_normed)
                    cos_sim = F.cosine_similarity(z_pred.reshape(-1, D), z_target_latents.reshape(-1, D), dim=-1)
                    loss_latent = 1.0 - cos_sim.mean()
                    
                val_mse_meter.update(loss_mse.item())
                val_latent_meter.update(loss_latent.item())

        logger.info(f"Val   Ep {epoch+1} | MSE: {val_mse_meter.avg:.5f} | Latent: {val_latent_meter.avg:.5f}")

        # Save Checkpoint
        torch.save({
            "temporal_model": temporal_model.state_dict(),
            "spatial_decoder": spatial_decoder.state_dict(),
        }, os.path.join(folder, f"{model_name}_fno_decoder_latest.pth.tar"))

        # ==========================================
        # 8. VISUALIZATION (Every 10 Epochs)
        # ==========================================
        if (epoch + 1) % 10 == 0:
            logger.info(f"Generating validation visualization for Epoch {epoch + 1}...")
            
            # Decode the last validation batch for physical plotting
            x_pred_decoded = normalizer.decode(x_pred_stack)
            x_target_np = x_target_pixels[:, 0, :, :, :].float().cpu().numpy()
            x_pred_np = x_pred_decoded[:, 0, :, :, :].float().cpu().numpy()
            
            sample_idx = 0 
            steps_to_plot = [0, 4, 9] 
            
            fig, axes = plt.subplots(2, len(steps_to_plot), figsize=(12, 8))
            fig.suptitle(f"Epoch {epoch + 1} | CNN-FNO Rollout", fontsize=16)

            for j, step_idx in enumerate(steps_to_plot):
                ax_gt = axes[0, j]
                ax_pred = axes[1, j]
                
                vmin = x_target_np[sample_idx, step_idx].min()
                vmax = x_target_np[sample_idx, step_idx].max()
                
                ax_gt.imshow(x_target_np[sample_idx, step_idx], cmap='viridis', vmin=vmin, vmax=vmax)
                ax_gt.set_title(f"Ground Truth: t+{step_idx + 1}")
                ax_gt.axis('off')
                
                ax_pred.imshow(x_pred_np[sample_idx, step_idx], cmap='viridis', vmin=vmin, vmax=vmax)
                ax_pred.set_title(f"Prediction: t+{step_idx + 1}")
                ax_pred.axis('off')
                
            plt.tight_layout()
            save_path = os.path.join(vis_dir, f"epoch_{epoch + 1:03d}_val_rollout.png")
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
            logger.info(f"Saved visualization to {save_path}")


if __name__ == "__main__":
    import yaml
    with open("/home/luutunghai@gmail.com/projects/physics_informed_ML/vjepa2/configs/train_2_1/vitb16/train_pde_64px.yaml", "r") as y_file:
        params = yaml.load(y_file, Loader=yaml.FullLoader)
    # main(args=params)
    # main_unet(args=params)
    # main_pi_unet(args=params)
    main_fno_based(args=params)