import torch
import torch.nn as nn
import torch.nn.functional as F

class PDESpatialDecoder(nn.Module):
    def __init__(self, embed_dim=384, out_channels=1):
        super().__init__()
        
        # Input shape from V-JEPA: [Batch*Time, Embed_Dim, 16, 16]
        
        # Stage 1: Upsample 16x16 -> 32x32
        self.up1 = nn.ConvTranspose2d(
            in_channels=embed_dim, 
            out_channels=128, 
            kernel_size=2, 
            stride=2
        )
        self.conv1 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.GELU(),
            nn.BatchNorm2d(128)
        )
        
        # Stage 2: Upsample 32x32 -> 64x64
        self.up2 = nn.ConvTranspose2d(
            in_channels=128, 
            out_channels=64, 
            kernel_size=2, 
            stride=2
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.GELU(),
            nn.BatchNorm2d(64)
        )
        
        # Final Projection to 1-channel Physics Grid
        self.head = nn.Conv2d(64, out_channels, kernel_size=3, padding=1)

    def forward(self, z):
        # z expected shape from ViT: [B, T, Num_Patches, Embed_Dim] 
        # Example: [Batch, 10, 256, 384]
        
        B, T, N, D = z.shape
        grid_size = int(N ** 0.5) # For 256 patches, this is 16
        
        # Reshape for Convolution: [B*T, 384, 16, 16]
        z = z.view(B * T, grid_size, grid_size, D).permute(0, 3, 1, 2)
        
        # Upsample
        x = self.conv1(self.up1(z)) # -> [B*T, 128, 32, 32]
        x = self.conv2(self.up2(x)) # -> [B*T, 64, 64, 64]
        
        # Final physics output
        x = self.head(x)            # -> [B*T, 1, 64, 64]
        
        # Reshape back to Video format: [B, T, 1, 64, 64]
        x = x.view(B, T, 1, x.shape[-2], x.shape[-1])
        return x


class TemporalLatentPredictor(nn.Module):
    def __init__(self, embed_dim=384, num_layers=4, num_heads=6):
        super().__init__()
        # A lightweight Causal Transformer to predict the next timestep
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, 
            nhead=num_heads, 
            dim_feedforward=embed_dim * 4,
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
    def forward(self, z_past):
        # z_past shape: [B, T, Patches, Dim] -> [B, 10, 256, 384]
        B, T, N, D = z_past.shape
        
        # We treat the sequence as T steps. We must average or flatten the spatial patches 
        # to process time, OR process each patch's timeline independently.
        # For simplicity, let's reshape to treat (B * N) as the batch dimension,
        # predicting the future of each spatial patch independently.
        
        z_reshaped = z_past.permute(0, 2, 1, 3).reshape(B * N, T, D)
        
        # Causal mask so step t can only see t, t-1, t-2...
        causal_mask = nn.Transformer.generate_square_subsequent_mask(T).to(z_past.device)
        
        # Predict futures
        z_future = self.transformer(z_reshaped, mask=causal_mask)
        
        # The last token in the sequence represents the prediction for T+1
        z_next = z_future[:, -1, :].reshape(B, 1, N, D)
        
        return z_next # Shape: [B, 1, 256, 384]