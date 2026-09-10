import torch
import torch.nn as nn
import torch.nn.functional as F
 
 
class GaussianParamHead(nn.Module):
    def __init__(self, in_channels, hidden_dim = 64):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)         
        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_channels, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 5),                # 5 个高斯参数
        )
 
    def forward(self, x: torch.Tensor):
        out = self.mlp(self.pool(x))                 # (B, 5)
        mu_x    = torch.sigmoid(out[:, 0])           # 中心 x ∈ (0,1)
        mu_y    = torch.sigmoid(out[:, 1])           # 中心 y ∈ (0,1)
        sigma_x = F.softplus(out[:, 2]) + 1e-4      # σ_x  > 0
        sigma_y = F.softplus(out[:, 3]) + 1e-4      # σ_y  > 0
        rho     = torch.tanh(out[:, 4]) * 0.99      # ρ ∈ (-0.99, 0.99)
        return mu_x, mu_y, sigma_x, sigma_y, rho
 
 
def build_gaussian_map(
    H: int,
    W: int,
    mu_x: torch.Tensor,
    mu_y: torch.Tensor,
    sigma_x: torch.Tensor,
    sigma_y: torch.Tensor,
    rho: torch.Tensor,
) -> torch.Tensor:
   
    B = mu_x.shape[0]
    device = mu_x.device
 
    ys = torch.linspace(0, 1, H, device=device)     # (H,)
    xs = torch.linspace(0, 1, W, device=device)     # (W,)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')  # (H, W)
 
    grid_x = grid_x.unsqueeze(0).expand(B, -1, -1)
    grid_y = grid_y.unsqueeze(0).expand(B, -1, -1)
 
    dx = (grid_x - mu_x.view(B, 1, 1)) / sigma_x.view(B, 1, 1)
    dy = (grid_y - mu_y.view(B, 1, 1)) / sigma_y.view(B, 1, 1)
 
    rho2   = rho.view(B, 1, 1) ** 2
    factor = 1.0 - rho2
    Q      = dx**2 + dy**2 - 2 * rho.view(B, 1, 1) * dx * dy
    G      = torch.exp(-Q / (2 * factor + 1e-8))    # (B, H, W)
 
    return G.unsqueeze(1)                            # (B, 1, H, W)

 
class GaussianSkipConnect(nn.Module):
    def __init__(self, enc_channels, dec_channels, out_channels, hidden_dim = 64):
        super().__init__()
 
        self.param_head = GaussianParamHead(dec_channels, hidden_dim)
 
        self.fusion = nn.Sequential(
            nn.Conv2d(enc_channels + dec_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

        self.fusion1 = nn.Sequential(
                    nn.Conv2d(out_channels, out_channels, 1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                )
        self.conv1 = nn.Sequential(
                    nn.Conv2d(enc_channels, out_channels, 1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                )
        self.conv2 = nn.Sequential(
                    nn.Conv2d(out_channels, out_channels, 1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                )
 
    def forward( self, F_enc, F_dec):
        
        B, _, H, W = F_enc.shape
 
        mu_x, mu_y, sigma_x, sigma_y, rho = self.param_head(F_dec)
 
        G = build_gaussian_map(H, W, mu_x, mu_y, sigma_x, sigma_y, rho)

        featuremap_to_heatmap(F_dec, save_path="view/view/output/F_dec.jpg")

        featuremap_to_heatmap(G, save_path="view/view/output/feature_heatmap.jpg")
        
        F_enc_w = F_enc * G          
        F_cat  = self.conv1(F_enc_w) + self.conv2(F_dec) 
        
        F_out  = self.fusion1(F_cat)                  # (B, out_channels, H, W)

        featuremap_to_heatmap(F_out, save_path="view/view/output/out.jpg")
        return F_out


import matplotlib.pyplot as plt
import numpy as np 
def featuremap_to_heatmap(feature,
                          save_path="feature_heatmap.jpg",
                          mode="mean"):

    # Convert tensor to numpy
    if isinstance(feature, torch.Tensor):
        feature = feature.detach().cpu().numpy()

    # Remove batch dimension
    if feature.ndim == 4:
        feature = feature[0]

    # Feature shape: C,H,W
    if mode == "mean":
        heatmap = np.mean(feature, axis=0)

    elif mode == "sum":
        heatmap = np.sum(np.abs(feature), axis=0)

    elif mode == "max":
        heatmap = np.max(feature, axis=0)

    else:
        raise ValueError("Unknown mode")

    # Normalize to [0,1]
    heatmap = heatmap - heatmap.min()
    heatmap = heatmap / (heatmap.max() + 1e-8)


    # Save heatmap
    plt.figure(figsize=(6, 6))

    plt.imshow(
        heatmap,
        cmap="jet",
        interpolation="bilinear"
    )

    plt.axis("off")

    plt.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight",
        pad_inches=0
    )

    plt.close()

    return heatmap