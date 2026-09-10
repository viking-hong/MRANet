import torch
import torch.nn as nn
import torch.nn.functional as F
import math
 
 
class LinearImplicitUpsampling(nn.Module):
    def __init__(
        self,
        in_channels: int,
        scale_factor: int = 2,
        temperature: float = 1.0,
        blend_radius: int = 1,
    ):
        super().__init__()
        self.C = in_channels
        self.s = scale_factor
        self.tau = temperature
        self.r = blend_radius
 
        self.slope_head = nn.Sequential(
            nn.Conv2d(in_channels, in_channels * 2, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(min(32, in_channels), in_channels * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels * 2, in_channels * 2, kernel_size=1, bias=True),
        )
 
        self.base_head = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(min(32, in_channels), in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=True),
        )
 
        nn.init.zeros_(self.slope_head[-1].weight)
        nn.init.zeros_(self.slope_head[-1].bias)
        nn.init.zeros_(self.base_head[-1].weight)
        nn.init.zeros_(self.base_head[-1].bias)
 
    def _make_subpixel_coords(self, H: int, W: int, device: torch.device):
        s = self.s
        sH, sW = H * s, W * s
 
        ys = (torch.arange(sH, device=device).float() + 0.5) / s - 0.5  # (sH,)
        xs = (torch.arange(sW, device=device).float() + 0.5) / s - 0.5  # (sW,)
 
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')  # (sH, sW)
 
        anchor_i = grid_y.long().clamp(0, H - 1)  # (sH, sW)
        anchor_j = grid_x.long().clamp(0, W - 1)  # (sW, sW)
 
        delta_y = (grid_y - anchor_i.float()).unsqueeze(0).unsqueeze(0)  # (1,1,sH,sW)
        delta_x = (grid_x - anchor_j.float()).unsqueeze(0).unsqueeze(0)  # (1,1,sH,sW)
 
        return delta_x, delta_y, anchor_i, anchor_j
 
    def _gather_anchor(self, feat, anchor_i, anchor_j):
        B, C, H, W = feat.shape
        sH, sW = anchor_i.shape
 
        flat_idx = anchor_i * W + anchor_j          # (sH, sW)
        flat_idx = flat_idx.view(-1)                # (sH*sW,)
 
        feat_flat = feat.view(B, C, H * W)          # (B, C, H*W)
        gathered  = feat_flat[:, :, flat_idx]       # (B, C, sH*sW)
        return gathered.view(B, C, sH, sW)          # (B, C, sH, sW)
 
    def forward(self, x):
        B, C, H, W = x.shape
        s = self.s
        sH, sW = H * s, W * s
 
        slopes = self.slope_head(x)   # (B, 2C, H, W)
        A_x = slopes[:, :C, :, :]     # (B, C,  H, W) — Δx 方向斜率
        A_y = slopes[:, C:, :, :]     # (B, C,  H, W) — Δy 方向斜率
        b   = self.base_head(x)       # (B, C,  H, W)
 
        delta_x, delta_y, anchor_i, anchor_j = self._make_subpixel_coords(H, W, x.device)
 
        if self.r == 0:
            A_x_hr = self._gather_anchor(A_x, anchor_i, anchor_j)  # (B,C,sH,sW)
            A_y_hr = self._gather_anchor(A_y, anchor_i, anchor_j)
            b_hr   = self._gather_anchor(b,   anchor_i, anchor_j)
            F_out  = A_x_hr * delta_x + A_y_hr * delta_y + b_hr
 
        else:
            r = self.r
            weighted_sum = torch.zeros(B, C, sH, sW, device=x.device)
            weight_total = torch.zeros(1, 1, sH, sW, device=x.device)
 
            for di in range(-r, r + 1):
                for dj in range(-r, r + 1):
                    nb_i = (anchor_i + di).clamp(0, H - 1)
                    nb_j = (anchor_j + dj).clamp(0, W - 1)
 
                    nb_delta_y = (delta_y - di / s)   # (1,1,sH,sW)
                    nb_delta_x = (delta_x - dj / s)
 
                    dist2 = nb_delta_x ** 2 + nb_delta_y ** 2
                    w = torch.exp(-dist2 / (self.tau + 1e-8))  # (1,1,sH,sW)
 
                    Ax_nb = self._gather_anchor(A_x, nb_i, nb_j)
                    Ay_nb = self._gather_anchor(A_y, nb_i, nb_j)
                    b_nb  = self._gather_anchor(b,   nb_i, nb_j)
 
                    F_nb = Ax_nb * nb_delta_x + Ay_nb * nb_delta_y + b_nb
                    weighted_sum += w * F_nb
                    weight_total += w
 
            F_out = weighted_sum / (weight_total + 1e-8)
 
        return F_out
 
 
class LIUBlock(nn.Module):
    def __init__(self, in_channels = 64, scale_factor = 2, temperature = 1.0, blend_radius = 1, eps=1e-8):
        super().__init__()
        self.s = scale_factor
        self.liu = LinearImplicitUpsampling(
            in_channels, scale_factor, temperature, blend_radius
        )
        self.alpha = nn.Parameter(torch.zeros(1))

        self.eps = eps
        self.weights = nn.Parameter(torch.ones(2, dtype=torch.float32), requires_grad=True)
 
    def forward(self, x):
        F_bilinear = F.interpolate(x, scale_factor=self.s, mode='bilinear', align_corners=False)
        F_liu      = self.liu(x)

        weights = nn.ReLU()(self.weights)
        fuse_weights = weights / (torch.sum(weights, dim=0) + self.eps)
        x = fuse_weights[0] * F_bilinear + fuse_weights[1] * F_liu
        
        return x
 
