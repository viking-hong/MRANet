import torch
import torch.nn as nn
from timm.layers.helpers import to_2tuple
 
 
class StarReLU(nn.Module):
    """
    StarReLU: s * relu(x) ** 2 + b
    """
    def __init__(self, scale_value=1.0, bias_value=0.0,
                 scale_learnable=True, bias_learnable=True,
                 mode=None, inplace=False):
        super().__init__()
        self.inplace = inplace
        self.relu = nn.ReLU(inplace=inplace)
        self.scale = nn.Parameter(scale_value * torch.ones(1),
                                  requires_grad=scale_learnable)
        self.bias = nn.Parameter(bias_value * torch.ones(1),
                                 requires_grad=bias_learnable)
 
    def forward(self, x):
        return self.scale * self.relu(x) ** 2 + self.bias
 
 
class Mlp(nn.Module):
    def __init__(self, dim, mlp_ratio=4, out_features=None, act_layer=StarReLU, drop=0.,
                 bias=False, **kwargs):
        super().__init__()
        in_features = dim
        out_features = out_features or in_features
        hidden_features = int(mlp_ratio * in_features)
        drop_probs = to_2tuple(drop)
 
        self.fc1 = nn.Linear(in_features, hidden_features, bias=bias)
        self.act = act_layer()
        self.drop1 = nn.Dropout(drop_probs[0])
        self.fc2 = nn.Linear(hidden_features, out_features, bias=bias)
        self.drop2 = nn.Dropout(drop_probs[1])
 
    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.fc2(x)
        x = self.drop2(x)
        return x
 
 
def resize_complex_weight(origin_weight, new_h, new_w):
    h, w, num_heads = origin_weight.shape[0:3]
    origin_weight = origin_weight.reshape(1, h, w, num_heads * 2).permute(0, 3, 1, 2)
    new_weight = torch.nn.functional.interpolate(
        origin_weight,
        size=(new_h, new_w),
        mode='bicubic',
        align_corners=True
    ).permute(0, 2, 3, 1).reshape(new_h, new_w, num_heads, 2)
    return new_weight
 
 
class PyramidDynamicFilter(nn.Module):
    def __init__(self, dim, expansion_ratio=2, reweight_expansion_ratio=.25,
                 act1_layer=StarReLU, act2_layer=nn.Identity,
                 bias=False, num_filters=4, size=14, weight_resize=True,
                 pyramid_sizes=None,        
                 **kwargs):
        super().__init__()
 
        if pyramid_sizes is None:
            pyramid_sizes = [7, 14, 28]
        self.pyramid_sizes = pyramid_sizes
        self.num_scales = len(pyramid_sizes)
 
        self.num_filters = num_filters
        self.dim = dim
        self.med_channels = int(expansion_ratio * dim)
        self.weight_resize = weight_resize
 
        self.pwconv1 = nn.Linear(dim, self.med_channels, bias=bias)
        self.act1 = act1_layer()
        self.act2 = act2_layer()
        self.pwconv2 = nn.Linear(self.med_channels, dim, bias=bias)
 
        self.complex_weights_list = nn.ParameterList()
        for s in pyramid_sizes:
            filter_size = s // 2 + 1
            w = nn.Parameter(
                torch.randn(s, filter_size, num_filters, 2,
                            dtype=torch.float32) * 0.02
            )
            self.complex_weights_list.append(w)
 
        self.reweight = Mlp(
            dim,
            reweight_expansion_ratio,
            self.num_scales * num_filters * self.med_channels  
        )

        self.scale_fusion = nn.Parameter(
            torch.ones(self.num_scales) / self.num_scales
        )
 
    def _apply_scale_filter(self, x_fft, complex_weights, routeing_scale):
        H_f, W_f = x_fft.shape[1], x_fft.shape[2]
 
        if self.weight_resize:
            cw = resize_complex_weight(complex_weights, H_f, W_f)
            cw = torch.view_as_complex(cw.contiguous())   # [H_f, W_f, num_filters]
        else:
            cw = torch.view_as_complex(complex_weights)
 
        weight = torch.einsum('bfc,hwf->bhwc', routeing_scale, cw)
        weight = weight.view(-1, H_f, W_f, self.med_channels)
        return x_fft * weight
 
    # ------------------------------------------------------------------
    def forward(self, x):
        x = x.permute(0, 2, 3, 1)          # [B, H, W, C]
        B, H, W, _ = x.shape
 
        routeing_all = (
            self.reweight(x.mean(dim=(1, 2)))
            .view(B, self.num_scales, self.num_filters, -1)
            .softmax(dim=2)                 
            .to(torch.complex64)
        )
 
        x = self.pwconv1(x)
        x = self.act1(x)
        x = x.to(torch.float32)
 
        x_fft = torch.fft.rfft2(x, dim=(1, 2), norm='ortho')
 
        scale_weights = self.scale_fusion.softmax(dim=0)  # 归一化，[num_scales]
 
        fused = torch.zeros_like(x_fft)
        for i, cw_param in enumerate(self.complex_weights_list):
            routeing_i = routeing_all[:, i, :, :]          
            filtered_i = self._apply_scale_filter(x_fft, cw_param, routeing_i)
            fused = fused + scale_weights[i] * filtered_i
 
        x = torch.fft.irfft2(fused, s=(H, W), dim=(1, 2), norm='ortho')
 
        x = self.act2(x)
        x = self.pwconv2(x)
        return x.permute(0, 3, 1, 2)       # [B, C, H, W]