import torch
from torch import nn as nn
from einops import rearrange
import math
import torch.nn.functional as F


def btchw_to_bcthw(x):
    return rearrange(x, 'b t c h w -> b c t h w')


def bcthw_to_btchw(x):
    return rearrange(x, 'b c t h w -> b t c h w')


def flat4d_to_btchw(x, b, t):
    return rearrange(x, '(b t) c h w -> b t c h w', b=b, t=t)


def flat4d_to_bcthw(x, b, t):
    return rearrange(x, '(b t) c h w -> b c t h w', b=b, t=t)


def btchw_to_flat4d(x):
    return rearrange(x, 'b t c h w -> (b t) c h w')


def bcthw_to_flat4d(x):
    return rearrange(x, 'b c t h w -> (b t) c h w')


# =========================
# Lightweight Basic Blocks
# =========================

class DownsampleLite(nn.Module):
    """H, W -> H/2, W/2 ; C -> 2C"""
    def __init__(self, n_feat):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(n_feat, n_feat, kernel_size=3, stride=2, padding=1, groups=n_feat, bias=False),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Conv2d(n_feat, n_feat * 2, kernel_size=1, stride=1, padding=0, bias=True)
        )

    def forward(self, x):
        return self.body(x)


class UpsampleLite(nn.Module):
    """H, W -> 2H, 2W ; C -> C/2"""
    def __init__(self, n_feat):
        super().__init__()
        assert n_feat % 2 == 0, "n_feat must be divisible by 2"
        out_feat = n_feat // 2
        self.body = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(n_feat, out_feat, kernel_size=1, stride=1, padding=0, bias=False),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Conv2d(out_feat, out_feat, kernel_size=3, stride=1, padding=1, groups=out_feat, bias=False),
            nn.Conv2d(out_feat, out_feat, kernel_size=1, stride=1, padding=0, bias=True)
        )

    def forward(self, x):
        return self.body(x)


def _make_gn(num_channels, max_groups=8):
    groups = min(max_groups, num_channels)
    while num_channels % groups != 0 and groups > 1:
        groups -= 1
    return nn.GroupNorm(groups, num_channels)


class Conv3DLite(nn.Module):
    """
    Residual depthwise-separable 3D convolution block.

    Structure:
        shortcut
          |------------------------------|
          v                              |
      1x1x1 pw -> GN -> LeakyReLU        |
      3x3x3 dw -> GN -> LeakyReLU        + -> LeakyReLU
      1x1x1 pw -> GN --------------------|

    Args:
        in_channels: input channels
        out_channels: output channels
        expand_ratio: hidden expansion ratio
        gn_groups: max group number for GroupNorm
    """
    def __init__(self, in_channels, out_channels, expand_ratio=1.0, gn_groups=8):
        super().__init__()

        hidden_channels = max(out_channels, int(out_channels * expand_ratio))

        self.conv1 = nn.Conv3d(
            in_channels, hidden_channels,
            kernel_size=1, stride=1, padding=0, bias=False
        )
        self.norm1 = _make_gn(hidden_channels, gn_groups)
        self.act1 = nn.LeakyReLU(negative_slope=0.2, inplace=True)

        self.dwconv = nn.Conv3d(
            hidden_channels, hidden_channels,
            kernel_size=3, stride=1, padding=1,
            groups=hidden_channels, bias=False
        )
        self.norm2 = _make_gn(hidden_channels, gn_groups)
        self.act2 = nn.LeakyReLU(negative_slope=0.2, inplace=True)

        self.conv2 = nn.Conv3d(
            hidden_channels, out_channels,
            kernel_size=1, stride=1, padding=0, bias=False
        )
        self.norm3 = _make_gn(out_channels, gn_groups)

        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
                _make_gn(out_channels, gn_groups)
            )
        else:
            self.shortcut = nn.Identity()

        self.out_act = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        identity = self.shortcut(x)

        out = self.conv1(x)
        out = self.norm1(out)
        out = self.act1(out)

        out = self.dwconv(out)
        out = self.norm2(out)
        out = self.act2(out)

        out = self.conv2(out)
        out = self.norm3(out)

        out = out + identity
        out = self.out_act(out)
        return out


class LiteResBlock2D(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, groups=channels, bias=False),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1, stride=1, padding=0, bias=True)
        )

    def forward(self, x):
        return x + self.block(x)


class TemporalLiteBlock(nn.Module):
    """Lightweight temporal-spatial depthwise 3D conv block.

    This block now works directly on [B, C, T, H, W] tensors to avoid
    repeated format conversions inside stacked temporal blocks.
    """
    def __init__(self, channels):
        super().__init__()
        self.dw = nn.Conv3d(
            channels, channels,
            kernel_size=(3, 3, 3),
            stride=1, padding=1,
            groups=channels, bias=False
        )
        self.pw = nn.Conv3d(channels, channels, kernel_size=1, stride=1, padding=0, bias=True)
        self.act = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        # x: [b, c, t, h, w]
        y = self.pw(self.act(self.dw(x)))
        return x + y


class TemporalRefineLite(nn.Module):
    """Refine temporal features with a single external layout conversion.

    Input / output stay in [B, T, C, H, W] for compatibility, but internal
    stacked blocks run in [B, C, T, H, W].
    """
    def __init__(self, channels, num_blocks=1):
        super().__init__()
        self.num_blocks = num_blocks
        self.blocks = nn.Sequential(*[TemporalLiteBlock(channels) for _ in range(num_blocks)])

    def forward(self, x):
        if self.num_blocks == 0 or x.size(1) == 1:
            return x
        x_bcthw = btchw_to_bcthw(x)
        x_bcthw = self.blocks(x_bcthw)
        return bcthw_to_btchw(x_bcthw)


# =========================
# Lightweight Fusion Blocks
# =========================

class FrequencyDecompose(nn.Module):
    """
    Multi-scale frequency decomposition
    low  = sum_i w_i * blur_i(x)
    high = x - low

    特点：
    1. 多尺度平滑核（默认 3/5/7）
    2. 可学习尺度权重（softmax 归一化）
    3. 保持和原版一致的调用方式：low, high = self.decomp(x)

    输入:
        x: [B, C, H, W]
    输出:
        low:  [B, C, H, W]
        high: [B, C, H, W]
    """
    def __init__(
        self,
        kernel_sizes=(3, 5, 7),
        learnable=True,
        use_residual_high=True,
        eps=1e-6
    ):
        super().__init__()

        assert isinstance(kernel_sizes, (list, tuple)) and len(kernel_sizes) > 0
        assert all(k % 2 == 1 for k in kernel_sizes), "All kernel sizes must be odd."

        self.kernel_sizes = tuple(kernel_sizes)
        self.use_residual_high = use_residual_high
        self.eps = eps

        self.pads = nn.ModuleList([
            nn.ReflectionPad2d(k // 2) for k in self.kernel_sizes
        ])
        self.pools = nn.ModuleList([
            nn.AvgPool2d(kernel_size=k, stride=1) for k in self.kernel_sizes
        ])

        # 多尺度融合权重
        if learnable:
            self.scale_logits = nn.Parameter(torch.zeros(len(self.kernel_sizes)))
        else:
            self.register_buffer(
                "scale_logits",
                torch.zeros(len(self.kernel_sizes)),
                persistent=False
            )

    def forward(self, x):
        # 多尺度 low-frequency 候选
        low_list = []
        for pad, pool in zip(self.pads, self.pools):
            low_i = pool(pad(x))
            low_list.append(low_i)

        # [S, B, C, H, W]
        low_stack = torch.stack(low_list, dim=0)

        # softmax 权重融合
        weights = torch.softmax(self.scale_logits, dim=0)  # [S]
        weights = weights.view(-1, 1, 1, 1, 1)            # [S,1,1,1,1]

        low = (weights * low_stack).sum(dim=0)

        # 高频残差
        if self.use_residual_high:
            high = x - low
        else:
            high = x - low.detach()

        return low, high

class LowFreqTemporalPerturbation(nn.Module):
    """
    面向低频分支的时间扰动模块
    目标：
    1) 训练时对低频序列施加轻微时间扰动，提升鲁棒性
    2) 不引入首尾环绕伪周期
    3) 尽量保持低频基底稳定

    输入 / 输出:
        x: [B, T, C, H, W]
    """
    def __init__(
        self,
        channels,
        groups=4,
        max_shift=1,
        hidden_ratio=0.25,
        perturb_prob=0.7,
        use_symmetric=True,
        preserve_temporal_mean=True,
        apply_in_eval=False,
        init_mix=0.12,
    ):
        super().__init__()

        self.channels = channels
        self.groups = max(1, min(groups, channels))
        self.max_shift = max(1, max_shift)
        self.perturb_prob = perturb_prob
        self.use_symmetric = use_symmetric
        self.preserve_temporal_mean = preserve_temporal_mean
        self.apply_in_eval = apply_in_eval

        hidden = max(1, int(channels * hidden_ratio))

        # 根据低频序列的时间变化幅度生成 gate
        # 这里只沿时间建模，不主动强化空间细节
        self.temporal_gate = nn.Sequential(
            nn.Conv1d(channels, hidden, kernel_size=3, padding=1, bias=False),
            nn.GELU(),
            nn.Conv1d(hidden, channels, kernel_size=3, padding=1, bias=False),
            nn.Sigmoid()
        )

        # 全局扰动强度，初值较小
        init_mix = float(min(max(init_mix, 1e-4), 1 - 1e-4))
        self.global_scale = nn.Parameter(torch.logit(torch.tensor(init_mix)))

    @staticmethod
    def shift_with_pad(x, shift, direction="backward"):
        """
        非环绕时间偏移
        x: [B, T, C, H, W]
        """
        if shift <= 0:
            return x

        B, T, C, H, W = x.shape
        shift = min(shift, T - 1)

        if direction == "backward":
            # 向过去对齐：前面复制首帧
            pad = x[:, :1].expand(B, shift, C, H, W)
            return torch.cat([pad, x[:, :-shift]], dim=1)

        elif direction == "forward":
            # 向未来对齐：后面复制末帧
            pad = x[:, -1:].expand(B, shift, C, H, W)
            return torch.cat([x[:, shift:], pad], dim=1)

        else:
            raise ValueError(f"Unsupported direction: {direction}")

    def build_temporal_activity(self, x):
        """
        用低频分量的帧间变化生成时间活动图
        x: [B, T, C, H, W]
        return:
            gate: [B, T, C, 1, 1]
        """
        # 低频分支里更关心整体趋势，因此先做空间平均
        seq = x.mean(dim=(-1, -2))  # [B, T, C]

        # 双边差分，避免单向偏置
        activity = torch.zeros_like(seq)           # [B, T, C]
        delta = (seq[:, 1:] - seq[:, :-1]).abs()  # [B, T-1, C]

        activity[:, 1:] += delta
        activity[:, :-1] += delta
        activity = 0.5 * activity

        gate = self.temporal_gate(activity.transpose(1, 2))  # [B, C, T]
        gate = gate.transpose(1, 2).unsqueeze(-1).unsqueeze(-1)  # [B, T, C, 1, 1]
        return gate

    def forward(self, x):
        """
        x: [B, T, C, H, W]
        """
        B, T, C, H, W = x.shape

        if T <= 1:
            return x

        if (not self.training) and (not self.apply_in_eval):
            return x

        if self.training and self.perturb_prob < 1.0:
            if torch.rand(1, device=x.device) > self.perturb_prob:
                return x

        max_valid_shift = min(self.max_shift, T - 1)
        gate = self.build_temporal_activity(x)  # [B, T, C, 1, 1]

        # 用 torch.chunk 防止通道数不能整除 groups 的问题
        chunks = torch.chunk(x, self.groups, dim=2)
        perturbed_chunks = []

        for i, chunk in enumerate(chunks):
            if self.training:
                s = torch.randint(
                    low=1,
                    high=max_valid_shift + 1,
                    size=(1,),
                    device=x.device
                ).item()
            else:
                # 测试阶段若启用扰动，则使用确定性 shift
                s = (i % max_valid_shift) + 1

            x_prev = self.shift_with_pad(chunk, s, direction="backward")

            if self.use_symmetric:
                x_next = self.shift_with_pad(chunk, s, direction="forward")
                x_shift = 0.5 * (x_prev + x_next)
            else:
                x_shift = x_prev

            perturbed_chunks.append(x_shift)

        x_perturb = torch.cat(perturbed_chunks, dim=2)

        scale = torch.sigmoid(self.global_scale)
        out = x + scale * gate * (x_perturb - x)

        if self.preserve_temporal_mean:
            out = out - out.mean(dim=1, keepdim=True) + x.mean(dim=1, keepdim=True)

        return out

import torch
import torch.nn as nn


class EnhancedLocalSTConv(nn.Module):
    """
    轻量增强版 3D 时空局部建模模块
    目标：
    1. 保持参数量较低
    2. 增强低频分支里的空间建模能力
    3. 引入轻量多尺度空间感知

    设计：
    - 先做时间方向 depthwise 卷积
    - 再做两条空间分支：
        a) 局部空间卷积
        b) 膨胀空间卷积（扩大感受野）
    - 用 1x1x1 做融合
    - 残差连接增强稳定性
    """
    def __init__(self, channels, kt=3, kh=3, kw=3, dilation_spatial=2):
        super().__init__()

        # 1) 先做时间建模：只沿 T 方向卷积，参数很省
        self.temporal_dw = nn.Conv3d(
            channels,
            channels,
            kernel_size=(kt, 1, 1),
            stride=1,
            padding=(kt // 2, 0, 0),
            groups=channels,
            bias=False,
        )

        # 2) 空间局部分支：标准 depthwise 空间卷积
        self.spatial_dw_local = nn.Conv3d(
            channels,
            channels,
            kernel_size=(1, kh, kw),
            stride=1,
            padding=(0, kh // 2, kw // 2),
            groups=channels,
            bias=False,
        )

        # 3) 空间大感受野分支：dilated depthwise 空间卷积
        self.spatial_dw_dilated = nn.Conv3d(
            channels,
            channels,
            kernel_size=(1, kh, kw),
            stride=1,
            padding=(0, dilation_spatial * (kh // 2), dilation_spatial * (kw // 2)),
            dilation=(1, dilation_spatial, dilation_spatial),
            groups=channels,
            bias=False,
        )

        # 4) 轻量融合：先拼接，再用 1x1x1 降回 channels
        self.fuse = nn.Sequential(
            nn.Conv3d(channels * 2, channels, kernel_size=1, bias=False),
            nn.GELU(),
            nn.Conv3d(channels, channels, kernel_size=1, bias=True),
        )

        # 5) 轻量门控，增强有效特征
        hidden = max(channels // 8, 4)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Conv3d(channels, hidden, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv3d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.act = nn.GELU()

    def forward(self, x):
        identity = x

        # 时间建模
        x_t = self.temporal_dw(x)

        # 两个空间尺度
        x_local = self.spatial_dw_local(x_t)
        x_dilated = self.spatial_dw_dilated(x_t)

        # 多尺度融合
        x_ms = torch.cat([x_local, x_dilated], dim=1)
        out = self.fuse(x_ms)

        # 轻量门控
        out = out * self.gate(out)

        # 残差
        out = self.act(out + identity)
        return out


class EnhancedLowFreqTemporalModule(nn.Module):
    """
    性能优先版低频时空增强模块

    结构：
    1) 低频时间扰动分支：提升时序鲁棒性
    2) 轻量级局部 3D 时空分支：补充低频中残留的结构细节与缓慢演化
    3) 时序-通道门控 + 残差缩放：稳定训练，防止 3D 分支过度注入

    输入 / 输出:
        x: [B, T, C, H, W]
    """
    def __init__(
        self,
        channels,
        groups=4,
        max_shift=1,
        perturb_prob=0.7,
        perturb_init_mix=0.35,
        use_symmetric=True,
        preserve_temporal_mean=True,
        apply_in_eval=False,
        hidden_ratio=0.25,
        st_kernel=(3, 3, 3),
    ):
        super().__init__()

        self.channels = channels
        self.preserve_temporal_mean = preserve_temporal_mean

        # 分支 1：低频时间扰动
        self.perturb_module = LowFreqTemporalPerturbation(
            channels=channels,
            groups=groups,
            max_shift=max_shift,
            hidden_ratio=hidden_ratio,
            perturb_prob=perturb_prob,
            use_symmetric=use_symmetric,
            preserve_temporal_mean=False,   # 最后统一做 mean preserve
            apply_in_eval=apply_in_eval,
            init_mix=perturb_init_mix,
        )

        # 分支 2：轻量级局部 3D 时空建模
        # depthwise 3D conv + pointwise conv
        kt, kh, kw = st_kernel
        # self.local_st_conv = nn.Sequential(
        #     nn.Conv3d(
        #         channels,
        #         channels,
        #         kernel_size=(kt, kh, kw),
        #         stride=1,
        #         padding=(kt // 2, kh // 2, kw // 2),
        #         groups=channels,
        #         bias=False,
        #     ),
        #     nn.GELU(),
        #     nn.Conv3d(channels, channels, kernel_size=1, bias=True),
        # )

        self.local_st_conv = EnhancedLocalSTConv(
            channels=channels,
            kt=kt,
            kh=kh,
            kw=kw,
            dilation_spatial=2,
        )

        hidden = max(1, int(channels * hidden_ratio))

        # 时序-通道门控：控制 3D 分支注入强度
        # 只用全局时序趋势做 gate，避免过于激进的空间重写
        self.st_gate = nn.Sequential(
            nn.Conv3d(channels, hidden, kernel_size=(3, 1, 1), padding=(1, 0, 0), bias=False),
            nn.GELU(),
            nn.Conv3d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid()
        )

        # 3D 分支残差缩放，初始化为 0，训练更稳
        self.st_alpha = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        """
        x: [B, T, C, H, W]
        """
        _, T, _, _, _ = x.shape

        if T <= 1:
            return x

        # 1) 低频时间扰动
        x_p = self.perturb_module(x)  # [B, T, C, H, W]

        # 2) 局部 3D 时空分支
        x_3d = btchw_to_bcthw(x_p)   # [B, C, T, H, W]
        x_st = self.local_st_conv(x_3d)

        # 3) 时序-通道 gate
        pooled = x_3d.mean(dim=(-1, -2), keepdim=True)  # [B, C, T, 1, 1]
        gate = self.st_gate(pooled)

        # 4) 残差融合
        out_3d = torch.tanh(self.st_alpha) * gate * x_st
        out = x_3d + out_3d

        # 转回 [B, T, C, H, W]
        out = bcthw_to_btchw(out)

        # 5) 保持时间均值，稳定低频基底
        if self.preserve_temporal_mean:
            out = out - out.mean(dim=1, keepdim=True) + x.mean(dim=1, keepdim=True)

        return out
class GatedFusionLite(nn.Module):
    """Simple gated fusion after enhanced interaction."""
    def __init__(self, channels):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, stride=1, padding=0, bias=True),
            nn.Sigmoid()
        )
        self.refine = LiteResBlock2D(channels)

    def forward(self, a, b):
        g = self.gate(torch.cat([a, b], dim=1))
        out = g * a + (1.0 - g) * b
        return self.refine(out)


def _make_divisible(v, divisor):
    return max(divisor, int(math.ceil(v / divisor)) * divisor)



class SparseCrossModalSTAttentionLite(nn.Module):
    """
    Aggressive high-speed version.

    Main changes compared with the original version:
    1) Replace token-level sparse selection with block-level sparse selection.
    2) Avoid full-token zeros_like + scatter_ writeback.
    3) Use scaled_dot_product_attention on selected dense blocks.
    4) Keep local 3D branch.
    5) Keep input/output shape unchanged: [b, t, c, h, w].

    Notes:
    - This version is more aggressive and not strictly equivalent to the original.
    - It is designed to improve runtime efficiency and reduce memory pressure.
    """

    def __init__(
        self,
        channels,
        num_heads=2,
        sparse_ratio=0.1,
        attn_ratio=0.5,
        mlp_ratio=2.0,
        pos_hidden_ratio=1.0,
        patch_size=8,
        max_blocks_cap=None,
    ):
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        self.sparse_ratio = sparse_ratio
        self.patch_size = patch_size
        self.max_blocks_cap = max_blocks_cap

        attn_dim = _make_divisible(max(int(channels * attn_ratio), num_heads), num_heads)
        self.attn_dim = attn_dim
        self.head_dim = attn_dim // num_heads

        # input / output projection
        self.in_proj = nn.Linear(channels, attn_dim, bias=False)
        self.out_proj = nn.Linear(attn_dim, channels, bias=True)

        # norm
        self.norm_ir_q = nn.LayerNorm(attn_dim)
        self.norm_vi_q = nn.LayerNorm(attn_dim)
        self.norm_ir_kv = nn.LayerNorm(attn_dim)
        self.norm_vi_kv = nn.LayerNorm(attn_dim)

        # explicit qkv
        self.ir_q_proj = nn.Linear(attn_dim, attn_dim, bias=False)
        self.ir_k_proj = nn.Linear(attn_dim, attn_dim, bias=False)
        self.ir_v_proj = nn.Linear(attn_dim, attn_dim, bias=False)

        self.vi_q_proj = nn.Linear(attn_dim, attn_dim, bias=False)
        self.vi_k_proj = nn.Linear(attn_dim, attn_dim, bias=False)
        self.vi_v_proj = nn.Linear(attn_dim, attn_dim, bias=False)

        hidden_dim = max(int(attn_dim * mlp_ratio), attn_dim)
        self.norm_ir_ffn = nn.LayerNorm(attn_dim)
        self.norm_vi_ffn = nn.LayerNorm(attn_dim)
        self.mlp_ir = nn.Sequential(
            nn.Linear(attn_dim, hidden_dim, bias=True),
            nn.GELU(),
            nn.Linear(hidden_dim, attn_dim, bias=True)
        )
        self.mlp_vi = nn.Sequential(
            nn.Linear(attn_dim, hidden_dim, bias=True),
            nn.GELU(),
            nn.Linear(hidden_dim, attn_dim, bias=True)
        )

        # position embedding for block centers
        pos_hidden_dim = max(attn_dim, int(attn_dim * pos_hidden_ratio))
        self.pos_mlp = nn.Sequential(
            nn.Linear(3, pos_hidden_dim, bias=True),
            nn.GELU(),
            nn.Linear(pos_hidden_dim, attn_dim, bias=True)
        )
        self.pos_scale_q = nn.Parameter(torch.ones(1, 1, attn_dim))
        self.pos_scale_k = nn.Parameter(torch.ones(1, 1, attn_dim))

        # optional lightweight gate to stabilize cross-modal fusion
        self.gate_ir = nn.Sequential(
            nn.Linear(attn_dim * 2, attn_dim, bias=True),
            nn.GELU(),
            nn.Linear(attn_dim, attn_dim, bias=True),
            nn.Sigmoid()
        )
        self.gate_vi = nn.Sequential(
            nn.Linear(attn_dim * 2, attn_dim, bias=True),
            nn.GELU(),
            nn.Linear(attn_dim, attn_dim, bias=True),
            nn.Sigmoid()
        )

        # local branch unchanged
        self.local_dw_ir = nn.Conv3d(
            channels, channels,
            kernel_size=(3, 3, 3),
            stride=1, padding=1,
            groups=channels, bias=False
        )
        self.local_pw_ir = nn.Conv3d(
            channels, channels,
            kernel_size=1, stride=1, padding=0, bias=True
        )

        self.local_dw_vi = nn.Conv3d(
            channels, channels,
            kernel_size=(3, 3, 3),
            stride=1, padding=1,
            groups=channels, bias=False
        )
        self.local_pw_vi = nn.Conv3d(
            channels, channels,
            kernel_size=1, stride=1, padding=0, bias=True
        )

        self.local_act = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def _local_branch(self, x, local_dw, local_pw):
        x3d = btchw_to_bcthw(x)
        y = local_pw(self.local_act(local_dw(x3d)))
        y = bcthw_to_btchw(y)
        return y

    def _joint_score(self, ir, vi):
        prev_ir = torch.cat([ir[:, :1], ir[:, :-1]], dim=1)
        prev_vi = torch.cat([vi[:, :1], vi[:, :-1]], dim=1)

        grad_ir = (ir - prev_ir).abs().mean(dim=2)   # [b, t, h, w]
        grad_vi = (vi - prev_vi).abs().mean(dim=2)
        mag_ir = ir.abs().mean(dim=2)
        mag_vi = vi.abs().mean(dim=2)
        diff_score = (ir - vi).abs().mean(dim=2)

        score = grad_ir + grad_vi + 0.5 * (mag_ir + mag_vi) + diff_score
        return score  # [b, t, h, w]

    def _reshape_heads(self, x):
        # [b, n, d] -> [b, heads, n, head_dim]
        b, n, d = x.shape
        x = x.view(b, n, self.num_heads, self.head_dim).transpose(1, 2).contiguous()
        return x

    def _merge_heads(self, x):
        # [b, heads, n, head_dim] -> [b, n, d]
        b, h, n, hd = x.shape
        x = x.transpose(1, 2).contiguous().view(b, n, h * hd)
        return x

    def _pad_to_patch(self, x, patch_h, patch_w):
        # x: [b, t, c, h, w]
        b, t, c, h, w = x.shape
        pad_h = (patch_h - h % patch_h) % patch_h
        pad_w = (patch_w - w % patch_w) % patch_w
        if pad_h == 0 and pad_w == 0:
            return x, h, w, h, w
        x = rearrange(x, 'b t c h w -> (b t) c h w')
        x = F.pad(x, (0, pad_w, 0, pad_h), mode='replicate')
        x = rearrange(x, '(b t) c h w -> b t c h w', b=b, t=t)
        return x, h, w, h + pad_h, w + pad_w

    def _compute_block_score(self, score_map, patch_h, patch_w):
        """
        score_map: [b, t, h, w]
        return:
            block_score: [b, num_blocks]
            grid_h, grid_w
        """
        b, t, h, w = score_map.shape
        x = score_map.reshape(b * t, 1, h, w)
        x = F.avg_pool2d(x, kernel_size=(patch_h, patch_w), stride=(patch_h, patch_w))
        gh, gw = x.shape[-2:]
        x = x.view(b, t, gh, gw)
        block_score = x.mean(dim=1).reshape(b, gh * gw)  # fuse temporal scores at block level
        return block_score, gh, gw

    def _get_block_centers(self, block_idx, gh, gw, t, dtype, device):
        """
        block_idx: [b, k_blk], flattened over [gh, gw]
        return: [b, t*k_blk, 3], where coords = [tau, y, x] in [-1, 1]
        We repeat each block center for all T frames.
        """
        b, k_blk = block_idx.shape

        by = torch.div(block_idx, gw, rounding_mode='floor')
        bx = block_idx % gw

        if gh > 1:
            yy = 2.0 * by.float() / float(gh - 1) - 1.0
        else:
            yy = torch.zeros_like(by, dtype=torch.float32, device=device)

        if gw > 1:
            xx = 2.0 * bx.float() / float(gw - 1) - 1.0
        else:
            xx = torch.zeros_like(bx, dtype=torch.float32, device=device)

        if t > 1:
            tau = torch.linspace(-1.0, 1.0, steps=t, device=device, dtype=torch.float32)
        else:
            tau = torch.zeros(1, device=device, dtype=torch.float32)

        yy = yy.unsqueeze(1).expand(-1, t, -1)     # [b, t, k_blk]
        xx = xx.unsqueeze(1).expand(-1, t, -1)     # [b, t, k_blk]
        tau = tau.view(1, t, 1).expand(b, -1, k_blk)

        coords = torch.stack([tau, yy, xx], dim=-1)     # [b, t, k_blk, 3]
        coords = coords.reshape(b, t * k_blk, 3).to(dtype=dtype)
        return coords

    def _extract_sparse_blocks(self, x, block_idx, gh, gw, patch_h, patch_w):
        """
        x: [b, t, c, hp, wp]
        block_idx: [b, k_blk] over [gh, gw]
        return:
            blocks: [b, k_blk, t, c, patch_h, patch_w]
        """
        b, t, c, hp, wp = x.shape

        # [b,t,c,gh,patch_h,gw,patch_w] -> [b,gh,gw,t,c,patch_h,patch_w]
        x_blocks = x.view(b, t, c, gh, patch_h, gw, patch_w)
        x_blocks = x_blocks.permute(0, 3, 5, 1, 2, 4, 6).contiguous()
        x_blocks = x_blocks.view(b, gh * gw, t, c, patch_h, patch_w)

        idx = block_idx.view(b, -1, 1, 1, 1, 1).expand(-1, -1, t, c, patch_h, patch_w)
        blocks = torch.gather(x_blocks, 1, idx)
        return blocks

    def _scatter_sparse_blocks_add(self, base, update, block_idx, gh, gw, patch_h, patch_w):
        """
        base:   [b, t, c, hp, wp]
        update: [b, k_blk, t, c, patch_h, patch_w]
        block_idx: [b, k_blk]
        return base + sparse update
        """
        b, t, c, hp, wp = base.shape
        k_blk = block_idx.shape[1]

        out_blocks = base.view(b, t, c, gh, patch_h, gw, patch_w)
        out_blocks = out_blocks.permute(0, 3, 5, 1, 2, 4, 6).contiguous()
        out_blocks = out_blocks.view(b, gh * gw, t, c, patch_h, patch_w)

        batch_idx = torch.arange(b, device=base.device).view(b, 1).expand(b, k_blk)
        out_blocks[batch_idx, block_idx] = out_blocks[batch_idx, block_idx] + update

        out = out_blocks.view(b, gh, gw, t, c, patch_h, patch_w)
        out = out.permute(0, 3, 4, 1, 5, 2, 6).contiguous()
        out = out.view(b, t, c, hp, wp)
        return out

    def forward(self, ir, vi):
        """
        ir, vi: [b, t, c, h, w]
        """
        b, t, c, h, w = ir.shape
        ph = self.patch_size
        pw = self.patch_size

        # 1) pad to patch-aligned size
        ir_pad, orig_h, orig_w, hp, wp = self._pad_to_patch(ir, ph, pw)
        vi_pad, _, _, _, _ = self._pad_to_patch(vi, ph, pw)

        # 2) block score from joint score map
        score_map = self._joint_score(ir_pad, vi_pad)                  # [b,t,hp,wp]
        block_score, gh, gw = self._compute_block_score(score_map, ph, pw)  # [b,gh*gw]

        num_blocks = gh * gw
        k_blk = max(1, int(num_blocks * self.sparse_ratio))
        if self.max_blocks_cap is not None:
            k_blk = min(k_blk, self.max_blocks_cap)

        topk_blk = torch.topk(block_score, k=k_blk, dim=1, largest=True, sorted=False).indices  # [b,k_blk]

        # 3) extract selected blocks
        ir_blk = self._extract_sparse_blocks(ir_pad, topk_blk, gh, gw, ph, pw)  # [b,k,t,c,ph,pw]
        vi_blk = self._extract_sparse_blocks(vi_pad, topk_blk, gh, gw, ph, pw)

        # 4) flatten inside each selected block
        # [b,k,t,c,ph,pw] -> [b,k,t*ph*pw,c]
        ir_tok = rearrange(ir_blk, 'b k t c ph pw -> b k (t ph pw) c').contiguous()
        vi_tok = rearrange(vi_blk, 'b k t c ph pw -> b k (t ph pw) c').contiguous()

        # merge block dimension into batch for dense block-wise attention
        ir_tok = rearrange(ir_tok, 'b k n c -> (b k) n c').contiguous()
        vi_tok = rearrange(vi_tok, 'b k n c -> (b k) n c').contiguous()

        # 5) content proj
        ir_base = self.in_proj(ir_tok)   # [(b*k), n_blk, d]
        vi_base = self.in_proj(vi_tok)

        # 6) positional embedding using block centers, repeated over T
        coords = self._get_block_centers(
            topk_blk, gh, gw, t,
            dtype=ir_base.dtype,
            device=ir_base.device
        )  # [b, t*k_blk, 3]

        # expand each block center to all pixels within the block
        n_per_block = t * ph * pw
        coords = coords.view(b, t, k_blk, 3).permute(0, 2, 1, 3).contiguous()  # [b,k,t,3]
        coords = coords.unsqueeze(3).unsqueeze(4).expand(-1, -1, -1, ph, pw, -1)
        coords = coords.reshape(b * k_blk, n_per_block, 3)
        pos = self.pos_mlp(coords)   # [(b*k), n_blk, d]

        # 7) norm + qkv
        ir_q = self.norm_ir_q(ir_base + self.pos_scale_q * pos)
        vi_q = self.norm_vi_q(vi_base + self.pos_scale_q * pos)
        ir_kv = self.norm_ir_kv(ir_base + self.pos_scale_k * pos)
        vi_kv = self.norm_vi_kv(vi_base + self.pos_scale_k * pos)

        ir_qh = self._reshape_heads(self.ir_q_proj(ir_q))
        vi_qh = self._reshape_heads(self.vi_q_proj(vi_q))
        ir_kh = self._reshape_heads(self.ir_k_proj(ir_kv))
        ir_vh = self._reshape_heads(self.ir_v_proj(ir_kv))
        vi_kh = self._reshape_heads(self.vi_k_proj(vi_kv))
        vi_vh = self._reshape_heads(self.vi_v_proj(vi_kv))

        # 8) bidirectional cross attention inside selected dense blocks
        ir_attn = F.scaled_dot_product_attention(
            ir_qh, vi_kh, vi_vh,
            attn_mask=None, dropout_p=0.0, is_causal=False
        )
        vi_attn = F.scaled_dot_product_attention(
            vi_qh, ir_kh, ir_vh,
            attn_mask=None, dropout_p=0.0, is_causal=False
        )

        ir_attn = self._merge_heads(ir_attn)
        vi_attn = self._merge_heads(vi_attn)

        # 9) gated residual update
        gate_ir = self.gate_ir(torch.cat([ir_base, ir_attn], dim=-1))
        gate_vi = self.gate_vi(torch.cat([vi_base, vi_attn], dim=-1))

        ir_sel = ir_base + gate_ir * ir_attn
        vi_sel = vi_base + gate_vi * vi_attn

        ir_sel = ir_sel + self.mlp_ir(self.norm_ir_ffn(ir_sel))
        vi_sel = vi_sel + self.mlp_vi(self.norm_vi_ffn(vi_sel))

        ir_out = self.out_proj(ir_sel)   # [(b*k), n_blk, c]
        vi_out = self.out_proj(vi_sel)

        # delta on selected blocks only
        delta_ir_blk = ir_out - ir_tok
        delta_vi_blk = vi_out - vi_tok

        delta_ir_blk = rearrange(delta_ir_blk, '(b k) (t ph pw) c -> b k t c ph pw',
                                 b=b, k=k_blk, t=t, ph=ph, pw=pw)
        delta_vi_blk = rearrange(delta_vi_blk, '(b k) (t ph pw) c -> b k t c ph pw',
                                 b=b, k=k_blk, t=t, ph=ph, pw=pw)

        # 10) scatter sparse block updates back
        attn_ir = self._scatter_sparse_blocks_add(ir_pad, delta_ir_blk, topk_blk, gh, gw, ph, pw)
        attn_vi = self._scatter_sparse_blocks_add(vi_pad, delta_vi_blk, topk_blk, gh, gw, ph, pw)

        # remove padding
        attn_ir = attn_ir[:, :, :, :orig_h, :orig_w].contiguous()
        attn_vi = attn_vi[:, :, :, :orig_h, :orig_w].contiguous()

        # 11) local branch
        local_ir = self._local_branch(ir, self.local_dw_ir, self.local_pw_ir)
        local_vi = self._local_branch(vi, self.local_dw_vi, self.local_pw_vi)

        # final
        ir = attn_ir + local_ir
        vi = attn_vi + local_vi
        return ir, vi

class LowSharedTemporalMixerLite(nn.Module):
    """
    Version-A low-frequency shared temporal mixer.

    It keeps the low-frequency branch biased toward temporally stable / shared
    semantics, but still injects weak global temporal context before fusion.
    """
    def __init__(self, channels, reduction=4):
        super().__init__()
        hidden = max(channels // reduction, 8)

        self.temporal_dw = nn.Conv1d(
            channels * 2, channels * 2,
            kernel_size=3, stride=1, padding=1,
            groups=channels * 2, bias=False
        )
        self.temporal_pw = nn.Conv1d(channels * 2, channels, kernel_size=1, stride=1, padding=0, bias=True)
        self.temporal_act = nn.GELU()

        self.ir_gate = nn.Sequential(
            nn.Conv1d(channels, hidden, kernel_size=1, bias=False),
            nn.GELU(),
            nn.Conv1d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid()
        )
        self.vi_gate = nn.Sequential(
            nn.Conv1d(channels, hidden, kernel_size=1, bias=False),
            nn.GELU(),
            nn.Conv1d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid()
        )

    def forward(self, low_ir, low_vi):
        # low_ir, low_vi: [b, t, c, h, w]
        b, t, c, h, w = low_ir.shape

        tok_ir = low_ir.mean(dim=(-1, -2))  # [b, t, c]
        tok_vi = low_vi.mean(dim=(-1, -2))  # [b, t, c]

        shared = torch.cat([tok_ir, tok_vi], dim=-1)          # [b, t, 2c]
        shared = rearrange(shared, 'b t c -> b c t')          # [b, 2c, t]
        shared = self.temporal_pw(self.temporal_act(self.temporal_dw(shared)))

        ir_gate = self.ir_gate(shared)
        vi_gate = self.vi_gate(shared)

        ir_gate = rearrange(ir_gate, 'b c t -> b t c 1 1')
        vi_gate = rearrange(vi_gate, 'b c t -> b t c 1 1')

        low_ir = low_ir * (1.0 + ir_gate)
        low_vi = low_vi * (1.0 + vi_gate)
        return low_ir, low_vi


class ReconHeadLite(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        mid = max(in_channels // 2, out_channels)
        self.head = nn.Sequential(
            LiteResBlock2D(in_channels),
            nn.Conv2d(in_channels, mid, kernel_size=3, stride=1, padding=1, bias=False),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Conv2d(mid, out_channels, kernel_size=3, stride=1, padding=1, bias=True)
        )

    def forward(self, x):
        return self.head(x)


class FreqAwareFusionBlockLite(nn.Module):
    """
    Frequency-aware fusion block.

    - low: temporal perturbation + shared temporal mixer + gated fusion
    - high: sparse joint cross-modal spatio-temporal attention + gated fusion
    """
    def __init__(self,
                 channels,
                 sparse_ratio=0.1,
                 high_attn_heads=2,
                 high_attn_ratio=0.5):
        super().__init__()

        self.decomp = FrequencyDecompose(kernel_sizes=(3, 5, 7), learnable=True)

        self.low_perturb = EnhancedLowFreqTemporalModule(
            channels=channels,
            groups=4,
            max_shift=1,
            perturb_prob=0.7,
            perturb_init_mix=0.35,
            use_symmetric=True,
            preserve_temporal_mean=True,
            apply_in_eval=False,
            hidden_ratio=0.25,
            st_kernel=(3, 3, 3),
        )
        self.low_shared_mixer = LowSharedTemporalMixerLite(channels)
        self.low_fuse = GatedFusionLite(channels)

        self.high_joint_attn = SparseCrossModalSTAttentionLite(
            channels=channels,
            num_heads=high_attn_heads,
            sparse_ratio=sparse_ratio,
            attn_ratio=high_attn_ratio
        )
        self.high_fuse = GatedFusionLite(channels)

        self.high_gain = nn.Parameter(torch.ones(1))
        self.merge = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            LiteResBlock2D(channels)
        )

    def forward(self, ir_bt, vi_bt, b, t):
        low_ir_bt, high_ir_bt = self.decomp(ir_bt)
        low_vi_bt, high_vi_bt = self.decomp(vi_bt)

        # low branch
        low_ir = rearrange(low_ir_bt, '(b t) c h w -> b t c h w', b=b, t=t)
        low_vi = rearrange(low_vi_bt, '(b t) c h w -> b t c h w', b=b, t=t)

        low_ir = self.low_perturb(low_ir)
        low_vi = self.low_perturb(low_vi)
        low_ir, low_vi = self.low_shared_mixer(low_ir, low_vi)

        low_ir_bt = rearrange(low_ir, 'b t c h w -> (b t) c h w')
        low_vi_bt = rearrange(low_vi, 'b t c h w -> (b t) c h w')
        low_fused = self.low_fuse(low_ir_bt, low_vi_bt)

        # high branch
        high_ir = rearrange(high_ir_bt, '(b t) c h w -> b t c h w', b=b, t=t)
        high_vi = rearrange(high_vi_bt, '(b t) c h w -> b t c h w', b=b, t=t)

        high_ir_at, high_vi_at = self.high_joint_attn(high_ir, high_vi)
        high_ir = high_ir + high_ir_at
        high_vi = high_vi + high_vi_at

        high_ir_bt = rearrange(high_ir, 'b t c h w -> (b t) c h w')
        high_vi_bt = rearrange(high_vi, 'b t c h w -> (b t) c h w')
        high_fused = self.high_fuse(high_ir_bt, high_vi_bt)

        fused = self.merge(torch.cat([low_fused, self.high_gain * high_fused], dim=1))
        return fused


# =========================
# Lightweight Main Model
# =========================

class FTPFusion(nn.Module):
    def __init__(self,
                 in_channels=3,
                 num_features=48,
                 out_channels=3,
                 temporal_blocks=(2, 2, 2),
                 pre_fusion_temporal_blocks=(0, 2, 2),
                 sparse_ratios=(0.30, 0.40, 0.50),
                 high_attn_heads=(1, 2, 4),
                 high_attn_ratio=0.5):
        super().__init__()

        self.stem_ir_1 = nn.Conv3d(in_channels, num_features, kernel_size=3, stride=1, padding=1, bias=False)
        self.stem_vi_1 = nn.Conv3d(in_channels, num_features, kernel_size=3, stride=1, padding=1, bias=False)

        self.enc_1_vi = nn.Sequential(
            Conv3DLite(num_features, num_features),
            Conv3DLite(num_features, num_features),
        )
        self.enc_1_ir = nn.Sequential(
            Conv3DLite(num_features, num_features),
            Conv3DLite(num_features, num_features),
        )
        self.enc_2_vi = nn.Sequential(
            Conv3DLite(num_features * 2, num_features * 2),
            Conv3DLite(num_features * 2, num_features * 2),
        )
        self.enc_2_ir = nn.Sequential(
            Conv3DLite(num_features * 2, num_features * 2),
            Conv3DLite(num_features * 2, num_features * 2),
        )
        self.enc_3_vi = nn.Sequential(
            Conv3DLite(num_features * 4, num_features * 4),
            Conv3DLite(num_features * 4, num_features * 4),
        )
        self.enc_3_ir = nn.Sequential(
            Conv3DLite(num_features * 4, num_features * 4),
            Conv3DLite(num_features * 4, num_features * 4),
        )

        # Pre-fusion temporal refinement.
        self.pre_fusion_ir_2 = TemporalRefineLite(num_features * 2, pre_fusion_temporal_blocks[1])
        self.pre_fusion_vi_2 = TemporalRefineLite(num_features * 2, pre_fusion_temporal_blocks[1])
        self.pre_fusion_ir_3 = TemporalRefineLite(num_features * 4, pre_fusion_temporal_blocks[2])
        self.pre_fusion_vi_3 = TemporalRefineLite(num_features * 4, pre_fusion_temporal_blocks[2])

        self.freq_fusion_1 = FreqAwareFusionBlockLite(
            channels=num_features,
            sparse_ratio=sparse_ratios[0],
            high_attn_heads=high_attn_heads[0],
            high_attn_ratio=high_attn_ratio
        )
        self.freq_fusion_2 = FreqAwareFusionBlockLite(
            channels=num_features * 2,
            sparse_ratio=sparse_ratios[1],
            high_attn_heads=high_attn_heads[1],
            high_attn_ratio=high_attn_ratio
        )
        self.freq_fusion_3 = FreqAwareFusionBlockLite(
            channels=num_features * 4,
            sparse_ratio=sparse_ratios[2],
            high_attn_heads=high_attn_heads[2],
            high_attn_ratio=high_attn_ratio
        )

        self.down_1 = DownsampleLite(num_features)
        self.down_2 = DownsampleLite(num_features * 2)

        self.up_2 = UpsampleLite(num_features * 4)
        self.up_1 = UpsampleLite(num_features * 2)

        self.temporal_refine_3 = TemporalRefineLite(num_features * 4, temporal_blocks[2])
        self.temporal_refine_2 = TemporalRefineLite(num_features * 2, temporal_blocks[1])
        self.temporal_refine_1 = TemporalRefineLite(num_features, temporal_blocks[0])

        self.decoder_fusion = ReconHeadLite(num_features, out_channels)

        self.tanh = nn.Tanh()

    def forward(self, x_ir, x_vi):
        """
        x_ir, x_vi: [b, t, c, h, w]
        """
        b, t, _, _, _ = x_ir.shape

        x_ir_3d = btchw_to_bcthw(x_ir)
        x_vi_3d = btchw_to_bcthw(x_vi)

        # =====================
        # Stage 1
        # =====================
        f_ir_1_bct = self.enc_1_ir(self.stem_ir_1(x_ir_3d))
        f_vi_1_bct = self.enc_1_vi(self.stem_vi_1(x_vi_3d))

        f_ir_1 = bcthw_to_flat4d(f_ir_1_bct)
        f_vi_1 = bcthw_to_flat4d(f_vi_1_bct)
        f_fusion_1 = self.freq_fusion_1(f_ir_1, f_vi_1, b=b, t=t)

        # =====================
        # Stage 2
        # =====================
        f_ir_2 = self.down_1(f_ir_1)
        f_vi_2 = self.down_1(f_vi_1)

        f_ir_2_bct = flat4d_to_bcthw(f_ir_2, b=b, t=t)
        f_vi_2_bct = flat4d_to_bcthw(f_vi_2, b=b, t=t)
        f_ir_2_bct = self.enc_2_ir(f_ir_2_bct)
        f_vi_2_bct = self.enc_2_vi(f_vi_2_bct)

        f_ir_2 = btchw_to_flat4d(self.pre_fusion_ir_2(bcthw_to_btchw(f_ir_2_bct)))
        f_vi_2 = btchw_to_flat4d(self.pre_fusion_vi_2(bcthw_to_btchw(f_vi_2_bct)))
        f_fusion_2 = self.freq_fusion_2(f_ir_2, f_vi_2, b=b, t=t)

        # =====================
        # Stage 3
        # =====================
        f_ir_3 = self.down_2(f_ir_2)
        f_vi_3 = self.down_2(f_vi_2)

        f_ir_3_bct = flat4d_to_bcthw(f_ir_3, b=b, t=t)
        f_vi_3_bct = flat4d_to_bcthw(f_vi_3, b=b, t=t)
        f_ir_3_bct = self.enc_3_ir(f_ir_3_bct)
        f_vi_3_bct = self.enc_3_vi(f_vi_3_bct)

        f_ir_3 = btchw_to_flat4d(self.pre_fusion_ir_3(bcthw_to_btchw(f_ir_3_bct)))
        f_vi_3 = btchw_to_flat4d(self.pre_fusion_vi_3(bcthw_to_btchw(f_vi_3_bct)))
        f_fusion_3 = self.freq_fusion_3(f_ir_3, f_vi_3, b=b, t=t)

        # =====================
        # Decoder
        # =====================
        f_fusion_3 = btchw_to_flat4d(self.temporal_refine_3(flat4d_to_btchw(f_fusion_3, b=b, t=t)))

        f_fusion_2 = self.up_2(f_fusion_3) + f_fusion_2
        f_fusion_2 = btchw_to_flat4d(self.temporal_refine_2(flat4d_to_btchw(f_fusion_2, b=b, t=t)))

        f_fusion_1 = self.up_1(f_fusion_2) + f_fusion_1
        f_fusion_1 = btchw_to_flat4d(self.temporal_refine_1(flat4d_to_btchw(f_fusion_1, b=b, t=t)))

        fusion_video = self.decoder_fusion(f_fusion_1)
        fusion_video = flat4d_to_btchw(fusion_video, b=b, t=t)
        fusion_video = (self.tanh(fusion_video) + 1) / 2

        return {"fusion": fusion_video}
