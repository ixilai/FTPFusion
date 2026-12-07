"""Spatial fusion and offset-aware temporal objectives."""
import math
from math import exp

import torch
from torch import nn
from torch.nn import functional as F


def RGB2YCrCb(rgb_image, with_CbCr=False):
    """
    Convert RGB format to YCrCb format.
    Used in the intermediate results of the color space conversion, because the default size of rgb_image is [B, C, H, W].
    :param rgb_image: image data in RGB format
    :param with_CbCr: boolean flag to determine if Cb and Cr channels should be returned
    :return: Y, CbCr (if with_CbCr is True), otherwise Y, Cb, Cr
    """
    R, G, B = rgb_image[:, 0:1, ::], rgb_image[:, 1:2, ::], rgb_image[:, 2:3, ::]
    
    Y = 0.299 * R + 0.587 * G + 0.114 * B
    Cb = -0.169 * R - 0.331 * G + 0.5 * B + 128/255.0
    Cr = 0.5 * R - 0.419 * G - 0.081 * B + 128/255.0

    Y, Cb, Cr = Y.clamp(0.0, 1.0), Cb.clamp(0.0, 1.0), Cr.clamp(0.0, 1.0)
    
    if with_CbCr:
        return Y, torch.cat([Cb, Cr], dim=1)
    return Y, Cb, Cr


class TemporalConsistency_loss(nn.Module):
    """
    Offset-aware low-frequency temporal loss

    输入:
        V_f  : [B, T, C, H, W] 融合输出序列
        V_vi : [B, T, C, H, W] 可见光GT序列
        V_ir : [B, T, C, H, W] 红外GT序列，可选

    功能:
        1) 只在低频域建模
        2) 显式估计 neighbor -> center 的小平移
        3) 对齐后比较低频残差
        4) 用梯度项增强对小偏移的敏感性
    """

    def __init__(
        self,
        kernel_size=9,
        sigma=2.0,
        search_radius=2,
        temperature=0.15,
        conf_temperature=8.0,
        lambda_shift=2.0,
        lambda_align=1.0,
        lambda_grad=0.3,
        use_gray=True,
        eps=1e-3,
    ):
        super().__init__()

        assert kernel_size % 2 == 1, 'kernel_size must be odd.'
        assert search_radius >= 0, 'search_radius must be >= 0.'

        self.kernel_size = kernel_size
        self.sigma = sigma
        self.search_radius = search_radius
        self.temperature = temperature
        self.conf_temperature = conf_temperature

        self.lambda_shift = lambda_shift
        self.lambda_align = lambda_align
        self.lambda_grad = lambda_grad

        self.use_gray = use_gray
        self.eps = eps

        kernel = self._build_gaussian_kernel(kernel_size, sigma)
        self.register_buffer('gaussian_kernel', kernel)

    def _build_gaussian_kernel(self, k, sigma):
        ax = torch.arange(k).float() - (k - 1) / 2.0
        yy, xx = torch.meshgrid(ax, ax, indexing='ij')
        kernel = torch.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
        kernel = kernel / kernel.sum()
        return kernel.view(1, 1, k, k)

    def _charbonnier(self, x):
        return torch.sqrt(x * x + self.eps * self.eps)

    def _rgb_to_gray(self, x):
        if x.size(2) == 1:
            return x
        r = x[:, :, 0:1]
        g = x[:, :, 1:2]
        b = x[:, :, 2:3]
        return 0.299 * r + 0.587 * g + 0.114 * b

    def _lowpass(self, x):
        # x: [B, T, C, H, W]
        b, t, c, h, w = x.shape
        x = x.reshape(b * t, c, h, w)

        kernel = self.gaussian_kernel.to(dtype=x.dtype, device=x.device)
        kernel = kernel.expand(c, 1, self.kernel_size, self.kernel_size)

        pad = self.kernel_size // 2
        x = F.pad(x, (pad, pad, pad, pad), mode='reflect')
        x = F.conv2d(x, kernel, groups=c)
        x = x.reshape(b, t, c, h, w)
        return x

    def _normalize_framewise(self, x):
        mean = x.mean(dim=(-2, -1), keepdim=True)
        std = x.std(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
        return (x - mean) / std

    def _shift_2d(self, x, dx, dy):
        """
        x: [N, C, H, W]
        dx > 0: 向右平移
        dy > 0: 向下平移
        """
        n, c, h, w = x.shape

        pad_l = max(dx, 0)
        pad_r = max(-dx, 0)
        pad_t = max(dy, 0)
        pad_b = max(-dy, 0)

        x_pad = F.pad(x, (pad_l, pad_r, pad_t, pad_b), mode='replicate')

        x0 = max(-dx, 0)
        y0 = max(-dy, 0)
        return x_pad[:, :, y0:y0 + h, x0:x0 + w]

    def _warp_by_shift(self, x, shift):
        """
        x: [B, C, H, W]
        shift: [B, 2] -> (dx, dy)
        使用 grid_sample 做亚像素平移
        """
        b, c, h, w = x.shape
        device = x.device
        dtype = x.dtype

        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, h, device=device, dtype=dtype),
            torch.linspace(-1, 1, w, device=device, dtype=dtype),
            indexing='ij'
        )
        base_grid = torch.stack([xx, yy], dim=-1).unsqueeze(0).repeat(b, 1, 1, 1)

        dx = shift[:, 0] * (2.0 / max(w - 1, 1))
        dy = shift[:, 1] * (2.0 / max(h - 1, 1))

        grid = base_grid.clone()
        grid[..., 0] = grid[..., 0] - dx.view(b, 1, 1)
        grid[..., 1] = grid[..., 1] - dy.view(b, 1, 1)

        return F.grid_sample(
            x, grid, mode='bilinear',
            padding_mode='border', align_corners=True
        )

    def _estimate_shift_pair(self, src, tgt):
        """
        估计 src -> tgt 的小范围平移
        src, tgt: [N, 1, H, W]
        return:
            shift: [N, 2]
            prob : [N, K]
        """
        shift_candidates = []
        costs = []

        for dy in range(-self.search_radius, self.search_radius + 1):
            for dx in range(-self.search_radius, self.search_radius + 1):
                src_shifted = self._shift_2d(src, dx, dy)
                cost = self._charbonnier(src_shifted - tgt).mean(dim=(1, 2, 3))
                costs.append(cost)
                shift_candidates.append([dx, dy])

        costs = torch.stack(costs, dim=-1)  # [N, K]
        shifts = torch.tensor(
            shift_candidates, device=src.device, dtype=src.dtype
        )  # [K, 2]

        prob = torch.softmax(-costs / self.temperature, dim=-1)
        shift = prob @ shifts
        return shift, prob

    def _confidence_from_prob(self, prob):
        entropy = -(prob * prob.clamp_min(1e-8).log()).sum(dim=-1)
        max_entropy = math.log(prob.size(-1))
        conf = 1.0 - entropy / max_entropy
        return conf.clamp(0.0, 1.0)

    def _estimate_neighbor_to_center(self, video):
        """
        video: [B, T, 1, H, W]
        return:
            shifts: [B, T, 2]
            confs : [B, T]
        中心帧偏移固定为0，邻帧估计 neighbor -> center
        """
        b, t, c, h, w = video.shape
        assert c == 1, 'Shift estimation expects single-channel input.'

        center = t // 2
        shifts = video.new_zeros(b, t, 2)
        confs = video.new_zeros(b, t)

        center_frame = video[:, center]  # [B, 1, H, W]

        for i in range(t):
            if i == center:
                continue
            src = video[:, i]
            tgt = center_frame
            shift, prob = self._estimate_shift_pair(src, tgt)
            conf = self._confidence_from_prob(prob)

            shifts[:, i] = shift
            confs[:, i] = conf

        return shifts, confs

    def _spatial_grad(self, x):
        # x: [B, C, H, W]
        grad_x = x[:, :, :, 1:] - x[:, :, :, :-1]
        grad_y = x[:, :, 1:, :] - x[:, :, :-1, :]
        grad_x = F.pad(grad_x, (0, 1, 0, 0), mode='replicate')
        grad_y = F.pad(grad_y, (0, 0, 0, 1), mode='replicate')
        return grad_x, grad_y

    def _blend_reference(self, x_vi, x_ir, conf_vi, conf_ir):
        """
        x_vi, x_ir : [B, ...]
        conf_vi, conf_ir : [B]
        """
        logits = torch.stack([
            self.conf_temperature * conf_vi,
            self.conf_temperature * conf_ir
        ], dim=-1)
        weights = torch.softmax(logits, dim=-1)

        w_vi = weights[:, 0]
        w_ir = weights[:, 1]

        while w_vi.dim() < x_vi.dim():
            w_vi = w_vi.unsqueeze(-1)
            w_ir = w_ir.unsqueeze(-1)

        return w_vi * x_vi + w_ir * x_ir

    def forward(self, V_f, V_vi, V_ir=None):
        """
        Args:
            V_f  : [B, T, C, H, W]
            V_vi : [B, T, C, H, W]
            V_ir : [B, T, C, H, W] or None

        Returns:
            scalar loss
        """
        assert V_f.dim() == 5 and V_vi.dim() == 5, \
            'TemporalConsistency_loss expects 5D inputs.'
        assert V_f.shape == V_vi.shape, \
            f'Shape mismatch: {V_f.shape} vs {V_vi.shape}'
        if V_ir is not None:
            assert V_ir.shape == V_f.shape, \
                f'Shape mismatch: {V_f.shape} vs {V_ir.shape}'

        center = V_f.size(1) // 2

        # 1) 低频域
        x_f = self._rgb_to_gray(V_f) if self.use_gray else V_f
        x_vi = self._rgb_to_gray(V_vi) if self.use_gray else V_vi
        x_ir = self._rgb_to_gray(V_ir) if (V_ir is not None and self.use_gray) else V_ir

        low_f = self._lowpass(x_f)
        low_vi = self._lowpass(x_vi)
        low_ir = self._lowpass(x_ir) if x_ir is not None else None

        # 2) 用标准化低频估计偏移，减少亮度漂移影响
        n_f = self._normalize_framewise(low_f)
        n_vi = self._normalize_framewise(low_vi)
        n_ir = self._normalize_framewise(low_ir) if low_ir is not None else None

        shift_f, _ = self._estimate_neighbor_to_center(n_f)
        shift_vi, conf_vi = self._estimate_neighbor_to_center(n_vi)

        if n_ir is not None:
            shift_ir, conf_ir = self._estimate_neighbor_to_center(n_ir)
        else:
            shift_ir, conf_ir = None, None

        loss_shift = 0.0
        loss_align = 0.0
        loss_grad = 0.0
        count = 0

        for i in range(V_f.size(1)):
            if i == center:
                continue

            # 3) VI/IR 融合参考偏移
            if shift_ir is not None:
                shift_ref = self._blend_reference(
                    shift_vi[:, i], shift_ir[:, i],
                    conf_vi[:, i], conf_ir[:, i]
                )  # [B, 2]
            else:
                shift_ref = shift_vi[:, i]

            # 4) 偏移监督
            loss_shift = loss_shift + F.smooth_l1_loss(shift_f[:, i], shift_ref)

            # 5) 对齐后低频残差
            low_f_i_warp = self._warp_by_shift(low_f[:, i], shift_ref)
            low_f_c = low_f[:, center]
            res_f = low_f_i_warp - low_f_c

            low_vi_i_warp = self._warp_by_shift(low_vi[:, i], shift_ref)
            low_vi_c = low_vi[:, center]
            res_vi = low_vi_i_warp - low_vi_c

            if low_ir is not None:
                low_ir_i_warp = self._warp_by_shift(low_ir[:, i], shift_ref)
                low_ir_c = low_ir[:, center]
                res_ir = low_ir_i_warp - low_ir_c

                res_ref = self._blend_reference(
                    res_vi, res_ir,
                    conf_vi[:, i], conf_ir[:, i]
                )
            else:
                res_ref = res_vi

            loss_align = loss_align + self._charbonnier(res_f - res_ref).mean()

            # 6) 残差梯度项
            gx_f, gy_f = self._spatial_grad(res_f)
            gx_r, gy_r = self._spatial_grad(res_ref)

            loss_grad = loss_grad + 0.5 * (
                self._charbonnier(gx_f - gx_r).mean() +
                self._charbonnier(gy_f - gy_r).mean()
            )

            count += 1

        loss_shift = loss_shift / max(count, 1)
        loss_align = loss_align / max(count, 1)
        loss_grad = loss_grad / max(count, 1)

        total_loss = (
            self.lambda_shift * loss_shift +
            self.lambda_align * loss_align +
            self.lambda_grad * loss_grad
        )

        return total_loss


class Fusion_loss(nn.Module):
    def __init__(self):
        super(Fusion_loss, self).__init__()        
        print('Building Fusion_loss() as loss function ~')
        self.loss_func_ssim = L_SSIM(window_size=13)
        self.loss_func_grad = L_Gradient_Max()
        self.loss_func_max = L_Intensity_Max()
        self.loss_func_consist = L_Intensity_Consist()
        self.loss_func_color = L_Color()
        # self.loss_func_fft = FrequencyLoss()

    # ir_compose=1.2 grad_weight=5
    def forward(self, img_f, img_ir, img_vi, int_weight=15, consist_weight=1, ssim_ir_weight=1, ssim_weight=1, ir_compose=0.5, color_weight=100, grad_weight=1, fft_weight=0.05, regular=False):
        Y_vi, Cb_vi, Cr_vi = RGB2YCrCb(img_vi)
        Y_ir, _, _ = RGB2YCrCb(img_ir)
        Y_f, Cb_f, Cr_f = RGB2YCrCb(img_f)

        loss_ssim = ssim_weight * (self.loss_func_ssim(img_vi, img_f) + ssim_ir_weight * self.loss_func_ssim(Y_ir, Y_f))
        loss_max = int_weight * self.loss_func_max(Y_f, Y_vi, Y_ir)
        loss_consist = consist_weight * self.loss_func_consist(Y_f, Y_vi, Y_ir, ir_compose)
        loss_color = color_weight * self.loss_func_color(Cb_f, Cr_f, Cb_vi, Cr_vi)
        # loss_color = color_weight * self.loss_func_color(img_f, img_vi)
        loss_grad = grad_weight * self.loss_func_grad(Y_f, Y_vi, Y_ir)
        total_loss = loss_ssim + loss_max + loss_consist + loss_color + loss_grad
         
        return {
            'loss_intensity_max': loss_max,
            'loss_color': loss_color,
            'loss_grad': loss_grad,
            'loss_intensity_consist': loss_consist,
            'loss_ssim': loss_ssim,
            # 'loss_fft': loss_fft,
            'loss_fusion': total_loss
        }


class L_Intensity_Max(nn.Module):
    def __init__(self):
        super(L_Intensity_Max, self).__init__()

    def forward(self, img_f, img_vi, img_ir):
        img_max = torch.max(img_vi, img_ir)
        return F.l1_loss(img_max, img_f)


class L_Color(nn.Module):
    def __init__(self):
        super(L_Color, self).__init__()

    def forward(self, Cb_f, Cr_f, Cb_vi, Cr_vi):
        return F.l1_loss(Cb_f, Cb_vi) + F.l1_loss(Cr_f, Cr_vi)


class L_Intensity_Consist(nn.Module):
    def __init__(self):
        super(L_Intensity_Consist, self).__init__()

    def forward(self, img_f, img_vi, img_ir, ir_compose, consist_mode="l1"):
        loss_func = F.mse_loss if consist_mode == "l2" else F.l1_loss
        return loss_func(img_vi, img_f) + ir_compose * loss_func(img_ir, img_f)


class L_Gradient_Max(nn.Module):
    def __init__(self):
        super(L_Gradient_Max, self).__init__()
        self.grad_operator = Gradient()

    def forward(self, img_f, img_vi, img_ir):
        # 计算融合图像的梯度
        grad_f_x, grad_f_y = self.grad_operator(img_f)
        ## 计算源图像的梯度
        grad_vi_x, grad_vi_y = self.grad_operator(img_vi)
        grad_ir_x, grad_ir_y = self.grad_operator(img_ir)
        # 计算梯度幅值最大值一致性损失
        loss = F.l1_loss(grad_f_x, torch.max(grad_vi_x, grad_ir_x)) + F.l1_loss(grad_f_y, torch.max(grad_vi_y, grad_ir_y))
        return loss


class Gradient(nn.Module):
    def __init__(self):
        super(Gradient, self).__init__()
        self.sobel_x = nn.Parameter(torch.FloatTensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]).view(1, 1, 3, 3), requires_grad=False)
        self.sobel_y = nn.Parameter(torch.FloatTensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]]).view(1, 1, 3, 3), requires_grad=False)

    def forward(self, img):
        img = F.pad(img, (1, 1, 1, 1), mode='replicate')
        grad_x = F.conv2d(img, self.sobel_x)
        grad_y = F.conv2d(img, self.sobel_y)
        return torch.abs(grad_x), torch.abs(grad_y)


def gaussian(window_size, sigma):
    gauss = torch.Tensor([exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2)) for x in range(window_size)])
    return gauss / gauss.sum()


def create_window(window_size, channel=1):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
    return window


def ssim(img1, img2, window_size=24, window=None, size_average=True, val_range=None):
    # Value range can be different from 255. Other common ranges are 1 (sigmoid) and 2 (tanh).
    if val_range is None:
        if torch.max(img1) > 128:
            max_val = 255
        else:
            max_val = 1

        if torch.min(img1) < -0.5:
            min_val = -1
        else:
            min_val = 0
        L = max_val - min_val
    else:
        L = val_range

    padd = 0
    (_, channel, height, width) = img1.size()
    if window is None:
        real_size = min(window_size, height, width)
        window = create_window(real_size, channel=channel).to(img1.device)
    # print(img1.device, window.device)
    mu1 = F.conv2d(img1, window, padding=padd, groups=channel)
    mu2 = F.conv2d(img2, window, padding=padd, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=padd, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=padd, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=padd, groups=channel) - mu1_mu2

    C1 = (0.01 * L) ** 2
    C2 = (0.03 * L) ** 2

    v1 = 2.0 * sigma12 + C2
    v2 = sigma1_sq + sigma2_sq + C2
    cs = torch.mean(v1 / v2)  # contrast sensitivity

    ssim_map = ((2 * mu1_mu2 + C1) * v1) / ((mu1_sq + mu2_sq + C1) * v2)

    if size_average:
        ret = ssim_map.mean()
    else:
        ret = ssim_map.mean(1).mean(1).mean(1)

    return 1 - ret


class L_SSIM(torch.nn.Module):
    def __init__(self, window_size=11, size_average=True, val_range=None):
        super(L_SSIM, self).__init__()
        self.window_size = window_size
        self.size_average = size_average
        self.val_range = val_range

        # Assume 1 channel for SSIM
        self.channel = 1
        self.window = create_window(window_size)

    def forward(self, img1, img2):
        (_, channel, _, _) = img1.size()
        (_, channel_2, _, _) = img2.size()

        if channel != channel_2 and channel == 1:
            img1 = torch.concat([img1, img1, img1], dim=1)
            channel = 3

        if channel == self.channel and self.window.dtype == img1.dtype:
            window = self.window.to(img1.device).type(img1.dtype)
        else:
            window = create_window(self.window_size, channel).to(img1.device).type(img1.dtype)
            self.window = window
            self.channel = channel

        return ssim(img1, img2, window=window, window_size=self.window_size, size_average=self.size_average)
