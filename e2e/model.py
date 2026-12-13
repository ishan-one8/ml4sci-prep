"""Linear-attention vision transformer for E2E jet images (Task 2h).

The backbone follows L²ViT (Zheng 2025, arXiv:2501.16182), scaled down for
125 x 125 x 8 jet images and kept isotropic (one token grid) so that masked
image modelling can work patch by patch:

- patch embedding: 5 x 5 patches -> a 25 x 25 grid of 625 tokens;
- blocks alternate local window attention (LWA, 5 x 5 windows, softmax) and
  linear global attention (LGA, ReLU kernel, cost linear in the tokens);
- every block starts with a conditional position encoding (CPE, a 3 x 3
  depthwise convolution); every LGA block is followed by the local
  concentration module (LCM: 7 x 7 depthwise conv, GELU, BatchNorm, 7 x 7
  depthwise conv), as in the paper. Its BatchNorm statistics are recomputed
  before every evaluation (see recalibrate_bn).

`SoftmaxViT` is the control: the same scaffold with global softmax attention
in every block and no LCM. `softmax-lcm` adds the LCM after the same blocks
as in L²ViT (every second block), so that the two differ only in attention.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

IMG = 125
PATCH = 5
GRID = IMG // PATCH  # 25
IN_CH = 8


def to_grid(x: torch.Tensor) -> torch.Tensor:
    """(B, N, C) -> (B, C, H, W) on the square token grid."""
    b, n, c = x.shape
    s = int(n ** 0.5)
    # contiguous: MPS depthwise convs are ~10x slower on the transposed layout
    return x.transpose(1, 2).contiguous().view(b, c, s, s)


def from_grid(x: torch.Tensor) -> torch.Tensor:
    return x.flatten(2).transpose(1, 2)


class DWConv(nn.Conv2d):
    """Depthwise conv computed in float32.

    On Apple GPUs (MPS) a 7 x 7 depthwise conv is ~7x slower in float16 than
    in float32, so it opts out of autocast; the result is cast back.
    """

    def __init__(self, dim: int, kernel: int):
        super().__init__(dim, dim, kernel, padding=kernel // 2, groups=dim)

    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            return super().forward(x.float()).to(x.dtype)


class CPE(nn.Module):
    """Conditional position encoding: depthwise 3 x 3 conv on the token grid."""

    def __init__(self, dim: int):
        super().__init__()
        self.conv = DWConv(dim, 3)

    def forward(self, x):
        return x + from_grid(self.conv(to_grid(x)))


class LinearAttention(nn.Module):
    """phi(Q) (phi(K)^T V) / (phi(Q) sum_j phi(K_j)), phi = ReLU (paper Eq. 4).

    The denominator is clamped from below for stability, as the paper does;
    the attention is computed in float32 even under mixed precision.
    """

    def __init__(self, dim: int, heads: int, clamp_min: float = 1.0):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.clamp_min = clamp_min

    def forward(self, x):
        b, n, c = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        with torch.autocast(device_type=x.device.type, enabled=False):
            q, k, v = F.relu(q.float()), F.relu(k.float()), v.float()
            kv = k.transpose(-2, -1) @ v                      # (b, h, d, d): cost O(N d^2)
            den = q @ k.sum(dim=2, keepdim=True).transpose(-2, -1)  # (b, h, n, 1)
            out = (q @ kv) / den.clamp(min=self.clamp_min)
        return self.proj(out.transpose(1, 2).reshape(b, n, c).to(x.dtype))


class WindowAttention(nn.Module):
    """Softmax attention inside non-overlapping w x w windows of the grid."""

    def __init__(self, dim: int, heads: int, window: int = 5):
        super().__init__()
        self.heads, self.w = heads, window
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        b, n, c = x.shape
        s, w = int(n ** 0.5), self.w
        g = s // w
        xw = x.reshape(b, g, w, g, w, c).permute(0, 1, 3, 2, 4, 5).reshape(b * g * g, w * w, c)
        q, k, v = self.qkv(xw).reshape(-1, w * w, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(-1, w * w, c)
        o = o.reshape(b, g, g, w, w, c).permute(0, 1, 3, 2, 4, 5).reshape(b, n, c)
        return self.proj(o)


class GlobalSoftmaxAttention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        b, n, c = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        # Written out instead of F.scaled_dot_product_attention: on MPS in
        # float16 this is about 2x faster for 625 tokens.
        attn = torch.softmax((q @ k.transpose(-2, -1)) * (c // self.heads) ** -0.5, dim=-1)
        return self.proj((attn @ v).transpose(1, 2).reshape(b, n, c))


class LCM(nn.Module):
    """Local concentration module (paper Eqs. 6-8)."""

    def __init__(self, dim: int, kernel: int = 7):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.dw1 = DWConv(dim, kernel)
        self.bn = nn.BatchNorm2d(dim)
        self.dw2 = DWConv(dim, kernel)

    def forward(self, x):
        h = to_grid(self.norm(x))
        return x + from_grid(self.dw2(self.bn(F.gelu(self.dw1(h)))))


@torch.no_grad()
def recalibrate_bn(model: nn.Module, batches) -> None:
    """Precise BatchNorm (Wu & Johnson, 2021): replace the running statistics
    with an exact average over `batches`, computed with the current weights.

    Jet images are 98.8% empty, so some LCM channels have a variance near 4e-4
    and a small lag in the usual moving average is amplified ~50x at
    evaluation. Measured on the labelled jets: validation accuracy swung
    between 0.49 and 0.88 with the moving average while it stayed at 0.87
    with batch statistics. Replacing BatchNorm with LayerNorm removed the
    swing but slowed learning several times, so the paper's BatchNorm is kept
    and its statistics are recomputed instead. Only BatchNorm layers are put in
    training mode, so drop-path is off, as at evaluation.
    """
    bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    if not bns:
        return
    was_training = model.training
    model.eval()
    for m in bns:
        m.reset_running_stats()
        m.momentum = None            # cumulative average over the batches
        m.train()
    for x in batches:
        model(*x) if isinstance(x, tuple) else model(x)
    for m in bns:
        m.momentum = 0.1
    model.train(was_training)


class DropPath(nn.Module):
    def __init__(self, p: float):
        super().__init__()
        self.p = p

    def forward(self, x):
        if not self.training or self.p == 0:
            return x
        keep = torch.rand(x.shape[0], 1, 1, device=x.device) >= self.p
        return x * keep / (1 - self.p)


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, kind: str, drop_path: float = 0.0, lcm: bool | None = None):
        super().__init__()
        self.cpe = CPE(dim)
        self.norm1 = nn.LayerNorm(dim)
        self.attn = {"lwa": lambda: WindowAttention(dim, heads),
                     "lga": lambda: LinearAttention(dim, heads),
                     "softmax": lambda: GlobalSoftmaxAttention(dim, heads)}[kind]()
        self.lcm = LCM(dim) if (kind == "lga" if lcm is None else lcm) else nn.Identity()
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
        self.dp = DropPath(drop_path)

    def forward(self, x):
        x = self.cpe(x)
        x = x + self.dp(self.attn(self.norm1(x)))
        x = self.lcm(x)
        return x + self.dp(self.mlp(self.norm2(x)))


class Backbone(nn.Module):
    """Patch embedding + blocks. kinds: 'l2vit' (LWA/LGA alternating), 'softmax', or
    'softmax-lcm' (softmax everywhere, LCM after every second block as in L²ViT)."""

    def __init__(self, kind: str = "l2vit", dim: int = 128, depth: int = 6, heads: int = 4,
                 drop_path: float = 0.1):
        super().__init__()
        self.dim = dim
        self.embed = nn.Conv2d(IN_CH, dim, PATCH, stride=PATCH)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        assert kind in ("l2vit", "softmax", "softmax-lcm"), kind
        kinds = (["lwa", "lga"] * depth)[:depth] if kind == "l2vit" else ["softmax"] * depth
        lcms = [i % 2 == 1 for i in range(depth)] if kind == "softmax-lcm" else [None] * depth
        rates = torch.linspace(0, drop_path, depth).tolist()
        self.blocks = nn.ModuleList(Block(dim, heads, k, r, c) for k, r, c in zip(kinds, rates, lcms))
        self.norm = nn.LayerNorm(dim)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, img: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """img: (B, 8, 125, 125) preprocessed; mask: (B, 625) bool, True = hidden."""
        x = from_grid(self.embed(img))
        if mask is not None:
            x = torch.where(mask.unsqueeze(-1), self.mask_token.to(x.dtype), x)
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)


class JetModel(nn.Module):
    """Backbone + classification head (1 logit) + mass-regression head."""

    def __init__(self, backbone: Backbone):
        super().__init__()
        self.backbone = backbone
        d = backbone.dim
        self.cls_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        self.reg_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, img):
        z = self.backbone(img).mean(1)
        return self.cls_head(z).squeeze(-1), self.reg_head(z).squeeze(-1)


class MIMModel(nn.Module):
    """SimMIM-style pretraining: hidden patches become a mask token and a
    linear decoder predicts a target for each hidden patch from the encoder output.

    target="pixels" (v1): the patch's 5 x 5 x 8 pixels, L1 loss. An occupied
    patch has about 5 hits in 200 pixels, so predicting zero everywhere is
    nearly optimal for L1 (0.0114 against the trained model's 0.0104): the task
    teaches little about the jet.

    target="energy" (v2): log(1 + energy) summed over the patch, per channel
    (8 numbers), MSE loss. The target is dense and is the energy flow that the
    mass depends on. Predicting zero gives 0.144 and the channel means 0.118;
    averaging the visible neighbouring patches already gives 0.103, so the
    context carries information for the encoder to learn.
    """

    def __init__(self, backbone: Backbone, target: str = "pixels"):
        super().__init__()
        assert target in ("pixels", "energy"), target
        self.backbone, self.target = backbone, target
        self.decoder = nn.Linear(backbone.dim, PATCH * PATCH * IN_CH if target == "pixels" else IN_CH)

    def targets(self, img):
        if self.target == "pixels":
            return F.unfold(img, PATCH, stride=PATCH).transpose(1, 2)               # (B, 625, 200)
        energy = F.avg_pool2d(img.float(), PATCH) * (PATCH * PATCH)                  # (B, 8, 25, 25)
        return torch.log1p(energy).flatten(2).transpose(1, 2)                        # (B, 625, 8)

    def forward(self, img, mask, encoder_input=None):
        """encoder_input: what the encoder sees (default img). The mask-only control
        passes zeros, so the only information left is which patches are hidden."""
        pred = self.decoder(self.backbone(img if encoder_input is None else encoder_input, mask)).float()
        diff = pred - self.targets(img).float()
        err = (diff.abs() if self.target == "pixels" else diff.square()).mean(-1)   # per patch
        return (err * mask).sum() / mask.sum().clamp(min=1)


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
