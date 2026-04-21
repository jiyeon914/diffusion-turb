from __future__ import annotations

import math
from functools import partial
from inspect import isfunction

import torch
import torch.nn.functional as F
from einops import rearrange
from einops.layers.torch import Rearrange
from torch import einsum, nn


def exists(value):
    return value is not None


def default(value, default_value):
    if exists(value):
        return value
    return default_value() if isfunction(default_value) else default_value


class Residual(nn.Module):
    def __init__(self, fn: nn.Module) -> None:
        super().__init__()
        self.fn = fn

    def forward(self, x, *args, **kwargs):
        return self.fn(x, *args, **kwargs) + x


def downsample(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        Rearrange("b c (h p1) (w p2) -> b (c p1 p2) h w", p1=2, p2=2),
        nn.Conv2d(in_channels * 4, out_channels, kernel_size=1),
    )


def upsample(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2, padding=0))


class Block(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, groups: int = 4) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.norm = nn.GroupNorm(groups, out_channels)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor, scale_shift=None) -> torch.Tensor:
        x = self.proj(x)
        x = self.norm(x)
        if exists(scale_shift):
            scale, shift = scale_shift
            x = x * (scale + 1) + shift
        return self.act(x)


class ResnetBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        time_emb_dim: int | None = None,
        groups: int = 4,
        time_conditioning: str = "scale_shift",
    ) -> None:
        super().__init__()
        if time_conditioning not in ("scale_shift", "shift"):
            raise ValueError(f"Unsupported time_conditioning: {time_conditioning!r}")
        self.time_conditioning = time_conditioning
        if exists(time_emb_dim):
            proj_dim = out_channels * 2 if time_conditioning == "scale_shift" else out_channels
            self.mlp = nn.Sequential(nn.SiLU(), nn.Linear(time_emb_dim, proj_dim))
        else:
            self.mlp = None
        self.block1 = Block(in_channels, out_channels, groups=groups)
        self.block2 = Block(out_channels, out_channels, groups=groups)
        self.res_conv = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x: torch.Tensor, time_emb: torch.Tensor | None = None) -> torch.Tensor:
        scale_shift = None
        shift_only = None
        if exists(self.mlp) and exists(time_emb):
            projected = self.mlp(time_emb)
            projected = rearrange(projected, "b c -> b c 1 1")
            if self.time_conditioning == "scale_shift":
                scale_shift = projected.chunk(2, dim=1)
            else:
                shift_only = projected
        h = self.block1(x, scale_shift)
        if shift_only is not None:
            h = h + shift_only
        h = self.block2(h)
        return h + self.res_conv(x)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int = 4, dim_head: int = 32) -> None:
        super().__init__()
        self.scale = dim_head**-0.5
        self.heads = heads
        hidden_dim = dim_head * heads
        self.to_qkv = nn.Conv2d(dim, hidden_dim * 3, 1, bias=False)
        self.to_out = nn.Conv2d(hidden_dim, dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        qkv = self.to_qkv(x).chunk(3, dim=1)
        q, k, v = map(lambda t: rearrange(t, "b (h c) x y -> b h c (x y)", h=self.heads), qkv)
        q = q * self.scale
        sim = einsum("b h d i, b h d j -> b h i j", q, k)
        sim = sim - sim.amax(dim=-1, keepdim=True).detach()
        attn = sim.softmax(dim=-1)
        out = einsum("b h i j, b h d j -> b h i d", attn, v)
        out = rearrange(out, "b h (x y) d -> b (h d) x y", x=h, y=w)
        return self.to_out(out)


class LinearAttention(nn.Module):
    def __init__(self, dim: int, heads: int = 4, dim_head: int = 32) -> None:
        super().__init__()
        self.scale = dim_head**-0.5
        self.heads = heads
        hidden_dim = dim_head * heads
        self.to_qkv = nn.Conv2d(dim, hidden_dim * 3, 1, bias=False)
        self.to_out = nn.Sequential(nn.Conv2d(hidden_dim, dim, 1), nn.GroupNorm(1, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        qkv = self.to_qkv(x).chunk(3, dim=1)
        q, k, v = map(lambda t: rearrange(t, "b (h c) x y -> b h c (x y)", h=self.heads), qkv)
        q = q.softmax(dim=-2)
        k = k.softmax(dim=-1)
        q = q * self.scale
        context = einsum("b h d n, b h e n -> b h d e", k, v)
        out = einsum("b h d e, b h d n -> b h e n", context, q)
        out = rearrange(out, "b h c (x y) -> b (h c) x y", h=self.heads, x=h, y=w)
        return self.to_out(out)


class PreNorm(nn.Module):
    def __init__(self, dim: int, fn: nn.Module) -> None:
        super().__init__()
        self.fn = fn
        self.norm = nn.GroupNorm(1, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fn(self.norm(x))


class PositionalEmbedding(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        device = time.device
        embeds = math.log(10000.0) / self.dim
        embeds = torch.exp(torch.arange(0.0, self.dim, 2, device=device) * -embeds)
        embeds = time[:, None] * embeds[None, :]
        return torch.cat((embeds.sin(), embeds.cos()), dim=-1)


class UNet(nn.Module):
    def __init__(
        self,
        dim: int,
        init_dim: int | None = None,
        out_dim: int | None = None,
        dim_mults: tuple[int, ...] = (1, 2, 4, 8),
        channels: int = 1,
        self_condition: bool = False,
        resnet_block_groups: int = 4,
        time_conditioning: str = "scale_shift",
    ) -> None:
        super().__init__()
        if time_conditioning not in ("scale_shift", "shift"):
            raise ValueError(f"Unsupported time_conditioning: {time_conditioning!r}")
        self.channels = channels
        self.self_condition = self_condition
        self.time_conditioning = time_conditioning
        input_channels = channels * (2 if self_condition else 1)

        init_dim = default(init_dim, dim)
        self.init_conv = nn.Conv2d(input_channels, init_dim, kernel_size=1, padding=0)

        dims = [init_dim, *map(lambda m: dim * m, dim_mults)]
        in_out = list(zip(dims[:-1], dims[1:]))

        block_klass = partial(
            ResnetBlock,
            groups=resnet_block_groups,
            time_conditioning=time_conditioning,
        )
        time_dim = dim * 4
        self.time_mlp = nn.Sequential(
            PositionalEmbedding(dim),
            nn.Linear(dim, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim),
        )

        self.downs = nn.ModuleList([])
        self.ups = nn.ModuleList([])
        num_blocks = len(in_out)

        for idx, (in_channels, out_channels) in enumerate(in_out):
            is_last = idx >= (num_blocks - 1)
            self.downs.append(
                nn.ModuleList(
                    [
                        block_klass(in_channels, in_channels, time_emb_dim=time_dim),
                        block_klass(in_channels, in_channels, time_emb_dim=time_dim),
                        Residual(PreNorm(in_channels, LinearAttention(in_channels))),
                        downsample(in_channels, out_channels) if not is_last else nn.Conv2d(in_channels, out_channels, 3, padding=1),
                    ]
                )
            )

        mid_channels = dims[-1]
        self.mid_block1 = block_klass(mid_channels, mid_channels, time_emb_dim=time_dim)
        self.mid_attn = Residual(PreNorm(mid_channels, Attention(mid_channels)))
        self.mid_block2 = block_klass(mid_channels, mid_channels, time_emb_dim=time_dim)

        for idx, (in_channels, out_channels) in enumerate(reversed(in_out)):
            is_last = idx == (num_blocks - 1)
            self.ups.append(
                nn.ModuleList(
                    [
                        block_klass(out_channels + in_channels, out_channels, time_emb_dim=time_dim),
                        block_klass(out_channels + in_channels, out_channels, time_emb_dim=time_dim),
                        Residual(PreNorm(out_channels, LinearAttention(out_channels))),
                        upsample(out_channels, in_channels) if not is_last else nn.Conv2d(out_channels, in_channels, 3, padding=1),
                    ]
                )
            )

        self.out_dim = default(out_dim, channels)
        self.final_res_block = block_klass(dims[0] * 2, dim, time_emb_dim=time_dim)
        self.final_conv = nn.Conv2d(dim, self.out_dim, 1)

    def forward(self, x: torch.Tensor, time: torch.Tensor, x_self_cond: torch.Tensor | None = None) -> torch.Tensor:
        if self.self_condition:
            x_self_cond = default(x_self_cond, lambda: torch.zeros_like(x))
            x = torch.cat((x_self_cond, x), dim=1)

        x = self.init_conv(x)
        residual = x.clone()
        t = self.time_mlp(time)
        hidden = []

        for block1, block2, attn, down in self.downs:
            x = block1(x, t)
            hidden.append(x)
            x = block2(x, t)
            x = attn(x)
            hidden.append(x)
            x = down(x)

        x = self.mid_block1(x, t)
        x = self.mid_attn(x)
        x = self.mid_block2(x, t)

        for block1, block2, attn, up in self.ups:
            x = torch.cat((x, hidden.pop()), dim=1)
            x = block1(x, t)
            x = torch.cat((x, hidden.pop()), dim=1)
            x = block2(x, t)
            x = attn(x)
            x = up(x)

        x = torch.cat((x, residual), dim=1)
        x = self.final_res_block(x, t)
        return self.final_conv(x)
