import math
from inspect import isfunction
from functools import partial

import torch
from torch import nn, einsum
import torch.nn.functional as F
from einops.layers.torch import Rearrange
from einops import rearrange, reduce



def exists(x):
    return x is not None

def default(val, d):
    if exists(val):
        return val
    return d() if isfunction(d) else d

def num_to_groups(num, divisor):
    groups = num // divisor
    remainder = num % divisor
    arr = [divisor] * groups
    if remainder > 0:
        arr.append(remainder)
    return arr



class Residual(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, *args, **kwargs):
        return self.fn(x, *args, **kwargs) + x

def Downsample(in_channels, out_channels):
    # No More Strided Convolutions or Pooling
    return nn.Sequential(
        Rearrange("b c (h p1) (w p2) -> b (c p1 p2) h w", p1 = 2, p2 = 2),
        nn.Conv2d(in_channels = in_channels * 4, out_channels = out_channels, kernel_size = 1),
    )

def Upsample(in_channels, out_channels):
    return nn.Sequential(
        nn.ConvTranspose2d(in_channels = in_channels, out_channels = out_channels, kernel_size = 2, stride = 2, padding = 0),
    )

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, groups = 4):
        super().__init__()
        # self.proj = WeightStandardizedConv2d(in_channels, out_channels, 3, padding=1)
        self.proj = nn.Conv2d(in_channels = in_channels, out_channels = out_channels, kernel_size = 3, padding = 1)
        self.norm = nn.GroupNorm(groups, out_channels)
        self.act = nn.SiLU()

    def forward(self, x, scale_shift = None):
        x = self.proj(x)
        x = self.norm(x)
        if exists(scale_shift):
            scale, shift = scale_shift
            x = x * (scale + 1) + shift
        x = self.act(x)
        return x

class ResnetBlock(nn.Module):
    """https://arxiv.org/abs/1512.03385"""
    def __init__(self, in_channels, out_channels, *, time_emb_dim = None, groups = 4):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, out_channels * 2),
        ) if exists(time_emb_dim) else None

        self.block1 = Block(in_channels, out_channels, groups = groups)
        self.block2 = Block(out_channels, out_channels, groups = groups)
        self.res_conv = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x, time_emb = None):
        scale_shift = None
        if exists(self.mlp) and exists(time_emb):
            time_emb = self.mlp(time_emb)
            time_emb = rearrange(time_emb, "b c -> b c 1 1")
            scale_shift = time_emb.chunk(2, dim = 1)

        h = self.block1(x, scale_shift)
        h = self.block2(h)
        return h + self.res_conv(x)

class Attention(nn.Module):
    def __init__(self, dim, heads = 4, dim_head = 32):
        super().__init__()
        self.scale = dim_head**-0.5
        self.heads = heads
        hidden_dim = dim_head * heads
        self.to_qkv = nn.Conv2d(dim, hidden_dim * 3, 1, bias = False)
        self.to_out = nn.Conv2d(hidden_dim, dim, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.to_qkv(x).chunk(3, dim = 1)
        q, k, v = map(lambda t: rearrange(t, "b (h c) x y -> b h c (x y)", h = self.heads), qkv)
        q = q * self.scale

        sim = einsum("b h d i, b h d j -> b h i j", q, k)
        sim = sim - sim.amax(dim = -1, keepdim = True).detach()
        attn = sim.softmax(dim = -1)

        out = einsum("b h i j, b h d j -> b h i d", attn, v)
        out = rearrange(out, "b h (x y) d -> b (h d) x y", x = h, y = w)
        return self.to_out(out)

class LinearAttention(nn.Module):
    def __init__(self, dim, heads = 4, dim_head = 32):
        super().__init__()
        self.scale = dim_head**-0.5
        self.heads = heads
        hidden_dim = dim_head * heads
        self.to_qkv = nn.Conv2d(dim, hidden_dim * 3, 1, bias = False)
        self.to_out = nn.Sequential(
            nn.Conv2d(hidden_dim, dim, 1),
            nn.GroupNorm(1, dim),
        )

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.to_qkv(x).chunk(3, dim = 1)
        q, k, v = map(lambda t: rearrange(t, "b (h c) x y -> b h c (x y)", h = self.heads), qkv)

        q = q.softmax(dim = -2)
        k = k.softmax(dim = -1)

        q = q * self.scale
        context = einsum("b h d n, b h e n -> b h d e", k, v)

        out = einsum("b h d e, b h d n -> b h e n", context, q)
        out = rearrange(out, "b h c (x y) -> b (h c) x y", h = self.heads, x = h, y = w)
        return self.to_out(out)

class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.fn = fn
        self.norm = nn.GroupNorm(1, dim)

    def forward(self, x):
        x = self.norm(x)
        return self.fn(x)

class Positional_Embedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        embeds = math.log(10000.0) / self.dim
        embeds = torch.exp(torch.arange(0., self.dim, 2, device = device) * -embeds)
        embeds = time[:, None] * embeds[None, :]
        embeds = torch.cat((embeds.sin(), embeds.cos()), dim = -1)
        return embeds

    # def forward(self, time):
    #     inv_freq = 1.0/(10000**(torch.arange(0, self.dim, 2, device=self.device).float()/self.dim))
    #     pos_enc_a = torch.sin(time.repeat(1, self.dim//2)*inv_freq)
    #     pos_enc_b = torch.cos(time.repeat(1, self.dim//2)*inv_freq)
    #     pos_enc = torch.cat([pos_enc_a, pos_enc_b], dim = -1)
    #     return pos_enc

# model = UNet(dim = 128, init_dim = 64, channels = 1, dim_mults = (1, 2, 4, 8), self_condition = True).to(device)
class UNet(nn.Module):
    def __init__(
            self, dim, init_dim = None, out_dim = None, dim_mults = (1, 2, 4, 8),
            channels = 1, self_condition = False, resnet_block_groups = 4):
        super().__init__()

        # determine dimensions
        self.channels = channels
        self.self_condition = self_condition
        input_channels = channels * (2 if self_condition else 1)

        init_dim = default(init_dim, dim)
        self.init_conv = nn.Conv2d(in_channels = input_channels, out_channels = init_dim, kernel_size = 1, padding = 0) # changed to 1 and 0 from 7 and 3

        dims = [init_dim, *map(lambda m: dim * m, dim_mults)] # (128, 256, 512, 1024) when dim = 128, dim_mults = (1, 2, 4, 8)
        in_out = list(zip(dims[:-1], dims[1:]))

        # block_klass = partial(ResnetBlock, groups = resnet_block_groups) # 염병 block_klass = ResnetBlock
        # time embeddings
        time_dim = dim * 4
        self.time_mlp = nn.Sequential(
            Positional_Embedding(dim),
            nn.Linear(dim, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim),
        )

        # layers
        self.downs = nn.ModuleList([])
        self.ups = nn.ModuleList([])
        num_block = len(in_out)

        for idx, (in_channels, out_channels) in enumerate(in_out):
            is_last = idx >= (num_block - 1)
            self.downs.append(
                nn.ModuleList([
                    ResnetBlock(in_channels, in_channels, time_emb_dim = time_dim),
                    ResnetBlock(in_channels, in_channels, time_emb_dim = time_dim),
                    Residual(PreNorm(in_channels, LinearAttention(in_channels))),
                    Downsample(in_channels, out_channels) if not is_last
                    else nn.Conv2d(in_channels, out_channels, 3, padding = 1),])
            )

        mid_channels = dims[-1]
        self.mid_block1 = ResnetBlock(mid_channels, mid_channels, time_emb_dim = time_dim)
        self.mid_attn = Residual(PreNorm(mid_channels, Attention(mid_channels)))
        self.mid_block2 = ResnetBlock(mid_channels, mid_channels, time_emb_dim = time_dim)

        for idx, (in_channels, out_channels) in enumerate(reversed(in_out)):
            is_last = idx == (num_block - 1)
            self.ups.append(
                nn.ModuleList([
                    ResnetBlock(out_channels + in_channels, out_channels, time_emb_dim = time_dim),
                    ResnetBlock(out_channels + in_channels, out_channels, time_emb_dim = time_dim),
                    Residual(PreNorm(out_channels, LinearAttention(out_channels))),
                    Upsample(out_channels, in_channels) if not is_last
                    else nn.Conv2d(out_channels, in_channels, 3, padding = 1),])
            )

        self.out_dim = default(out_dim, channels)
        self.final_res_block = ResnetBlock(dims[0] * 2, dim, time_emb_dim = time_dim)
        self.final_conv = nn.Conv2d(dim, self.out_dim, 1)

    def forward(self, x, time, x_self_cond = None):
        if self.self_condition:
            x_self_cond = default(x_self_cond, lambda: torch.zeros_like(x))
            x = torch.cat((x_self_cond, x), dim = 1)

        x = self.init_conv(x)
        r = x.clone()

        t = self.time_mlp(time)

        h = []
        for block1, block2, attn, downsample in self.downs:
            x = block1(x, t)
            h.append(x)

            x = block2(x, t)
            x = attn(x)
            h.append(x)

            x = downsample(x)

        x = self.mid_block1(x, t)
        x = self.mid_attn(x)
        x = self.mid_block2(x, t)

        for block1, block2, attn, upsample in self.ups:
            x = torch.cat((x, h.pop()), dim = 1) # pop() 리스트의 맨 마지막 원소를 리턴하고 해당 원소는 삭제
            x = block1(x, t)

            x = torch.cat((x, h.pop()), dim = 1)
            x = block2(x, t)
            x = attn(x)

            x = upsample(x)

        x = torch.cat((x, r), dim = 1)
        x = self.final_res_block(x, t)
        return self.final_conv(x)
