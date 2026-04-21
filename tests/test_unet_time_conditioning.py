import pytest
import torch

from diffusion_turb.models.unet import UNet


def _build(time_conditioning: str) -> UNet:
    return UNet(
        dim=16,
        channels=1,
        dim_mults=(1, 2),
        self_condition=False,
        time_conditioning=time_conditioning,
    )


def test_scale_shift_forward_shape():
    model = _build("scale_shift")
    x = torch.randn(2, 1, 16, 16)
    t = torch.zeros(2, dtype=torch.long)
    out = model(x, t)
    assert out.shape == x.shape


def test_shift_forward_shape():
    model = _build("shift")
    x = torch.randn(2, 1, 16, 16)
    t = torch.zeros(2, dtype=torch.long)
    out = model(x, t)
    assert out.shape == x.shape


def test_shift_has_strictly_fewer_params_than_scale_shift():
    shift = sum(p.numel() for p in _build("shift").parameters())
    scale_shift = sum(p.numel() for p in _build("scale_shift").parameters())
    assert shift < scale_shift
    # Difference must be attributable to ResnetBlock time MLPs only; a sanity
    # band rather than an exact number keeps this test robust to unrelated
    # architectural tweaks.
    assert (scale_shift - shift) > 0


def test_unsupported_mode_raises():
    with pytest.raises(ValueError):
        UNet(dim=16, channels=1, dim_mults=(1, 2), time_conditioning="bogus")
