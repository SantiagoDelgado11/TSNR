import pytest
import torch

from tsnr.models.unet import UNetLeon


def small(padding_mode="circular"):
    torch.manual_seed(0)
    return UNetLeon(2, 4, padding_mode).double().eval()


def test_output_shape():
    x = torch.randn(3, 2, 16, 24, dtype=torch.float64)
    assert small()(x).shape == x.shape


def test_rejects_sizes_not_multiple_of_8():
    with pytest.raises(ValueError):
        small()(torch.randn(1, 2, 20, 16, dtype=torch.float64))


def test_circular_padding_is_equivariant_on_the_torus():
    """Trasladar la entrada 8 celdas (el paso total de la red) traslada la salida."""
    net, x = small("circular"), torch.randn(2, 2, 32, 32, dtype=torch.float64)
    with torch.no_grad():
        for shift, dim in ((8, -1), (16, -2), (-8, -2)):
            assert (net(x.roll(shift, dim)) - net(x).roll(shift, dim)).abs().max() < 1e-9


def test_zero_padding_sees_the_border():
    net, x = small("zeros"), torch.randn(2, 2, 32, 32, dtype=torch.float64)
    with torch.no_grad():
        assert (net(x.roll(8, -1)) - net(x).roll(8, -1)).abs().max() > 1e-6


def test_same_parameters_as_gsnr():
    """Nombres y tamaños de GSNR: sus pesos se cargan sin cambios."""
    a, b = UNetLeon(2, 8, "circular").state_dict(), UNetLeon(2, 8, "zeros").state_dict()
    assert list(a) == list(b) and all(a[k].shape == b[k].shape for k in a)
    assert a["dconv_down1.0.weight"].shape == (8, 2, 3, 3)
    assert a["dconv_up3.0.weight"].shape == (32, 96, 3, 3)
    assert a["conv_last.weight"].shape == (2, 8, 1, 1)
    n = sum(p.numel() for p in UNetLeon(2, 64).parameters())
    assert n == 7_782_402
