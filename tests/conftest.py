import os
import sys
from pathlib import Path

import pytest
import torch

from tsnr.data import cifar

sys.path.insert(0, str(Path(__file__).parent))

TOL = 1e-9
GRIDS = [(16, 16), (8, 12)]  # 16x16 como el oráculo; 8x12 para cazar H/W cruzados


@pytest.fixture(params=GRIDS, ids=lambda s: f"{s[0]}x{s[1]}")
def shape(request):
    return request.param


@pytest.fixture
def gen():
    return torch.Generator().manual_seed(1234)


def rand_field(gen, H, W, B=3):
    return torch.randn(B, 2, H, W, generator=gen, dtype=torch.float64)


def rand_scalar(gen, H, W, B=3):
    return torch.randn(B, H, W, generator=gen, dtype=torch.float64)


def dense_apply(M, u):
    """Aplica una matriz densa numpy a un lote de campos (B, 2, H, W)."""
    Mt = torch.from_numpy(M).to(u.dtype)
    return (u.reshape(u.shape[0], -1) @ Mt.T).reshape(u.shape)


@pytest.fixture(scope="session")
def cifar_data():
    """CIFAR-10 en datasets/. Si falta, los tests que lo usan FALLAN (no se saltan
    en silencio); para saltarlos a propósito, TSNR_SKIP_CIFAR=1."""
    if cifar.has_cifar10():
        return cifar.ensure_cifar10(download=False)
    if os.environ.get("TSNR_SKIP_CIFAR") == "1":
        pytest.skip("CIFAR-10 no está en datasets/ y TSNR_SKIP_CIFAR=1")
    pytest.fail("falta CIFAR-10 en datasets/: descárgalo con `python -m tsnr.data.cifar` "
                "(o salta estos tests a propósito con TSNR_SKIP_CIFAR=1)", pytrace=False)
