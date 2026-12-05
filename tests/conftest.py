import sys
from pathlib import Path

import pytest
import torch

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
