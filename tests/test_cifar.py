import pytest
import torch

from tsnr.complex.grid import d0T, d1
from tsnr.data import cifar
from tsnr.hodge.projectors import TorusHodge

has_data = (cifar.DEFAULT_ROOT / cifar.FOLDER / "test_batch").exists() or \
    (cifar.DEFAULT_ROOT / "cifar-10-python.tar.gz").exists()
needs_data = pytest.mark.skipif(not has_data, reason="CIFAR-10 no está en datasets/")


@needs_data
def test_load_shapes():
    x, y = cifar.load_cifar10("test")
    assert x.shape == (10000, 3, 32, 32) and x.dtype == torch.uint8
    assert y.shape == (10000,) and set(y.tolist()) == set(range(10))
    xt, yt = cifar.load_cifar10("train")
    assert xt.shape == (50000, 3, 32, 32) and len(yt) == 50000


@needs_data
def test_fields_are_solenoidal_and_periodic():
    ds = cifar.CIFARFields("test")
    u = torch.stack([ds[i][0] for i in range(8)]).double()
    assert u.shape == (8, 2, 64, 64)
    hodge = TorusHodge(64, 64)
    parts = hodge.split(u)
    assert (parts["g"].norm() / u.norm()) < 1e-6
    assert d0T(u).abs().max() < 1e-5
    # sin costura al envolver en el toro: la vorticidad en las filas/columnas
    # del borde no supera la del interior (sin ventana es ~4x mayor)
    w = d1(u).abs()
    edge = torch.cat([w[:, 0], w[:, -1], w[:, :, 0], w[:, :, -1]], 1)
    inner = w[:, 8:-8, 8:-8].flatten()
    assert edge.max() < inner.quantile(0.99)


@needs_data
def test_deterministic_mean_flow():
    ds = cifar.CIFARFields("test")
    a, b = ds[3][0], ds[3][0]
    assert torch.equal(a, b)


def test_tukey():
    w = cifar.tukey(64, 0.25)
    assert w.max() == 1 and w[0] < 0.01 and torch.allclose(w, w.flip(0))


@needs_data
def test_batch_matches_getitem():
    ds = cifar.CIFARFields("test")
    idx = torch.tensor([0, 7, 3, 9999])
    ref = torch.stack([ds[int(i)][0] for i in idx])
    assert ds.batch(idx).shape == (4, 2, 64, 64)
    assert (ds.batch(idx) - ref).abs().max() < 1e-5
    assert torch.equal(ds.mean_flow(3), ds.mean_flow(3))
