"""Interfaz de operador de medida lineal."""
from torch import nn


class LinearOperator(nn.Module):
    def forward(self, x):
        """A x"""
        raise NotImplementedError

    def adjoint(self, y):
        """A^T y"""
        raise NotImplementedError

    def pinv(self, y):
        """A^+ y"""
        raise NotImplementedError

    def null_proj(self, x):
        """P_N x = x - A^+ A x"""
        return x - self.pinv(self.forward(x))
