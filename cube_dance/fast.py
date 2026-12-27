"""Make programs quicker as they load, without changing a single bit of what they draw.

numpy is quick along long rows and slow when it has to stop every three numbers, which is just what
``brightness[:, None] * colour`` makes it do: 90 microseconds, against 16 for one colour channel at a
time. These stand in for the handful of sums that programs spend most of their time on. Anything of
another shape goes to numpy as written.
"""

from __future__ import annotations

import ast

import numpy as np

FEW = 64  # with fewer lights than this, numpy's own way is as quick


def _each_channel(work, a, b, n):
    out = np.empty((n, 3), work(a[:0], b[:0]).dtype) if a.ndim == b.ndim else np.empty((n, 3), np.result_type(a, b))
    for k in range(3):
        work(a[:, k] if a.ndim == 2 and a.shape[1] == 3 else a[:, 0] if a.ndim == 2 else a[k],
             b[:, k] if b.ndim == 2 and b.shape[1] == 3 else b[:, 0] if b.ndim == 2 else b[k], out=out[:, k])
    return out


def times(a, b):
    """``a * b``"""
    if type(a) is np.ndarray and type(b) is np.ndarray:
        x, y = a.shape, b.shape
        if len(x) == 2 and x[0] >= FEW and (x[1] == 1 and (y == (3,) or y == (x[0], 3)) or x[1] == 3 and y == (3,)):
            return _each_channel(np.multiply, a, b, x[0])
        if len(y) == 2 and y[0] >= FEW and (y[1] == 1 and (x == (3,) or x == (y[0], 3)) or y[1] == 3 and x == (3,)):
            return _each_channel(np.multiply, a, b, y[0])
    return a * b


def dim(a, b):
    """``a *= b``"""
    if (type(a) is np.ndarray and type(b) is np.ndarray and a.ndim == b.ndim == 2 and len(a) == len(b) >= FEW
            and a.shape[1] == 3 and b.shape[1] == 1 and not np.may_share_memory(a, b)
            and np.can_cast(np.result_type(a, b), a.dtype, "same_kind")):
        for k in range(3):
            a[:, k] *= b[:, 0]
        return a
    a *= b
    return a


def either(which, a, b):
    """``np.where(which, a, b)``"""
    if type(which) is type(a) is type(b) is np.ndarray and which.ndim == 2 and which.shape[1] == 1:
        n = len(which)
        if n >= FEW and all(p.shape in ((3,), (n, 3)) for p in (a, b)):
            out = np.empty((n, 3), np.result_type(a, b))
            for k in range(3):
                out[:, k] = np.where(which[:, 0], a[..., k], b[..., k])
            return out
    return np.where(which, a, b)


def minus(a, b):
    """``a - b``"""
    if type(a) is np.ndarray and type(b) is np.ndarray and a.dtype.kind == b.dtype.kind == "f":
        x, y = a.shape, b.shape
        if len(x) == 2 and x[1] == 3 and x[0] >= FEW and y == (3,):
            return _each_channel(np.subtract, a, b, x[0])
        if len(x) == len(y) == 3 and x[2] == y[2] == 3 and x != y and max(x[0], y[0]) >= FEW:
            out = np.empty((*np.broadcast_shapes(x[:2], y[:2]), 3), np.result_type(a, b))
            for k in range(3):
                np.subtract(a[..., k], b[..., k], out=out[..., k])
            return out
    return a - b


def past_whole(a):
    """``a % 1``"""
    if type(a) is np.ndarray and a.dtype.kind == "f":
        return a - np.floor(a)
    return a % 1


def outer(a, b):
    """``np.multiply.outer(a, b)``"""
    if type(a) is np.ndarray and type(b) is np.ndarray and a.ndim == 1 and b.shape == (3,) and len(a) >= FEW:
        return times(a[:, None], b)
    return np.multiply.outer(a, b)


def _is_points(a):
    return type(a) is np.ndarray and a.ndim == 2 and a.shape[1] == 3 and len(a) >= FEW and a.dtype.kind == "f"


def norm(a):
    """``np.linalg.norm(a, axis=1)``"""
    if not _is_points(a) or a.dtype.char not in "fd":
        return np.linalg.norm(a, axis=1)
    x, y, z = a[:, 0], a[:, 1], a[:, 2]
    total = x * x
    total += y * y
    total += z * z
    return np.sqrt(total, out=total)


def total(a):
    """``a.sum(axis=1)``"""
    if not _is_points(a) or a.dtype.char not in "fd":
        return a.sum(axis=1)
    out = a[:, 0] + a[:, 1]
    out += a[:, 2]
    return out


def most(a):
    """``a.max(axis=1)``"""
    if not _is_points(a):
        return a.max(axis=1)
    return np.maximum(np.maximum(a[:, 0], a[:, 1]), a[:, 2])


def least(a):
    """``a.min(axis=1)``"""
    if not _is_points(a):
        return a.min(axis=1)
    return np.minimum(np.minimum(a[:, 0], a[:, 1]), a[:, 2])


HELPERS = {f"_fast_{f.__name__}": f for f in (times, dim, either, minus, past_whole, outer, norm, total, most, least)}
ALONG = {"sum": total, "max": most, "min": least}


def _plain(node):
    """A number written out, or simple sums of them: nothing to gain."""
    return isinstance(node, ast.Constant) or isinstance(node, ast.UnaryOp) and _plain(node.operand)


class _Quicker(ast.NodeTransformer):
    def _swap(self, node, stand_in, *args):
        call = ast.Call(ast.Name(f"_fast_{stand_in.__name__}", ast.Load()), list(args), [])
        return ast.copy_location(call, node)  # so an error still names the right line

    def visit_BinOp(self, node):
        self.generic_visit(node)
        a, b = node.left, node.right
        if isinstance(node.op, ast.Mod) and isinstance(b, ast.Constant) and type(b.value) in (int, float) and b.value == 1:
            return self._swap(node, past_whole, a)
        if not (_plain(a) or _plain(b)):
            if isinstance(node.op, ast.Mult):
                return self._swap(node, times, a, b)
            if isinstance(node.op, ast.Sub):
                return self._swap(node, minus, a, b)
        return node

    def visit_AugAssign(self, node):
        self.generic_visit(node)
        if isinstance(node.op, ast.Mult) and isinstance(node.target, ast.Name) and not _plain(node.value):
            name = node.target.id
            here = ast.copy_location(ast.Name(name, ast.Load()), node)
            there = ast.copy_location(ast.Name(name, ast.Store()), node)
            return ast.copy_location(ast.Assign([there], self._swap(node, dim, here, node.value)), node)
        return node

    def visit_Call(self, node):
        self.generic_visit(node)
        f = node.func
        if not isinstance(f, ast.Attribute):
            return node
        along = (len(node.keywords) == 1 and node.keywords[0].arg == "axis"
                 and isinstance(node.keywords[0].value, ast.Constant) and node.keywords[0].value.value == 1)
        name = ast.unparse(f) if isinstance(f.value, (ast.Name, ast.Attribute)) else ""
        if name == "np.linalg.norm" and along and len(node.args) == 1:
            return self._swap(node, norm, *node.args)
        if name == "np.multiply.outer" and len(node.args) == 2 and not node.keywords:
            return self._swap(node, outer, *node.args)
        if name == "np.where" and len(node.args) == 3 and not node.keywords:
            return self._swap(node, either, *node.args)
        if f.attr in ALONG and along and not node.args and not name.startswith("np."):
            return self._swap(node, ALONG[f.attr], f.value)
        return node


def quicker(source: str, name: str):
    """Compile a program with the stand-ins in place. It has to run with ``HELPERS`` among its names."""
    return compile(ast.fix_missing_locations(_Quicker().visit(ast.parse(source, name))), name, "exec")
