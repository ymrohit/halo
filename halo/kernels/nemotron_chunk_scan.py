"""Fused within-chunk Nemotron-H scan using the stock FP32 accumulation order."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _exact_fill(A, G, W, E, T: tl.constexpr, PER: tl.constexpr, COLS: tl.constexpr):
    bh = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * COLS + tl.arange(0, COLS)
    # Each column sums A[source + 1 : destination + 1] in the stock CUDA cumsum order.
    acc = tl.full((COLS,), 0.0, tl.float32)
    for i in range(T):
        a = tl.load(A + bh * T + i)
        acc = acc + tl.where(i > col, a, 0.0)
        e = tl.where(i >= col, libdevice.exp(acc), 0.0)
        tl.store(E + (bh * T + i) * T + col, e)
        g = tl.load(G + ((bh // PER) * T + i) * T + col)
        tl.store(W + (bh * T + i) * T + col, g * e)


@triton.jit
def _exact_pullback(
    G,
    E,
    DW,
    DA_BY_COL,
    DG_BY_HEAD,
    T: tl.constexpr,
    PER: tl.constexpr,
    COLS: tl.constexpr,
):
    bh = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * COLS + tl.arange(0, COLS)
    # Mirroring the reverse cumsum keeps the adjoint of this causal triangle in the same order.
    suffix = tl.full((COLS,), 0.0, tl.float32)
    for back in range(T):
        i = T - 1 - back
        off = (bh * T + i) * T + col
        e = tl.load(E + off)
        dw = tl.load(DW + off)
        g = tl.load(G + ((bh // PER) * T + i) * T + col)
        de = (dw * g) * e
        suffix = suffix + tl.where(i >= col, de, 0.0)
        tl.store(DA_BY_COL + off, tl.where(i > col, suffix, 0.0))
        tl.store(DG_BY_HEAD + off, dw * e)


class _ExactWeights(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, g):
        bh, t = a.shape
        per = bh // g.shape[0]
        w = a.new_empty((bh, t, t))
        e = torch.empty_like(w)
        col = min(32, t)
        _exact_fill[(bh, t // col)](a, g, w, e, t, per, col, enable_fp_fusion=False)
        ctx.save_for_backward(g, e)
        return w

    @staticmethod
    def backward(ctx, dw):
        g, e = ctx.saved_tensors
        bh, t, _ = e.shape
        per = bh // g.shape[0]
        col = min(32, t)
        da = torch.empty_like(e)
        dg = torch.empty_like(e)
        _exact_pullback[(bh, t // col)](g, e, dw.contiguous(), da, dg, t, per, col, enable_fp_fusion=False)
        # Stock repeat_interleave sums contiguous sibling heads in its backward.
        head_grads = dg.view(g.shape[0], per, t, t).permute(0, 2, 3, 1).contiguous()
        return da.sum(-1), head_grads.sum(-1)


class _StockDecayGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a):
        return a

    @staticmethod
    def backward(ctx, grad):
        # The native C++ broadcast-reduction selects its accumulation order from strides.
        return grad.contiguous()


def diagonal(a, b, c, x):
    """Group-shared content and stable per-head decay in the native FP32 batched GEMM layout."""
    a = _StockDecayGradient.apply(a)
    batch, chunks, size, heads, width = x.shape
    groups = b.shape[-2]
    g = torch.einsum("bclgn,bcsgn->bcgls", c, b).contiguous().view(batch * chunks * groups, size, size)
    a = a.transpose(1, 2).contiguous().view(batch * chunks * heads, size)
    w = _ExactWeights.apply(a, g)
    x = x.transpose(2, 3).reshape(batch * chunks * heads, size, width)
    return torch.bmm(w, x).view(batch, chunks, heads, size, width).transpose(2, 3)
