"""Fused Triton event-loop kernel for FLINT (Algorithm 1, Appendix C.5).

Runs the compressed event-boundary loop on GPU with FP32 state accumulation in
registers and closed-form reverse Householder gradients. Non-power-of-two logical
state widths (such as ``d_state = 192`` in the 122.5M FineWeb-Edu model) are
zero-padded internally to the next power of two without changing logical state
semantics or parameters. Falls back cleanly to PyTorch when Triton or CUDA is
unavailable.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover
    triton = None
    tl = None
    HAS_TRITON = False

NUM_WARPS = 1


if HAS_TRITON:

    @triton.jit
    def _fwd_kernel(
        h0_ptr,
        R_ptr,
        v_ptr,
        b_ptr,
        g_ptr,
        valid_ptr,
        cnt_ptr,
        S_ptr,
        E,
        D: tl.constexpr,
        K: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = tl.arange(0, D)
        S = tl.load(h0_ptr + pid * D + offs)
        tl.store(S_ptr + pid * (E + 1) * D + offs, S)
        cnt = tl.load(cnt_ptr + pid)
        for j in range(0, cnt):
            R = tl.load(R_ptr + (pid * E + j) * D + offs)
            h_pre = R * S
            h = h_pre
            for i in tl.static_range(K):
                v = tl.load(v_ptr + ((pid * E + j) * K + i) * D + offs)
                beta = tl.load(b_ptr + (pid * E + j) * K + i)
                dot = tl.sum(v * h, axis=0)
                h = h - beta * dot * v
            g = tl.load(g_ptr + pid * E + j)
            valid = tl.load(valid_ptr + pid * E + j)
            S_new = g * h + (1.0 - g) * h_pre
            S = tl.where(valid != 0, S_new, S)
            tl.store(S_ptr + (pid * (E + 1) + j + 1) * D + offs, S)
        for j in range(cnt, E):
            tl.store(S_ptr + (pid * (E + 1) + j + 1) * D + offs, S)

    @triton.jit
    def _bwd_kernel(
        R_ptr,
        v_ptr,
        b_ptr,
        g_ptr,
        valid_ptr,
        cnt_ptr,
        S_ptr,
        dS_ptr,
        dR_ptr,
        dv_ptr,
        db_ptr,
        dg_ptr,
        dh0_ptr,
        E,
        D: tl.constexpr,
        K: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = tl.arange(0, D)
        cnt = tl.load(cnt_ptr + pid)
        carry = tl.zeros([D], dtype=tl.float32)
        for jj in range(0, E - cnt):
            j = E - 1 - jj
            carry = carry + tl.load(dS_ptr + (pid * (E + 1) + j + 1) * D + offs)
        for jj in range(0, cnt):
            j = cnt - 1 - jj
            gS = carry + tl.load(dS_ptr + (pid * (E + 1) + j + 1) * D + offs)
            valid = tl.load(valid_ptr + pid * E + j)
            S_j = tl.load(S_ptr + (pid * (E + 1) + j) * D + offs)
            R = tl.load(R_ptr + (pid * E + j) * D + offs)
            g = tl.load(g_ptr + pid * E + j)
            h_pre = R * S_j
            h = h_pre
            for i in tl.static_range(K):
                v = tl.load(v_ptr + ((pid * E + j) * K + i) * D + offs)
                beta = tl.load(b_ptr + (pid * E + j) * K + i)
                h = h - beta * tl.sum(v * h, axis=0) * v
            dg = tl.sum(gS * (h - h_pre), axis=0)
            gh = g * gS
            for ii in tl.static_range(K):
                i = K - 1 - ii
                hprev = h_pre
                for t in tl.static_range(K):
                    if t < i:
                        vt = tl.load(v_ptr + ((pid * E + j) * K + t) * D + offs)
                        bt = tl.load(b_ptr + (pid * E + j) * K + t)
                        hprev = hprev - bt * tl.sum(vt * hprev, axis=0) * vt
                v = tl.load(v_ptr + ((pid * E + j) * K + i) * D + offs)
                beta = tl.load(b_ptr + (pid * E + j) * K + i)
                dot = tl.sum(v * hprev, axis=0)
                c = tl.sum(v * gh, axis=0)
                dbeta = -dot * c
                dv = -beta * (c * hprev + dot * gh)
                gh = gh - beta * c * v
                vmask = valid != 0
                tl.store(
                    dv_ptr + ((pid * E + j) * K + i) * D + offs,
                    tl.where(vmask, dv, 0.0),
                )
                tl.store(
                    db_ptr + (pid * E + j) * K + i,
                    tl.where(vmask, dbeta, 0.0),
                )
            ghpre = (1.0 - g) * gS + gh
            dR = ghpre * S_j
            carry_new = ghpre * R
            tl.store(
                dR_ptr + (pid * E + j) * D + offs,
                tl.where(valid != 0, dR, 0.0),
            )
            tl.store(dg_ptr + pid * E + j, tl.where(valid != 0, dg, 0.0))
            carry = tl.where(valid != 0, carry_new, gS)
        dh0 = carry + tl.load(dS_ptr + pid * (E + 1) * D + offs)
        tl.store(dh0_ptr + pid * D + offs, dh0)


def loop_forward(Re, v, beta, g, valid, h0):
    B, E, D = Re.shape
    K = v.shape[2]
    assert D & (D - 1) == 0 and D <= 256, f"Padded width must be power of two <= 256, got {D}"
    Re = Re.contiguous().float()
    v = v.contiguous().float()
    beta = beta.contiguous().float()
    g = g.contiguous().float()
    h0 = h0.contiguous().float()
    valid = valid.to(torch.int32).contiguous()
    cnt = valid.sum(1).to(torch.int32).contiguous()
    S = torch.empty(B, E + 1, D, device=Re.device, dtype=torch.float32)
    if E:
        _fwd_kernel[(B,)](h0, Re, v, beta, g, valid, cnt, S, E, D=D, K=K, num_warps=NUM_WARPS)
    else:
        S[:, 0] = h0
    return Re, v, beta, g, valid, cnt, S


def loop_backward(Re, v, beta, g, valid, cnt, S, dS):
    B, E, D = Re.shape
    K = v.shape[2]
    dS = dS.contiguous().float()
    dR = torch.zeros_like(Re)
    dv = torch.zeros_like(v)
    db = torch.zeros_like(beta)
    dg = torch.zeros_like(g)
    dh0 = torch.empty(B, D, device=Re.device, dtype=torch.float32)
    if E:
        _bwd_kernel[(B,)](
            Re, v, beta, g, valid, cnt, S, dS, dR, dv, db, dg, dh0, E, D=D, K=K, num_warps=NUM_WARPS
        )
    else:
        dh0.copy_(dS[:, 0])
    return dR, dv, db, dg, dh0


class FusedEventLoop(torch.autograd.Function):
    @staticmethod
    def forward(ctx, Re, v, beta, g, valid, h0):
        saved = loop_forward(Re, v, beta, g, valid, h0)
        ctx.save_for_backward(*saved)
        return saved[-1]

    @staticmethod
    def backward(ctx, dS):
        dR, dv, db, dg, dh0 = loop_backward(*ctx.saved_tensors, dS)
        return dR, dv, db, dg, None, dh0


def fused_event_loop(
    Re: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
    valid: torch.Tensor,
    h0: torch.Tensor,
) -> torch.Tensor:
    """Run the event-boundary loop with Triton on CUDA (auto-padded to power of two).

    Falls back to the pure-PyTorch event loop on CPU, when Triton is absent, or when
    the state width exceeds 256.
    """
    width = Re.shape[-1]
    if not (HAS_TRITON and Re.is_cuda and 0 < width <= 256):
        from .scan import _event_loop

        return _event_loop(Re, v, beta, g, valid, h0)

    padded = 1 << (width - 1).bit_length()
    if padded == width:
        return FusedEventLoop.apply(Re, v, beta, g, valid, h0)

    # Zero-pad v/h0 and unit-pad Re; padded coordinates stay zero and leave logical
    # dot products and gradients unchanged (Appendix C.5).
    out = FusedEventLoop.apply(
        F.pad(Re, (0, padded - width), value=1.0),
        F.pad(v, (0, padded - width)),
        beta,
        g,
        valid,
        F.pad(h0, (0, padded - width)),
    )
    return out[..., :width]
