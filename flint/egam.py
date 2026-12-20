"""EGAM: Event-Gated Associative Memory (Section 3.2, Section 4.2, Appendix B.2, Appendix D.3).

A fixed-size content-addressable store using fixed random binary slot addresses,
popcount/Hamming addressing, gated additive (or erase-then-write) updates, and
normalized binary reads.

Two exact schedules evaluate the same semantics (verified by ``check_schedule_equivalence``):
    - Parallel training schedule (``forward``, Eq. 15): causal contraction over values.
    - Recurrent streaming schedule (``forward_recurrent``, Eqs. 7--9): constant
      ``N * (d_v + 1)`` state independent of context length ``L``.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class _STEThreshold(torch.autograd.Function):
    """Hard threshold ``1[x >= 0]`` forward with scaled arctangent surrogate backward (Appendix C.6)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: float) -> torch.Tensor:
        ctx.save_for_backward(x)
        ctx.scale = scale
        return (x >= 0).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (x,) = ctx.saved_tensors
        u = x / ctx.scale
        return grad_out * (1.0 / (1.0 + (math.pi * u) ** 2)) / ctx.scale, None


def _binarize(z: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    """Binarize ``z`` to ``{0, 1}`` with arctangent surrogate derivative of width ``scale``."""
    return _STEThreshold.apply(z, scale)


def _normal_quantile(p: float) -> float:
    """Inverse standard normal CDF (Acklam's rational approximation)."""
    if not 0.0 < p < 1.0:
        raise ValueError(f"p must be in (0, 1), got {p}")
    a = [
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    ]
    b = [
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    ]
    c = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    ]
    d = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    ]
    pl = 0.02425
    if p < pl:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p > 1.0 - pl:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    q = p - 0.5
    r = q * q
    return (
        (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
        * q
        / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    )


class _EventGate(nn.Module):
    """Input-local write admission gate (Section 3.3, Appendix C.6).

    Computes local running energy ``mu_t`` (window 5) and first-order difference
    ``Delta_t = |x_t - x_{t-1}|``, projects ``[mu_t; Delta_t]`` to a scalar logit,
    and outputs a binary decision with sigmoid straight-through backward.
    """

    def __init__(self, d_model: int, window: int = 5, tau: float = 0.5):
        super().__init__()
        self.window = window
        self.proj = nn.Linear(2 * d_model, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.constant_(self.proj.bias, 1.0)
        self.register_buffer("tau", torch.tensor(float(tau)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e = (x * x).transpose(1, 2)
        e = F.avg_pool1d(F.pad(e, (self.window - 1, 0)), self.window, 1).transpose(1, 2)
        d = torch.zeros_like(x)
        d[:, 1:] = (x[:, 1:] - x[:, :-1]).abs()
        p = torch.sigmoid(self.proj(torch.cat([e, d], dim=-1)).squeeze(-1))
        hard = (p >= self.tau).to(x.dtype)
        return hard + (p - p.detach()) if self.training else hard


class EGAM(nn.Module):
    """Event-Gated Associative Memory (Section 3.2, Eqs. 7--9).

    Args:
        d_model: residual stream width.
        n_slots: number of fixed-address memory slots ``N`` (default 256).
        d_key: binary key/address bit width ``d_k`` (default 128).
        d_val: value vector width ``d_v`` (defaults to ``d_model``).
        activation_frac: target address activation fraction (default 0.05).
        gate: enable learned input-local write admission gate.
        key_conv: causal depthwise convolution kernel width on write-key path (default 2,
            initialized as a one-token shift to bind adjacent key-value pairs).
        spiking_read: standardize and binarize read vector so output projection uses
            column additions only (Eq. 9).
        write_rule: ``"add"`` (additive writes, Eq. 7) or ``"erase"`` (erase-then-write
            replacement for rebinding, Appendix D.3 Eq. 23).
        leak_log2: integer ``k`` for dyadic shift-subtract leak ``lambda = 1 - 2^{-k}``
            (LM default: ``8`` -> ``255/256``), or ``None`` for non-leaky (``lambda = 1``).
        read: ``"slot"`` (per-slot normalized average over occupied matches, Eq. 8, LM default)
            or ``"pool"`` (pooled count-weighted average, synthetic recall).
    """

    def __init__(
        self,
        d_model: int,
        n_slots: int = 256,
        d_key: int = 128,
        d_val: int | None = None,
        activation_frac: float = 0.05,
        gate: bool = True,
        key_conv: int = 2,
        spiking_read: bool = True,
        write_rule: str = "add",
        leak_log2: int | None = 8,
        read: str = "slot",
    ):
        super().__init__()
        if write_rule not in ("add", "erase"):
            raise ValueError(f"Unsupported write_rule: {write_rule}")
        if read not in ("slot", "pool"):
            raise ValueError(f"Unsupported read mode: {read}")
        if write_rule == "erase" and (leak_log2 is not None or read != "pool"):
            raise ValueError("write_rule='erase' requires leak_log2=None and read='pool'.")

        d_val = d_val or d_model
        self.write_rule = write_rule
        self.n_slots = n_slots
        self.d_key = d_key
        self.d_val = d_val
        self.leak = None if leak_log2 is None else 1.0 - 2.0 ** (-leak_log2)
        self.read = read
        self._masks: dict[tuple, torch.Tensor] = {}

        # Two-tap causal depthwise conv initialized as a pure one-token shift.
        self.key_conv = nn.Conv1d(
            d_model, d_model, key_conv, groups=d_model, padding=key_conv - 1, bias=False
        )
        with torch.no_grad():
            self.key_conv.weight.zero_()
            self.key_conv.weight[:, 0, 0] = 1.0

        # Tied key/query projection (Section 3.2).
        self.to_key = nn.Linear(d_model, d_key, bias=True)
        self.to_query = self.to_key
        self.to_val = nn.Linear(d_model, d_val, bias=False)
        self.out = nn.Linear(d_val, d_model, bias=False)

        # Immutable random binary address codebook.
        self.register_buffer("addr", (torch.rand(n_slots, d_key) < 0.5).float())

        z = _normal_quantile(1.0 - activation_frac)
        theta = 0.5 * d_key + z * 0.5 * math.sqrt(d_key)
        self.register_buffer("theta", torch.tensor(theta))
        self.overlap_scale = 0.5 * math.sqrt(d_key)

        self.gate = _EventGate(d_model) if gate else None
        self.write_rate: torch.Tensor | None = None
        self.last_write_gate: torch.Tensor | None = None

        self.spiking_read = spiking_read
        if spiking_read:
            self.read_scale = nn.Parameter(torch.ones(1))
            self.read_bias = nn.Parameter(torch.zeros(1))

    @property
    def _use_slot_or_leak(self) -> bool:
        return self.leak is not None or self.read == "slot"

    def _read_out(self, r: torch.Tensor, matched: torch.Tensor | None = None) -> torch.Tensor:
        if not self.spiking_read:
            return r
        r = (r - r.mean(dim=-1, keepdim=True)) / (r.std(dim=-1, keepdim=True) + 1e-5)
        out = _binarize(r * self.read_scale + self.read_bias)
        if matched is not None:
            out = out * matched
        return out

    def _key_input(self, x: torch.Tensor) -> torch.Tensor:
        L = x.shape[1]
        return self.key_conv(x.transpose(1, 2))[..., :L].transpose(1, 2)

    def _activate(self, code: torch.Tensor) -> torch.Tensor:
        overlap = code @ self.addr.t() + (1.0 - code) @ (1.0 - self.addr).t()
        return _binarize(overlap - self.theta, self.overlap_scale)

    def _codes(self, x: torch.Tensor):
        B, L, _ = x.shape
        Aw = self._activate(_binarize(self.to_key(self._key_input(x))))
        Ar = self._activate(_binarize(self.to_query(x)))
        v = self.to_val(x)
        g = self.gate(x) if self.gate is not None else x.new_ones(B, L)
        self.write_rate = g.mean()
        return Aw, Ar, v, g

    def _mask(self, L: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        key = (L, dtype, device)
        if key not in self._masks:
            m = torch.ones(L, L, device=device, dtype=torch.float32).tril()
            if self.leak is not None:
                t = torch.arange(L, device=device, dtype=torch.float32)
                m = m * (self.leak ** (t[:, None] - t[None, :]).clamp_min(0))
            self._masks[key] = m.to(dtype)
        return self._masks[key]

    @staticmethod
    def _apply_override(A: torch.Tensor, over: torch.Tensor | None) -> torch.Tensor:
        if over is None:
            return A
        m = (over.sum(-1, keepdim=True) > 0).to(A.dtype)
        return (1.0 - m) * A + m * over.to(A.dtype)

    def forward(
        self,
        x: torch.Tensor,
        write_mask: torch.Tensor | None = None,
        aw_over: torch.Tensor | None = None,
        ar_over: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Parallel training schedule (Eq. 15)."""
        B, L, _ = x.shape
        Aw, Ar, v, g = self._codes(x)
        if write_mask is not None:
            g = write_mask.to(g.dtype)
            self.write_rate = g.mean()
        self.last_write_gate = g.detach()

        if self._use_slot_or_leak:
            assert aw_over is None and ar_over is None
            mask = self._mask(L, Aw.dtype, x.device)
            if self.read == "slot":
                gw = Aw * g.unsqueeze(-1)
                cnt = torch.einsum("ts,bsn->btn", mask, gw)
                occ = (cnt > 0).to(Ar.dtype)
                Arq = Ar * occ / cnt.clamp_min(1.0)
                den = (Ar * occ).sum(-1, keepdim=True)
            else:
                Arq, den = Ar, None
            S = (Arq @ Aw.transpose(1, 2)) * mask * g.unsqueeze(1)
            num = S @ v
            if den is None:
                den = S.sum(dim=-1, keepdim=True)
            matched = (den > 0).to(num.dtype)
            return self.out(self._read_out(num / den.clamp_min(1.0).detach(), matched))

        Aw = self._apply_override(Aw, aw_over)
        Ar = self._apply_override(Ar, ar_over)

        S = (Ar @ Aw.transpose(1, 2)) * torch.ones(L, L, device=x.device, dtype=Aw.dtype).tril()
        S = S * g.unsqueeze(1)

        if self.write_rule == "add":
            num = S @ v
            hits = S.sum(dim=-1, keepdim=True)
            den = hits.clamp_min(1.0).detach()
            return self.out(self._read_out(num / den, (hits > 0).to(num.dtype)))

        # Erase-then-write (Appendix D.3, Eq. 23): exact last-writer-wins forward,
        # additive surrogate backward.
        with torch.no_grad():
            gw = (g.unsqueeze(-1) * Aw).detach()
            c_inc = gw.cumsum(dim=1)
            occ_inc = (c_inc > 0).to(v.dtype)
            den_r = (Ar.detach() * occ_inc).sum(-1, keepdim=True)
            matched = (den_r > 0).to(v.dtype)
            den = den_r.clamp_min(1.0)

            step = torch.arange(1, L + 1, device=x.device, dtype=v.dtype).view(1, L, 1)
            last = (gw * step).cummax(dim=1).values.long()
            N = v.new_zeros(B, L, L + 1)
            N.scatter_add_(2, last, Ar.detach() * (last > 0).to(v.dtype))
            N = N[..., 1:]
        num_soft = S @ v
        num = (N @ v).detach() + (num_soft - num_soft.detach())
        return self.out(self._read_out(num / den, matched))

    @torch.no_grad()
    def forward_recurrent(
        self,
        x: torch.Tensor,
        write_mask: torch.Tensor | None = None,
        aw_over: torch.Tensor | None = None,
        ar_over: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Streaming recurrent schedule with ``O(N * (d_v + 1))`` state (Eqs. 7--9)."""
        B, L, _ = x.shape
        Aw, Ar, v, g = self._codes(x)
        if write_mask is not None:
            g = write_mask.to(g.dtype)
            self.write_rate = g.mean()

        if self._use_slot_or_leak:
            assert aw_over is None and ar_over is None
            lam = 1.0 if self.leak is None else self.leak
            mem = x.new_zeros(B, self.n_slots, self.d_val)
            cnt = x.new_zeros(B, self.n_slots)
            out = x.new_zeros(B, L, self.d_val)
            matched = x.new_zeros(B, L, 1)
            for t in range(L):
                aw = Aw[:, t] * g[:, t].unsqueeze(-1)
                mem = lam * mem + aw.unsqueeze(-1) * v[:, t].unsqueeze(1)
                cnt = lam * cnt + aw
                ar = Ar[:, t]
                if self.read == "slot":
                    occ = (cnt > 0).to(ar.dtype)
                    avg = mem / cnt.clamp_min(1.0).unsqueeze(-1)
                    num = ((ar * occ).unsqueeze(-1) * avg).sum(dim=1)
                    hit = (ar * occ).sum(dim=-1, keepdim=True)
                else:
                    num = (ar.unsqueeze(-1) * mem).sum(dim=1)
                    hit = (ar * cnt).sum(dim=-1, keepdim=True)
                out[:, t] = num / hit.clamp_min(1.0)
                matched[:, t] = (hit > 0).to(num.dtype)
            return self.out(self._read_out(out, matched))

        Aw = self._apply_override(Aw, aw_over)
        Ar = self._apply_override(Ar, ar_over)
        mem = x.new_zeros(B, self.n_slots, self.d_val)
        cnt = x.new_zeros(B, self.n_slots)
        out = x.new_zeros(B, L, self.d_val)
        matched = x.new_zeros(B, L, 1)
        for t in range(L):
            aw = Aw[:, t] * g[:, t].unsqueeze(-1)
            if self.write_rule == "add":
                mem = mem + aw.unsqueeze(-1) * v[:, t].unsqueeze(1)
                cnt = cnt + aw
            else:
                mem = mem + aw.unsqueeze(-1) * (v[:, t].unsqueeze(1) - mem)
                cnt = torch.maximum(cnt, aw)
            ar = Ar[:, t]
            num = (ar.unsqueeze(-1) * mem).sum(dim=1)
            hit = (ar * cnt).sum(dim=-1, keepdim=True)
            out[:, t] = num / hit.clamp_min(1.0)
            matched[:, t] = (hit > 0).to(num.dtype)
        return self.out(self._read_out(out, matched))

    def state_elements(self) -> int:
        """Persistent task-state element count ``N * (d_v + 1)`` (Eq. 18)."""
        return self.n_slots * (self.d_val + 1)


def write_rates(model: nn.Module) -> list[torch.Tensor]:
    """Return every EGAM write rate recorded by the latest forward pass."""
    return [
        m.write_rate
        for m in model.modules()
        if isinstance(m, EGAM) and m.write_rate is not None
    ]


def write_rate_penalty(
    model: nn.Module,
    target: float = 0.05,
    floor: bool = True,
) -> torch.Tensor | float:
    """Per-layer EGAM write-rate regularizer (Eq. 11).

    With ``floor=True`` (LM default), penalizes only write starvation below ``target``:
        ``mean_l(max(0, 1 - g_bar^w_l / target)^2)``.
    """
    rates = write_rates(model)
    if not rates:
        return 0.0
    r = torch.stack(rates)
    if floor:
        return (torch.relu(1.0 - r / float(target)) ** 2).mean()
    return ((r - float(target)) ** 2).mean()


@torch.no_grad()
def check_schedule_equivalence(module: EGAM, x: torch.Tensor) -> float:
    """Return max absolute difference between parallel and recurrent EGAM schedules."""
    was_training = module.training
    module.eval()
    diff = (module(x) - module.forward_recurrent(x)).abs().max().item()
    module.train(was_training)
    return diff
