"""Exact event-boundary execution for FLINT (Section 4.1, Algorithm 1, Eq. 12).

Between fired events the FLINT recurrence is purely diagonal, so inter-event
segments fold into parallel prefix products (in log-magnitude + sign-parity
space, Appendix C.6), and Householder reflections execute only at the ``E``
fired event boundaries. During inference (or with oracle/fixed gates), both
projections and reflections are evaluated at event positions only (``event_only=True``).
During learned-gate training, counterfactual reflections at unfired positions are
evaluated to supply the straight-through gate gradient (Eq. 14).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .mixers import HouseholderMixer, _householder_apply, _ste

DEFAULT_MODE: str | None = None   # None | "fused"
FULL_LOOP: str = "eager"          # "eager" | "fused"
CF_COMPILE: bool = False
GLUE_COMPILE: bool = False
EVENT_BUCKET: int = 32
_CACHE: dict[str, object] = {}


def configure_fast(enable: bool = True, compile_ops: bool = True) -> None:
    """Enable/disable fused Triton event loop and ``torch.compile`` glue paths."""
    global DEFAULT_MODE, FULL_LOOP, CF_COMPILE, GLUE_COMPILE
    if enable:
        DEFAULT_MODE = "fused"
        FULL_LOOP = "fused"
        CF_COMPILE = compile_ops
        GLUE_COMPILE = compile_ops
    else:
        DEFAULT_MODE = None
        FULL_LOOP = "eager"
        CF_COMPILE = False
        GLUE_COMPILE = False


def _gate_tensor(
    mixer: HouseholderMixer,
    x: torch.Tensor,
    mask: torch.Tensor | None,
) -> torch.Tensor:
    """Compute ``(B, L)`` hard/STE event gates before scanning the composition state."""
    B, L, _ = x.shape
    if mixer.gate_mode == "oracle":
        assert mask is not None, "Oracle gate mode requires an explicit event mask."
        return mask.to(x.dtype)
    if mixer.gate_state:
        raise NotImplementedError(
            "True-state gates depend on the evolving reflected state and must run sequentially."
        )
    z = mixer.w_g(x).squeeze(-1)
    if mixer.gate_mode in ("thresh", "router"):
        return _ste(z)
    if mixer.gate_mode == "sthresh":
        # Shadow-state gate (Eq. 10): diagonal-only prefix product in log-magnitude + parity form.
        a = torch.tanh(mixer.w_a(x))
        lp = torch.cumsum(torch.log(a.abs().clamp_min(1e-30)), dim=1)
        par = torch.cumsum((a < 0).to(torch.int32), dim=1, dtype=torch.int32) % 2
        hs = (1.0 - 2.0 * par.to(x.dtype)) * torch.exp(lp) * mixer.h0
        return _ste(z + mixer.w_gh(hs).squeeze(-1))
    if mixer.gate_mode == "lif":
        acc = x.new_zeros(B)
        gs = []
        for t in range(L):
            acc = mixer.lif_alpha * acc + F.softplus(z[:, t])
            g = _ste(acc - mixer.lif_theta)
            acc = acc - mixer.lif_theta * g
            gs.append(g)
        return torch.stack(gs, 1)
    raise ValueError(f"Unsupported gate_mode: {mixer.gate_mode}")


def _event_loop(
    Re: torch.Tensor,
    ve: torch.Tensor,
    be: torch.Tensor,
    ge: torch.Tensor,
    valid: torch.Tensor,
    h0: torch.Tensor,
) -> torch.Tensor:
    """Pure-PyTorch event-boundary traversal over the compressed event chain (Algorithm 1)."""
    S = h0
    outs = [h0]
    for j in range(Re.shape[1]):
        h_pre = Re[:, j] * S
        hd = _householder_apply(h_pre, ve[:, j], be[:, j])
        gj = ge[:, j].unsqueeze(-1)
        S_new = gj * hd + (1.0 - gj) * h_pre
        S = torch.where(valid[:, j].unsqueeze(-1), S_new, S)
        outs.append(S)
    return torch.stack(outs, 1)


def _counterfactual(
    h_pre: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate counterfactual reflections at all tokens for gate-surrogate gradients (Eq. 14)."""
    B, L, ds = h_pre.shape
    k = v.shape[2]
    hd = _householder_apply(
        h_pre.reshape(B * L, ds),
        v.reshape(B * L, k, ds),
        beta.reshape(B * L, k),
    ).view(B, L, ds)
    gu = g.unsqueeze(-1)
    out = gu * hd + (1.0 - gu) * h_pre
    disp = (hd - h_pre).norm(dim=-1) / (h_pre.norm(dim=-1) + 1e-6)
    return out, disp


def _glue_pre(
    a: torch.Tensor,
    gh: torch.Tensor,
    emax: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute segment-relative diagonal products ``R``, prior event counts ``n``, and event indices."""
    B, L, ds = a.shape
    lp = torch.cumsum(torch.log(a.abs().clamp_min(1e-30)), dim=1)
    sp = torch.cumsum((a < 0).to(torch.int32), dim=1, dtype=torch.int32)
    n = torch.cumsum(gh.to(torch.long), dim=1) - gh.to(torch.long)
    pos = torch.argsort((~gh).to(torch.long), dim=1, stable=True)
    prev_j = (n - 1).clamp_min(0)
    prev_pos = pos.gather(1, prev_j)
    has_prev = n > 0
    idx = prev_pos.unsqueeze(-1).expand(B, L, ds)
    lp_prev = torch.where(has_prev.unsqueeze(-1), lp.gather(1, idx), torch.zeros_like(lp))
    sp_prev = torch.where(has_prev.unsqueeze(-1), sp.gather(1, idx), torch.zeros_like(sp))
    sign = 1.0 - 2.0 * ((sp - sp_prev) % 2).to(a.dtype)
    R = sign * torch.exp(lp - lp_prev)
    return R, n, pos[:, :emax]


def _glue_post(
    R: torch.Tensor,
    S_all: torch.Tensor,
    n: torch.Tensor,
    pe: torch.Tensor | None,
    ecount: torch.Tensor,
    emax: int,
    event_only: bool,
) -> torch.Tensor:
    """Reconstruct all token states ``h_t`` in parallel (Eq. 12)."""
    B, L, ds = R.shape
    S_base = S_all.gather(1, n.unsqueeze(-1).expand(B, L, ds))
    h_pre = R * S_base
    if not event_only or not emax:
        return h_pre
    assert pe is not None
    idx = pe.unsqueeze(-1).expand(B, emax, ds)
    valid = (torch.arange(emax, device=R.device).unsqueeze(0) < ecount.unsqueeze(1)).unsqueeze(-1)
    src = torch.where(valid, S_all[:, 1 : emax + 1], h_pre.gather(1, idx))
    return h_pre.scatter(1, idx, src)


def _get_cf_fn():
    if CF_COMPILE:
        if "cf" not in _CACHE:
            _CACHE["cf"] = torch.compile(_counterfactual, dynamic=False)
        return _CACHE["cf"]
    return _counterfactual


def _get_glue_fns():
    if GLUE_COMPILE:
        if "pre" not in _CACHE:
            _CACHE["pre"] = torch.compile(_glue_pre, dynamic=False)
            _CACHE["post"] = torch.compile(_glue_post, dynamic=False)
        return _CACHE["pre"], _CACHE["post"]
    return _glue_pre, _glue_post


def scan_forward(
    mixer: HouseholderMixer,
    x: torch.Tensor,
    mask: torch.Tensor | None = None,
    gates: torch.Tensor | None = None,
    event_only: bool | None = None,
    fused: bool | None = None,
) -> torch.Tensor:
    """Exact event-boundary forward pass for ``HouseholderMixer`` (Algorithm 1).

    Produces outputs algebraically identical to ``HouseholderMixer.forward`` while
    restricting sequential traversal to the ``E`` fired event boundaries.
    """
    assert mixer.gated and mixer.pure, "Event-boundary scan requires gated=True, pure=True."
    B, L, _ = x.shape
    ds, k = mixer.d_state, mixer.k
    a = torch.tanh(mixer.w_a(x))
    g = gates if gates is not None else _gate_tensor(mixer, x, mask)
    gh = g > 0.5

    if event_only is None:
        event_only = (
            mixer.gate_mode == "oracle"
            or not torch.is_grad_enabled()
            or (gates is not None and not gates.requires_grad)
        )

    use_fused = (
        fused if fused is not None else (DEFAULT_MODE == "fused" if event_only else FULL_LOOP == "fused")
    ) and x.is_cuda

    ecount = gh.sum(1)
    emax = int(ecount.max().item()) if L else 0
    if emax and GLUE_COMPILE:
        emax = min(L, -(-emax // EVENT_BUCKET) * EVENT_BUCKET)

    glue_pre, glue_post = _get_glue_fns()
    R, n, pos_e = glue_pre(a, gh, emax)
    h0 = mixer.h0.unsqueeze(0).expand(B, ds).contiguous()

    if event_only:
        E = emax
        pe = pos_e
        xe = x.gather(1, pe.unsqueeze(-1).expand(B, E, x.shape[-1]))
        v = F.normalize(mixer.w_v(xe).view(B, E, k, ds), dim=-1)
        beta = 2.0 * torch.sigmoid(mixer.w_b(xe))
        Re = R.gather(1, pe.unsqueeze(-1).expand(B, E, ds))
        ge = g.gather(1, pe)
        valid = torch.arange(E, device=x.device).unsqueeze(0) < ecount.unsqueeze(1)
        if use_fused:
            from .fused import fused_event_loop as loop
        else:
            loop = _event_loop
        S_all = loop(Re, v, beta, ge, valid, h0)
    else:
        v = F.normalize(mixer.w_v(x).view(B, L, k, ds), dim=-1)
        beta = 2.0 * torch.sigmoid(mixer.w_b(x))
        if emax:
            pe = pos_e
            Re = R.gather(1, pe.unsqueeze(-1).expand(B, emax, ds))
            ve = v.gather(1, pe[:, :, None, None].expand(B, emax, k, ds))
            be = beta.gather(1, pe.unsqueeze(-1).expand(B, emax, k))
            ge = g.gather(1, pe)
            valid = torch.arange(emax, device=x.device).unsqueeze(0) < ecount.unsqueeze(1)
            if use_fused:
                from .fused import fused_event_loop as loop
            else:
                loop = _event_loop
            S_all = loop(Re, ve, be, ge, valid, h0)
        else:
            S_all = h0.unsqueeze(1)

    mixer.last_gates = g
    if event_only:
        out = glue_post(R, S_all, n, pos_e, ecount, emax, True)
        mixer.last_disp = None
        mixer.last_beta_max = None
        return mixer.w_o(out.to(x.dtype))

    h_pre = glue_post(R, S_all, n, None, ecount, 0, False)
    out, disp = _get_cf_fn()(h_pre, v, beta, g)
    mixer.last_disp = disp.detach()
    mixer.last_beta_max = beta.max(-1).values.detach()
    return mixer.w_o(out.to(x.dtype))
