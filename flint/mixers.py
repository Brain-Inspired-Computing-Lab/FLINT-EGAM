"""Sequence mixers for event-conditioned state tracking (Section 3.1).

All mixers map tensors of shape ``(B, L, d_model)`` causally to ``(B, L, d_model)``.

Mixers:
    - ``hh``: always-dense product of ``k`` generalized Householder factors per token
      (Appendix C.3 architectural reference).
    - ``flint``: per-token diagonal carry with gated Householder composition at fired
      events (Eqs. 2--4).
    - ``attn``: causal multi-head attention with RoPE.
    - ``fla_*``: optional published reference mixers via ``flash-linear-attention``
      (DeltaNet, Gated DeltaNet, Gated DeltaNet-2, Gated DeltaProduct, GSA).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (Appendix C.6)."""

    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.g = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.g * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


def _householder_apply(h: torch.Tensor, v: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    """Apply ``k`` generalized Householder factors sequentially (Eq. 3).

    Args:
        h: state tensor of shape ``(B, d_state)``.
        v: unit-norm reflection directions of shape ``(B, k, d_state)``.
        beta: reflection strengths in ``(0, 2)`` of shape ``(B, k)``.

    Returns:
        Transformed state ``(I - beta_k v_k v_k^T) ... (I - beta_1 v_1 v_1^T) h``.
    """
    for i in range(v.shape[1]):
        vi = v[:, i]
        h = h - beta[:, i : i + 1] * vi * (vi * h).sum(-1, keepdim=True)
    return h


def _ste(z: torch.Tensor, width: float = 1.0) -> torch.Tensor:
    """Hard threshold ``1[z > 0]`` forward with sigmoid straight-through backward (Appendix C.6)."""
    hard = (z > 0).to(z.dtype)
    soft = torch.sigmoid(z / width)
    # Parenthesized so (soft - soft.detach()) evaluates to exact 0.0 in forward.
    return hard + (soft - soft.detach())


class HouseholderMixer(nn.Module):
    """FLINT: per-token diagonal carry with gated Householder composition (Eqs. 2--4).

    When ``gated=True`` and ``pure=True``, the recurrence is:
        ``h_tilde_t = a_t * h_{t-1}``, ``a_t = tanh(W_a x_t)``
        ``H_t = H_{t,k} ... H_{t,1}``, ``H_{t,i} = I - beta_{t,i} v_{t,i} v_{t,i}^T``
        ``h_t = [(1 - g_t) I + g_t H_t] h_tilde_t``, ``g_t in {0, 1}``

    Supported ``gate_mode`` values:
        - ``"oracle"``: external binary event mask supplied at forward time.
        - ``"sthresh"``: prefix-computable shadow-state threshold gate (Eq. 10, LM default).
        - ``"thresh"``: input-only (``gate_state=False``) or true-state (``gate_state=True``) threshold.
        - ``"lif"``: leaky integrate-and-fire gate (Appendix C.2, synthetic default).
        - ``"router"``: two-layer MLP event router (Table 2 baseline).
    """

    def __init__(
        self,
        d_model: int,
        d_state: int,
        k: int,
        gated: bool = True,
        beta_bias: float = 2.0,
        pure: bool = True,
        gate_mode: str = "sthresh",
        gate_state: bool = False,
    ):
        super().__init__()
        self.k = k
        self.gated = gated
        self.pure = pure
        self.d_state = d_state
        self.gate_mode = gate_mode
        self.gate_state = gate_state

        self.w_v = nn.Linear(d_model, k * d_state)
        self.w_b = nn.Linear(d_model, k)
        self.w_o = nn.Linear(d_state, d_model)
        if not pure:
            self.w_u = nn.Linear(d_model, d_state)
        else:
            self.h0 = nn.Parameter(torch.randn(d_state) / (d_state ** 0.5))
        if gated:
            self.w_a = nn.Linear(d_model, d_state)
        nn.init.constant_(self.w_b.bias, beta_bias)

        if gate_mode == "sthresh" and gate_state:
            raise ValueError("Shadow-state gate ('sthresh') must have gate_state=False.")

        if gated and gate_mode != "oracle":
            if gate_mode == "router":
                self.w_g = nn.Sequential(
                    nn.Linear(d_model, 32), nn.GELU(), nn.Linear(32, 1)
                )
                nn.init.constant_(self.w_g[-1].bias, -0.85)
            else:
                self.w_g = nn.Linear(d_model, 1)
                nn.init.constant_(self.w_g.bias, -0.85)
            self.w_gh = nn.Linear(d_state, 1, bias=False)
            nn.init.zeros_(self.w_gh.weight)
            if gate_mode == "lif":
                self.lif_alpha = 0.9
                self.lif_theta = 1.0

        self.last_gates: torch.Tensor | None = None
        self.last_disp: torch.Tensor | None = None
        self.last_beta_max: torch.Tensor | None = None

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Sequential reference forward pass (Eqs. 2--4)."""
        B, L, _ = x.shape
        ds = self.d_state
        v = F.normalize(self.w_v(x).view(B, L, self.k, ds), dim=-1)
        beta = 2.0 * torch.sigmoid(self.w_b(x))
        u = None if self.pure else self.w_u(x)
        a = torch.tanh(self.w_a(x)) if self.gated else None
        learned = self.gated and self.gate_mode != "oracle"
        zin = self.w_g(x).squeeze(-1) if learned else None
        h = self.h0.expand(B, ds) if self.pure else x.new_zeros(B, ds)
        hs = h if (learned and self.gate_mode == "sthresh") else None
        acc = x.new_zeros(B) if (learned and self.gate_mode == "lif") else None

        outs, gates, disps = [], [], []
        for t in range(L):
            if self.gated:
                h = a[:, t] * h if self.pure else a[:, t] * h + u[:, t]
                if not learned:
                    assert mask is not None, "Oracle gate mode requires an explicit event mask."
                    g = mask[:, t].to(h.dtype)
                else:
                    z = zin[:, t]
                    if hs is not None:
                        hs = a[:, t] * hs
                        z = z + self.w_gh(hs).squeeze(-1)
                    elif self.gate_state:
                        z = z + self.w_gh(h).squeeze(-1)
                    if self.gate_mode == "lif":
                        acc = self.lif_alpha * acc + F.softplus(z)
                        g = _ste(acc - self.lif_theta)
                        acc = acc - self.lif_theta * g
                    else:
                        g = _ste(z)
                gates.append(g)
                hd = _householder_apply(h, v[:, t], beta[:, t])
                disps.append(
                    ((hd - h).norm(dim=-1) / (h.norm(dim=-1) + 1e-6)).detach()
                )
                gu = g.unsqueeze(-1)
                h = gu * hd + (1.0 - gu) * h
            else:
                h = _householder_apply(h, v[:, t], beta[:, t])
                if not self.pure:
                    h = h + u[:, t]
            outs.append(h)

        self.last_gates = torch.stack(gates, 1) if gates else None
        self.last_disp = torch.stack(disps, 1) if disps else None
        self.last_beta_max = beta.max(-1).values.detach() if gates else None
        return self.w_o(torch.stack(outs, 1))


class AttnMixer(nn.Module):
    """Causal multi-head self-attention with RoPE."""

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__()
        self.h = n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.o = nn.Linear(d_model, d_model)

    @staticmethod
    def _rope(x: torch.Tensor) -> torch.Tensor:
        _, _, L, D = x.shape
        half = D // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=x.device) / half
        )
        t = torch.arange(L, device=x.device)
        ang = t[:, None] * freqs[None, :]
        cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
        x1, x2 = x[..., :half], x[..., half:]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        B, L, d = x.shape
        q, k, v = self.qkv(x).chunk(3, -1)
        q = self._rope(q.view(B, L, self.h, -1).transpose(1, 2))
        k = self._rope(k.view(B, L, self.h, -1).transpose(1, 2))
        v = v.view(B, L, self.h, -1).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o(y.transpose(1, 2).reshape(B, L, d))


class FlaMixer(nn.Module):
    """Optional wrapper for published mixers from ``flash-linear-attention``.

    Supported ``kind`` values:
        - ``fla_deltanet``: DeltaNet
        - ``fla_gdn``: Gated DeltaNet
        - ``fla_gdn2``: Gated DeltaNet-2
        - ``fla_gdp``: Gated DeltaProduct (``k`` Householder factors)
        - ``fla_gsa``: Gated Slot Attention
    """

    def __init__(
        self,
        kind: str,
        d_model: int,
        k: int = 2,
        num_heads: int = 4,
        head_dim: int | None = None,
        short_conv: bool = False,
        layer_idx: int | None = None,
    ):
        super().__init__()
        import fla.layers as fla_layers

        common = dict(use_short_conv=short_conv, allow_neg_eigval=True)
        hd = head_dim or (d_model // num_heads)
        if kind == "fla_deltanet":
            self.m = fla_layers.DeltaNet(
                hidden_size=d_model, num_heads=num_heads, expand_k=1.0, expand_v=1.0, **common
            )
        elif kind == "fla_gdn":
            self.m = fla_layers.GatedDeltaNet(
                hidden_size=d_model, head_dim=hd, num_heads=num_heads, expand_v=1, **common
            )
        elif kind == "fla_gdn2":
            self.m = fla_layers.GatedDeltaNet2(
                hidden_size=d_model, head_dim=hd, num_heads=num_heads, expand_v=1.0, **common
            )
        elif kind == "fla_gdp":
            self.m = fla_layers.GatedDeltaProduct(
                hidden_size=d_model,
                head_dim=hd,
                num_heads=num_heads,
                expand_v=1,
                num_householder=k,
                **common,
            )
        elif kind == "fla_gsa":
            self.m = fla_layers.GatedSlotAttention(
                hidden_size=d_model,
                num_heads=num_heads,
                use_short_conv=short_conv,
                layer_idx=layer_idx,
            )
        else:
            raise ValueError(f"Unknown FLA mixer kind: {kind}")

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        if x.is_cuda:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y = self.m(x)[0]
        else:
            y = self.m(x)[0]
        return y.to(x.dtype)


def make_mixer(
    kind: str,
    d_model: int,
    d_state: int,
    k: int,
    beta_bias: float = 2.0,
    pure: bool = True,
    gate_mode: str = "oracle",
    gate_state: bool = True,
) -> nn.Module:
    if kind.startswith("fla_"):
        return FlaMixer(kind, d_model, k=k, num_heads=2)
    if kind == "hh":
        return HouseholderMixer(
            d_model, d_state, k, gated=False, beta_bias=beta_bias, pure=pure
        )
    if kind == "flint":
        return HouseholderMixer(
            d_model,
            d_state,
            k,
            gated=True,
            beta_bias=beta_bias,
            pure=pure,
            gate_mode=gate_mode,
            gate_state=gate_state,
        )
    if kind == "attn":
        return AttnMixer(d_model)
    raise ValueError(f"Unknown mixer kind: {kind}")


class Block(nn.Module):
    """Pre-norm residual block used in synthetic state-tracking experiments (Section 5.2)."""

    def __init__(
        self,
        kind: str,
        d_model: int,
        d_state: int,
        k: int,
        beta_bias: float = 2.0,
        pure: bool = True,
        gate_mode: str = "oracle",
        gate_state: bool = True,
    ):
        super().__init__()
        self.n1 = RMSNorm(d_model)
        self.n2 = RMSNorm(d_model)
        self.mixer = make_mixer(
            kind, d_model, d_state, k, beta_bias, pure, gate_mode, gate_state
        )
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.mixer(self.n1(x), mask)
        return x + self.mlp(self.n2(x))


class GroupModel(nn.Module):
    """Sequence model for finite-group word-problem state tracking (Table 2, Appendix D.1)."""

    def __init__(
        self,
        vocab: int,
        kind: str = "flint",
        n_layers: int = 1,
        d_model: int = 128,
        d_state: int = 64,
        k: int = 4,
        beta_bias: float = 2.0,
        pure: bool = True,
        gate_mode: str = "lif",
        gate_state: bool = True,
    ):
        super().__init__()
        self.emb = nn.Embedding(vocab, d_model)
        self.blocks = nn.ModuleList(
            Block(kind, d_model, d_state, k, beta_bias, pure, gate_mode, gate_state)
            for _ in range(n_layers)
        )
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab)

    def gates(self) -> torch.Tensor | None:
        """Return ``(B, L)`` STE event gates of the first gated mixer, or ``None``."""
        for b in self.blocks:
            g = getattr(b.mixer, "last_gates", None)
            if g is not None:
                return g
        return None

    def forward(
        self,
        tokens: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.emb(tokens)
        for b in self.blocks:
            x = b(x, mask)
        return self.head(self.norm(x))
