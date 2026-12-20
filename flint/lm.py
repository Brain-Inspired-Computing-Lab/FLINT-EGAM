"""Language-model stack combining PDiag, FLINT, EGAM, and GELU MLP (Section 3, Appendix C.4--C.5).

Each block applies successive pre-norm residual updates (Figure 1a):
    - ``diag``:     x + PDiag(x)                          + MLP
    - ``flint``:    x + PDiag(x) + FLINT(x)               + MLP
    - ``egam``:     x + PDiag(x) + EGAM(x)                + MLP
    - ``combined``: x + PDiag(x) + FLINT(x) + EGAM(x)     + MLP
    - ``attn``:     x + PDiag(x) + Attention(x)           + MLP
    - ``fla_*``:    x + PDiag(x) + PublishedMixer(x)      + MLP

Paper presets (Appendix C.4 and C.5):
    - ``"wikitext"``: 8 layers, d_model=512, d_state=128, k=2, EGAM (256 slots, 128-bit keys,
      512-dim values, leak 255/256, per-slot normalized read), ~50.72M parameters.
    - ``"fineweb"``: 12 layers, d_model=768, d_state=192, k=2, EGAM (256 slots, 128-bit keys,
      768-dim values, leak 255/256, per-slot normalized read), ~122.54M parameters.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .egam import EGAM
from .mixers import AttnMixer, FlaMixer, HouseholderMixer, RMSNorm
from .scan import scan_forward

DEFAULT_EGAM_LM_KW: dict[str, object] = dict(
    n_slots=256,
    d_key=128,
    activation_frac=0.05,
    spiking_read=True,
    leak_log2=8,
    read="slot",
    write_rule="add",
)

LM_PRESETS: dict[str, dict[str, object]] = {
    "wikitext": dict(
        vocab=50257,
        d_model=512,
        n_layers=8,
        d_state=128,
        k=2,
        mlp_hidden=2016,
        egam_kw=dict(DEFAULT_EGAM_LM_KW),
    ),
    "fineweb": dict(
        vocab=50257,
        d_model=768,
        n_layers=12,
        d_state=192,
        k=2,
        mlp_hidden=3040,
        egam_kw=dict(DEFAULT_EGAM_LM_KW),
    ),
}


class PDiagMixer(nn.Module):
    """Chunked-parallel diagonal additive branch (Eq. 1, Appendix C.6).

    Computes ``p_t = sigmoid(W_a x_t + b_a) * p_{t-1} + (W_u x_t + b_u)``,
    ``y_t = W_o p_t + b_o``, with ``p_0 = 0``, using 32-token chunks.
    """

    def __init__(self, d_model: int, d_state: int, chunk: int = 32):
        super().__init__()
        self.chunk = chunk
        self.w_a = nn.Linear(d_model, d_state)
        self.w_u = nn.Linear(d_model, d_state)
        self.w_o = nn.Linear(d_state, d_model)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        B, L, _ = x.shape
        C = self.chunk
        a = torch.sigmoid(self.w_a(x)).float()
        u = self.w_u(x).float()
        ds = a.shape[-1]
        pad = (C - L % C) % C
        if pad:
            a = F.pad(a, (0, 0, 0, pad), value=1.0)
            u = F.pad(u, (0, 0, 0, pad))
        N = a.shape[1] // C
        a = a.view(B, N, C, ds)
        u = u.view(B, N, C, ds)
        la = torch.log(a.clamp_min(1e-30))
        tril = torch.ones(C, C, device=x.device, dtype=torch.bool).tril()
        ninf = torch.tensor(float("-inf"), device=x.device)
        carry = u.new_zeros(B, ds)
        outs = []
        for c in range(N):
            cs = la[:, c].cumsum(dim=1)
            d = torch.where(tril.view(1, C, C, 1), cs.unsqueeze(2) - cs.unsqueeze(1), ninf)
            W = torch.exp(d)
            h = torch.einsum("btsd,bsd->btd", W, u[:, c])
            h = h + torch.exp(cs) * carry.unsqueeze(1)
            carry = h[:, -1]
            outs.append(h)
        h = torch.cat(outs, dim=1)[:, :L]
        return self.w_o(h.to(x.dtype))


class LMBlock(nn.Module):
    """Cumulative pre-norm residual language-model block (Figure 1a)."""

    def __init__(
        self,
        arm: str,
        d_model: int,
        d_state: int,
        k: int,
        mlp_hidden: int,
        fla_kw: dict | None = None,
        egam_kw: dict | None = None,
        layer_idx: int = 0,
    ):
        super().__init__()
        if not (arm in ("diag", "flint", "combined", "attn", "egam") or arm.startswith("fla_")):
            raise ValueError(f"Unknown arm: {arm}")
        self.arm = arm
        self.nd = RMSNorm(d_model)
        self.pdiag = PDiagMixer(d_model, d_state)

        if arm in ("flint", "combined"):
            self.nf = RMSNorm(d_model)
            self.flint = HouseholderMixer(
                d_model,
                d_state,
                k,
                gated=True,
                pure=True,
                beta_bias=2.0,
                gate_mode="sthresh",
                gate_state=False,
            )

        if arm.startswith("fla_"):
            self.nx = RMSNorm(d_model)
            kw = dict(k=k, layer_idx=layer_idx)
            if fla_kw:
                kw.update(fla_kw)
            self.fla = FlaMixer(arm, d_model, **kw)

        if arm in ("combined", "egam"):
            self.ne = RMSNorm(d_model)
            merged_egam = dict(DEFAULT_EGAM_LM_KW)
            if egam_kw:
                merged_egam.update(egam_kw)
            self.egam = EGAM(d_model, **merged_egam)

        if arm == "attn":
            self.na = RMSNorm(d_model)
            self.attn = AttnMixer(d_model)

        self.nm = RMSNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, mlp_hidden),
            nn.GELU(),
            nn.Linear(mlp_hidden, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pdiag(self.nd(x))
        if self.arm in ("flint", "combined"):
            x = x + scan_forward(self.flint, self.nf(x), None)
        if self.arm.startswith("fla_"):
            x = x + self.fla(self.nx(x))
        if self.arm in ("combined", "egam"):
            x = x + self.egam(self.ne(x))
        if self.arm == "attn":
            x = x + self.attn(self.na(x))
        return x + self.mlp(self.nm(x))


class LMModel(nn.Module):
    """Tied-embedding causal language model with soft-capped logits (Appendix C.6)."""

    def __init__(
        self,
        arm: str = "combined",
        vocab: int = 50257,
        d_model: int = 512,
        n_layers: int = 8,
        d_state: int = 128,
        k: int = 2,
        mlp_hidden: int | None = None,
        fla_kw: dict | None = None,
        egam_kw: dict | None = None,
    ):
        super().__init__()
        self.arm = arm
        self.d_model = d_model
        self.n_layers = n_layers
        self.d_state = d_state
        self.k = k

        self.emb = nn.Embedding(vocab, d_model)
        self.blocks = nn.ModuleList(
            LMBlock(
                arm,
                d_model,
                d_state,
                k,
                mlp_hidden or (4 * d_model),
                fla_kw=fla_kw,
                egam_kw=egam_kw,
                layer_idx=i,
            )
            for i in range(n_layers)
        )
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab, bias=False)
        self.head.weight = self.emb.weight

        # GPT-2 embedding scale; residual branch outputs scaled by 0.02 / sqrt(2 * n_layers).
        nn.init.normal_(self.emb.weight, std=0.02)
        scale = 0.02 / math.sqrt(2 * n_layers)
        for b in self.blocks:
            outs = [b.pdiag.w_o, b.mlp[-1]]
            if hasattr(b, "flint"):
                outs.append(b.flint.w_o)
            if hasattr(b, "egam"):
                outs.append(b.egam.out)
            if hasattr(b, "attn"):
                outs.append(b.attn.o)
            if hasattr(b, "fla") and hasattr(b.fla.m, "o_proj"):
                outs.append(b.fla.m.o_proj)
            for m in outs:
                nn.init.normal_(m.weight, std=scale)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.emb(tokens)
        for b in self.blocks:
            x = b(x)
        z = self.head(self.norm(x))
        return 30.0 * torch.tanh(z / 30.0)

    def flint_rate(self) -> torch.Tensor | None:
        """Mean FLINT event firing rate across all layers, batch, and tokens."""
        rs = [
            b.flint.last_gates.mean()
            for b in self.blocks
            if hasattr(b, "flint") and b.flint.last_gates is not None
        ]
        return torch.stack(rs).mean() if rs else None

    def layer_flint_rates(self) -> list[float]:
        """Per-layer FLINT event firing rates from the latest forward pass."""
        return [
            b.flint.last_gates.float().mean().item()
            for b in self.blocks
            if hasattr(b, "flint") and b.flint.last_gates is not None
        ]

    def layer_write_rates(self) -> list[float]:
        """Per-layer EGAM write admission rates from the latest forward pass."""
        return [
            b.egam.write_rate.item()
            for b in self.blocks
            if hasattr(b, "egam") and b.egam.write_rate is not None
        ]

    def task_state_elements_per_layer(self, seq_len: int = 1024) -> int:
        """Persistent task-state elements per layer (Eq. 18, Tables 4 & 6)."""
        b = self.blocks[0]
        if self.arm == "attn":
            return 2 * self.d_model * seq_len
        total = self.d_state  # PDiag
        if hasattr(b, "flint"):
            total += self.d_state
        if hasattr(b, "egam"):
            total += b.egam.state_elements()
        return total


def n_params(model: nn.Module) -> int:
    """Count unique parameters (counting tied embedding/head weights once)."""
    seen: set[int] = set()
    total = 0
    for p in model.parameters():
        if id(p) not in seen:
            seen.add(id(p))
            total += p.numel()
    return total


def build_arm(
    arm: str,
    target: int | None = None,
    match: bool = True,
    **kw,
) -> LMModel:
    """Build an LM arm, optionally parameter-matched to ``target`` via GELU MLP width."""
    m = LMModel(arm, **kw)
    if target is None or not match:
        return m
    d_model = m.emb.weight.shape[1]
    n_layers = len(m.blocks)
    base_hidden = m.blocks[0].mlp[0].out_features
    gap = target - n_params(m)
    per_unit = n_layers * (2 * d_model + 1)
    add = round(gap / per_unit)
    if add:
        kw_adj = dict(kw)
        kw_adj["mlp_hidden"] = base_hidden + add
        m = LMModel(arm, **kw_adj)
    rel_err = abs(n_params(m) - target) / target
    assert rel_err < 0.02, f"Parameter match error {rel_err:.4f} for arm={arm}"
    return m


def build_preset(
    preset: str = "wikitext",
    arm: str = "combined",
    match_params: bool = True,
    seed: int | None = None,
    **overrides,
) -> LMModel:
    """Construct a paper-matched LM arm from a named preset (``wikitext`` or ``fineweb``)."""
    if preset not in LM_PRESETS:
        raise ValueError(f"Unknown preset '{preset}'. Choose from {list(LM_PRESETS)}.")
    if seed is not None:
        torch.manual_seed(seed)
    cfg = dict(LM_PRESETS[preset])
    if arm.startswith("fla_") and "fla_kw" not in overrides:
        if preset == "fineweb":
            cfg["fla_kw"] = dict(num_heads=6, head_dim=128, short_conv=True)
        elif preset == "wikitext":
            cfg["fla_kw"] = dict(num_heads=4, head_dim=128, short_conv=False)
    cfg.update(overrides)
    mlp_hidden = cfg.pop("mlp_hidden")
    if arm == "combined":
        return LMModel("combined", mlp_hidden=mlp_hidden, **cfg)
    if not match_params:
        return LMModel(arm, mlp_hidden=mlp_hidden, **cfg)
    target = n_params(LMModel("combined", mlp_hidden=mlp_hidden, **cfg))
    return build_arm(arm, target=target, match=True, mlp_hidden=mlp_hidden, **cfg)
