"""Post-training two-term Additive Power-of-Two (APoT) conversion (Section 4.3, Appendix A).

Approximates each target weight tensor via greedy residual decomposition (Eq. 16):
    ``w_tilde = s * (eps_1 * 2^{e_1} + eps_2 * 2^{e_2})``,  ``eps_i in {-1, 0, 1}``,
with per-tensor scale ``s = max(|w|)`` and exponents ``e_i in [min_exp, 0]``
(paper setting: ``terms=2``, ``min_exp=-8``).

In EGAM, conversion targets the four input projection paths:
    1. ``key_conv.weight`` (causal two-tap write-key convolution)
    2. ``to_key.weight`` (tied key/query projection)
    3. ``to_val.weight`` (value projection)
    4. ``gate.proj.weight`` (write-gate projection)
"""

from __future__ import annotations

import torch
import torch.nn as nn

STORE_PROJECTIONS: tuple[str, ...] = (
    "key_conv.weight",
    "to_key.weight",
    "to_val.weight",
    "gate.proj.weight",
)


def pow2_round(x: torch.Tensor, min_exp: int = -8, max_exp: int = 0) -> torch.Tensor:
    """Round each entry to ``sign(x) * 2^{round(log2|x|)}`` clamped to ``[min_exp, max_exp]``.

    Magnitudes strictly below ``2^{min_exp - 1}`` round to zero.
    """
    mag = x.abs()
    exp = torch.log2(mag.clamp_min(1e-30)).round().clamp(min_exp, max_exp)
    q = torch.sign(x) * torch.pow(2.0, exp)
    return torch.where(mag >= 2.0 ** (min_exp - 1), q, torch.zeros_like(q))


def apot(
    w: torch.Tensor,
    terms: int = 2,
    min_exp: int = -8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Greedy residual ``terms``-term signed power-of-two decomposition (Eq. 16).

    Returns ``(w_approx, scale)`` where ``w_approx = scale * sum_i eps_i * 2^{e_i}``.
    """
    s = w.abs().max().clamp_min(1e-12)
    wn = w / s
    q = torch.zeros_like(wn)
    for _ in range(terms):
        q = q + pow2_round(wn - q, min_exp=min_exp)
    return s * q, s


@torch.no_grad()
def quantise_egam(
    model: nn.Module,
    terms: int = 2,
    min_exp: int = -8,
) -> float:
    """Apply in-place post-training APoT conversion to EGAM's four input projection paths.

    Returns mean squared weight approximation error across converted weights.
    """
    n_weights = 0
    sq_err = 0.0
    blocks = getattr(model, "blocks", [model])
    for blk in blocks:
        egam = getattr(blk, "egam", None)
        if egam is None:
            continue
        for path in STORE_PROJECTIONS:
            mod_path, attr = path.rsplit(".", 1)
            mod = egam
            for part in mod_path.split("."):
                mod = getattr(mod, part)
            w = getattr(mod, attr)
            wf = w.data.float()
            q, _ = apot(wf, terms=terms, min_exp=min_exp)
            sq_err += ((q - wf) ** 2).sum().item()
            n_weights += w.numel()
            w.data.copy_(q.to(w.dtype))
    return sq_err / max(1, n_weights)


@torch.no_grad()
def quantise_linear_projections(
    model: nn.Module,
    terms: int = 2,
    min_exp: int = -8,
) -> float:
    """Apply paired post-training APoT conversion to baseline mixer linear projections (Appendix E.1)."""
    n_weights = 0
    sq_err = 0.0
    for blk in getattr(model, "blocks", []):
        target_mod = (
            getattr(blk, "fla", None)
            or getattr(blk, "attn", None)
        )
        if target_mod is None:
            continue
        for layer in target_mod.modules():
            if isinstance(layer, nn.Linear):
                wf = layer.weight.data.float()
                q, _ = apot(wf, terms=terms, min_exp=min_exp)
                sq_err += ((q - wf) ** 2).sum().item()
                n_weights += layer.weight.numel()
                layer.weight.data.copy_(q.to(layer.weight.dtype))
    return sq_err / max(1, n_weights)
