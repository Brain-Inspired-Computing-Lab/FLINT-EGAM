"""Combined FLINT + EGAM block for synthetic joint tracking and recall (Table 3, Appendix D.3)."""

from __future__ import annotations

import torch
import torch.nn as nn

from .egam import EGAM
from .mixers import RMSNorm, make_mixer


class CombinedBlock(nn.Module):
    """Pre-norm residual block pairing FLINT and/or EGAM with one shared MLP."""

    def __init__(
        self,
        kind: str,
        d_model: int,
        d_state: int,
        k: int,
        gate_mode: str = "oracle",
        gate_state: bool = True,
        n_slots: int = 256,
        d_key: int = 64,
        write_rule: str = "add",
    ):
        super().__init__()
        if kind not in ("flint_only", "egam_only", "parallel"):
            raise ValueError(f"Unknown CombinedBlock kind: {kind}")
        self.kind = kind
        if kind != "egam_only":
            self.n1 = RMSNorm(d_model)
            self.mixer = make_mixer(
                "flint",
                d_model,
                d_state,
                k,
                beta_bias=2.0,
                pure=True,
                gate_mode=gate_mode,
                gate_state=gate_state,
            )
        if kind != "flint_only":
            self.ne = RMSNorm(d_model)
            self.egam = EGAM(
                d_model,
                n_slots=n_slots,
                d_key=d_key,
                spiking_read=True,
                write_rule=write_rule,
                leak_log2=None,
                read="pool",
            )
        self.n2 = RMSNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        write_mask: torch.Tensor | None = None,
        aw_over: torch.Tensor | None = None,
        ar_over: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.kind != "egam_only":
            x = x + self.mixer(self.n1(x), mask)
        if self.kind != "flint_only":
            x = x + self.egam(
                self.ne(x),
                write_mask=write_mask,
                aw_over=aw_over,
                ar_over=ar_over,
            )
        return x + self.mlp(self.n2(x))


class CombinedModel(nn.Module):
    """Sequence model for joint keyed state tracking and MQAR (Table 3, Table 10, Table 11).

    ``arch`` selects ``"flint_only"``, ``"egam_only"``, ``"parallel"``, or ``"alternate"``.
    """

    def __init__(
        self,
        vocab: int,
        arch: str = "parallel",
        d_model: int = 128,
        d_state: int = 64,
        k: int = 4,
        gate_mode: str = "lif",
        gate_state: bool = True,
        n_slots: int = 256,
        d_key: int = 64,
        vocab_out: int | None = None,
        write_rule: str = "add",
    ):
        super().__init__()
        kinds = ["flint_only", "egam_only"] if arch == "alternate" else [arch]
        self.emb = nn.Embedding(vocab, d_model)
        self.blocks = nn.ModuleList(
            CombinedBlock(
                kd,
                d_model,
                d_state,
                k,
                gate_mode=gate_mode,
                gate_state=gate_state,
                n_slots=n_slots,
                d_key=d_key,
                write_rule=write_rule,
            )
            for kd in kinds
        )
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_out or vocab)

    def gates(self) -> torch.Tensor | None:
        for b in self.blocks:
            m = getattr(b, "mixer", None)
            if m is not None and m.last_gates is not None:
                return m.last_gates
        return None

    def forward(
        self,
        tokens: torch.Tensor,
        mask: torch.Tensor | None = None,
        write_mask: torch.Tensor | None = None,
        aw_over: torch.Tensor | None = None,
        ar_over: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.emb(tokens)
        for b in self.blocks:
            x = b(x, mask=mask, write_mask=write_mask, aw_over=aw_over, ar_over=ar_over)
        return self.head(self.norm(x))
