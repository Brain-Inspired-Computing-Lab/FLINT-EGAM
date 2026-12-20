"""Unit tests for FLINT + EGAM (Pay at the Event, ICLR 2027).

Verifies:
    1. Householder nonexpansiveness and exact reflection semantics (Eqs. 3, 6).
    2. Exact equivalence between sequential FLINT and event-boundary scan (Algorithm 1, Eq. 12).
    3. PDiag chunked-parallel vs sequential reference equivalence (Eq. 1).
    4. Exact equivalence between parallel and recurrent EGAM schedules (Eqs. 7--9, 15),
       including leaky slot-normalized LM mode and erase-then-write mode (Eq. 23).
    5. Post-training 2-term APoT conversion grid property and weight preservation (Eq. 16).
    6. Paper parameter counts & task-state budgets for WikiText-103 (50.7M) and FineWeb-Edu (122.5M).
    7. Synthetic group word problems, contextual TOGGLE, keyed state tracking, and MQAR.
    8. CUDA Triton fused event loop parity (including non-power-of-two d_state=192 padding).
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from flint import (
    EGAM,
    CombinedModel,
    GroupModel,
    HouseholderMixer,
    LMModel,
    PDiagMixer,
    apot,
    build_preset,
    check_schedule_equivalence,
    n_params,
    quantise_egam,
    scan_forward,
    write_rate_penalty,
)
from flint.mixers import _householder_apply
from flint.tasks import make_group, make_mqar_batch, sample_batch, sample_batch_inert, sample_batch_kv


def test_householder_norm_control():
    """Eq. (6): 0 <= beta <= 2 makes every generalized Householder factor nonexpansive."""
    torch.manual_seed(0)
    h = torch.randn(4, 16)
    v = F.normalize(torch.randn(4, 3, 16), dim=-1)

    # Full reflection (beta=2) preserves L2 norm exactly.
    out_refl = _householder_apply(h, v, torch.full((4, 3), 2.0))
    assert torch.allclose(out_refl.norm(dim=-1), h.norm(dim=-1), atol=1e-5)

    # Strict contraction (0 < beta < 2) never amplifies L2 norm.
    beta = 2.0 * torch.sigmoid(torch.randn(4, 3))
    out_gen = _householder_apply(h, v, beta)
    assert (out_gen.norm(dim=-1) <= h.norm(dim=-1) + 1e-5).all()


@pytest.mark.parametrize("gate_mode", ["oracle", "sthresh", "thresh", "lif", "router"])
@pytest.mark.parametrize("k", [1, 4])
def test_event_boundary_scan_equivalence(gate_mode: str, k: int):
    """Algorithm 1: exact forward & backward equivalence vs sequential reference."""
    torch.manual_seed(42)
    mixer = HouseholderMixer(
        d_model=24, d_state=16, k=k, gated=True, pure=True, gate_mode=gate_mode, gate_state=False
    )
    x = torch.randn(3, 32, 24, requires_grad=True)
    mask = torch.rand(3, 32) < 0.15

    # Forward parity
    y_seq = mixer(x, mask)
    g_seq = mixer.last_gates.detach().clone()
    y_scan = scan_forward(mixer, x, mask, fused=False)
    g_scan = mixer.last_gates.detach().clone()

    assert torch.equal(g_seq > 0.5, g_scan > 0.5)
    assert torch.allclose(y_seq, y_scan, atol=1e-5, rtol=1e-4)

    # Backward parity on shared mean-squared loss (Appendix B.1: exact for transition
    # parameters; gate-surrogate path uses local counterfactual Eq. 14).
    for p in mixer.parameters():
        p.grad = None
    y_seq.square().mean().backward()
    g_seq_params = {n: p.grad.detach().clone() for n, p in mixer.named_parameters() if p.grad is not None}

    for p in mixer.parameters():
        p.grad = None
    y_scan.square().mean().backward()
    for n, p in mixer.named_parameters():
        if p.grad is None:
            continue
        tol = 1e-5 if not n.startswith(("w_g", "w_gh")) else 1e-4
        assert torch.allclose(p.grad, g_seq_params[n], atol=tol, rtol=1e-3), (
            f"Grad mismatch on {n} for gate_mode={gate_mode}, k={k}"
        )


def test_event_boundary_edge_cases():
    """Algorithm 1 handles E=0 (no fired events) and E=L (all fired events) identically."""
    torch.manual_seed(3)
    mixer = HouseholderMixer(24, 16, 2, gated=True, pure=True, gate_mode="oracle", gate_state=False)
    x = torch.randn(2, 12, 24)
    for mask in (torch.zeros(2, 12, dtype=torch.bool), torch.ones(2, 12, dtype=torch.bool)):
        for event_only in (False, True):
            y_seq = mixer(x, mask)
            y_scan = scan_forward(mixer, x, mask, event_only=event_only, fused=False)
            assert torch.allclose(y_seq, y_scan, atol=1e-5)


def test_pdiag_chunked_vs_sequential():
    """Eq. (1): chunked-parallel PDiag matches sequential recurrence."""
    torch.manual_seed(1)
    pd = PDiagMixer(d_model=16, d_state=8, chunk=4)
    x = torch.randn(2, 21, 16)
    a = torch.sigmoid(pd.w_a(x))
    u = pd.w_u(x)
    h = x.new_zeros(2, 8)
    outs = []
    for t in range(21):
        h = a[:, t] * h + u[:, t]
        outs.append(h)
    ref = pd.w_o(torch.stack(outs, 1))
    assert torch.allclose(pd(x), ref, atol=1e-5)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(n_slots=64, d_key=32, leak_log2=8, read="slot", write_rule="add", spiking_read=True),
        dict(n_slots=64, d_key=32, leak_log2=None, read="pool", write_rule="add", spiking_read=True),
        dict(n_slots=64, d_key=32, leak_log2=None, read="pool", write_rule="erase", spiking_read=True),
    ],
)
def test_egam_parallel_vs_recurrent_equivalence(kwargs: dict):
    """Eq. (15) & Eq. (23): parallel training schedule equals streaming recurrent schedule."""
    torch.manual_seed(7)
    egam = EGAM(d_model=32, **kwargs)
    x = torch.randn(2, 28, 32)
    diff = check_schedule_equivalence(egam, x)
    assert diff < 1e-5, f"Parallel vs recurrent max diff {diff} for {kwargs}"


def test_apot_two_term_conversion():
    """Eq. (16): 2-term APoT conversion preserves shapes and reduces weight error monotonically."""
    torch.manual_seed(0)
    w = torch.randn(64, 64)
    q1, _ = apot(w, terms=1, min_exp=-8)
    q2, _ = apot(w, terms=2, min_exp=-8)
    mse1 = (w - q1).pow(2).mean().item()
    mse2 = (w - q2).pow(2).mean().item()
    assert mse2 < mse1

    model = LMModel(
        "combined",
        vocab=257,
        d_model=32,
        n_layers=2,
        d_state=16,
        k=2,
        mlp_hidden=128,
        egam_kw=dict(n_slots=32, d_key=16),
    )
    mse = quantise_egam(model, terms=2, min_exp=-8)
    assert 0.0 < mse < 1e-2


def test_lm_presets_and_parameter_matching():
    """Appendix C.4 & C.5: verify parameter matching, task-state budgets, and forward/backward."""
    m_small = LMModel(
        "combined",
        vocab=257,
        d_model=32,
        n_layers=2,
        d_state=16,
        k=2,
        mlp_hidden=128,
        egam_kw=dict(n_slots=32, d_key=16),
    )
    tok = torch.randint(0, 257, (2, 32))
    logits = m_small(tok)
    assert logits.shape == (2, 32, 257)
    loss = logits.mean() + write_rate_penalty(m_small, target=0.05, floor=True)
    fr = m_small.flint_rate()
    assert fr is not None
    (loss + 5.0 * (fr - 0.1) ** 2).backward()
    assert all(torch.isfinite(p.grad).all() for p in m_small.parameters() if p.grad is not None)

    # Check exact WikiText-103 (50.72M) and FineWeb-Edu (122.54M) combined parameter & state budgets
    wt = build_preset("wikitext", arm="combined", seed=0)
    assert 50_700_000 <= n_params(wt) <= 50_730_000
    assert wt.task_state_elements_per_layer() == 131_584
    wt_attn = build_preset("wikitext", arm="attn", seed=0)
    assert wt_attn.task_state_elements_per_layer(seq_len=1024) == 1_048_576

    fw = build_preset("fineweb", arm="combined", seed=0)
    assert 122_520_000 <= n_params(fw) <= 122_560_000
    assert fw.task_state_elements_per_layer() == 197_248
    fw_attn = build_preset("fineweb", arm="attn", seed=0)
    assert fw_attn.task_state_elements_per_layer(seq_len=1024) == 1_572_864


def test_synthetic_tasks_and_models():
    """Tables 2, 3, 10: group word problems, contextual TOGGLE, keyed tracking, MQAR."""
    table, n = make_group("s3")
    tt = torch.from_numpy(table)
    gen = torch.Generator().manual_seed(0)

    tok, tgt, mask = sample_batch(tt, 4, 24, 0.2, gen, "cpu")
    m = GroupModel(vocab=n, kind="flint", d_model=32, d_state=16, k=2, gate_mode="lif", gate_state=True)
    y = m(tok)
    assert y.shape == (4, 24, n)

    tok_c, tgt_c, ev_c, _ = sample_batch_inert(tt, 4, 24, 0.3, 0.1, gen, "cpu")
    assert tok_c.max().item() <= n and ev_c.shape == (4, 24)

    tok_k, tgt_k, trk, sm, qm = sample_batch_kv(tt, 4, 32, 0.25, 3, 0.08, 0.08, gen, "cpu", allow_rebind=False)
    cm = CombinedModel(vocab=n + 6, arch="parallel", d_model=32, d_state=16, k=2, n_slots=32, d_key=16, vocab_out=n)
    yk = cm(tok_k, mask=trk, write_mask=sm)
    assert yk.shape == (4, 32, n)

    x_mqar, y_mqar = make_mqar_batch(vocab_size=64, seq_len=32, num_pairs=4, batch_size=4)
    assert x_mqar.shape == (4, 32) and y_mqar.shape == (4, 32)


def test_strict_causality():
    """Perturbing future tokens t >= t0 must not affect any output at t < t0."""
    torch.manual_seed(9)
    t0 = 12
    model = LMModel(
        "combined",
        vocab=257,
        d_model=32,
        n_layers=2,
        d_state=16,
        k=2,
        mlp_hidden=128,
        egam_kw=dict(n_slots=32, d_key=16, leak_log2=8, read="slot"),
    )
    model.eval()
    tok_a = torch.randint(0, 257, (2, 24))
    tok_b = tok_a.clone()
    tok_b[:, t0:] = (tok_b[:, t0:] + 13) % 257
    with torch.no_grad():
        ya = model(tok_a)
        yb = model(tok_b)
    assert torch.allclose(ya[:, :t0], yb[:, :t0], atol=1e-6)

    # Also verify EGAM erase-then-write causality
    egam_erase = EGAM(d_model=32, n_slots=32, d_key=16, leak_log2=None, read="pool", write_rule="erase")
    egam_erase.eval()
    xa = torch.randn(2, 24, 32)
    xb = xa.clone()
    xb[:, t0:] = torch.randn_like(xb[:, t0:])
    with torch.no_grad():
        assert torch.allclose(egam_erase(xa)[:, :t0], egam_erase(xb)[:, :t0], atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton fused event loop")
@pytest.mark.parametrize("d_state", [64, 128, 192])
def test_fused_triton_event_loop_parity(d_state: int):
    """Appendix C.5: Triton fused loop matches eager PyTorch for both power-of-2 and d_state=192."""
    from flint.fused import HAS_TRITON, fused_event_loop
    from flint.scan import _event_loop

    if not HAS_TRITON:
        pytest.skip("Triton not installed")

    torch.manual_seed(0)
    B, E, K = 3, 11, 2
    Re = torch.rand(B, E, d_state, device="cuda") * 0.2 + 0.8
    v = F.normalize(torch.randn(B, E, K, d_state, device="cuda"), dim=-1)
    beta = 2.0 * torch.sigmoid(torch.randn(B, E, K, device="cuda"))
    g = (torch.rand(B, E, device="cuda") < 0.7).float()
    valid = torch.arange(E, device="cuda")[None] < torch.tensor([11, 5, 0], device="cuda")[:, None]
    h0 = torch.randn(B, d_state, device="cuda")

    ins_ref = [t.clone().requires_grad_(True) for t in (Re, v, beta, g, h0)]
    ref = _event_loop(ins_ref[0], ins_ref[1], ins_ref[2], ins_ref[3], valid, ins_ref[4])
    w = torch.randn_like(ref)
    (ref * w).sum().backward()

    ins_tri = [t.clone().requires_grad_(True) for t in (Re, v, beta, g, h0)]
    out = fused_event_loop(ins_tri[0], ins_tri[1], ins_tri[2], ins_tri[3], valid, ins_tri[4])
    (out * w).sum().backward()

    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-4)
    for a, b in zip(ins_tri, ins_ref):
        assert torch.allclose(a.grad, b.grad, atol=1e-4, rtol=1e-3)
