"""Analytical 45 nm CMOS mixer operation budgets and arithmetic-energy ledger (Appendix A).

Implements Eqs. (17)--(19) using the 45 nm CMOS reference costs of Horowitz (ISSCC 2014):
    - FP32 MAC:                4.6 pJ  (3.7 pJ mul + 0.9 pJ add)
    - Standalone FP32 multiply: 3.7 pJ
    - Standalone FP32 add:      0.9 pJ
    - INT32 add:                0.1 pJ

Memory traffic, control, nonlinear/normalization layers, and unpriced shift/bit
operations are outside this arithmetic subtotal (see Appendix A for full scope).
"""

from __future__ import annotations

import argparse

COST_FP32_MAC_PJ = 4.6
COST_FP32_MUL_PJ = 3.7
COST_FP32_ADD_PJ = 0.9
COST_INT32_ADD_PJ = 0.1


def pdiag_budget(d: int, d_state: int) -> dict[str, float]:
    mac = 2 * d * d_state + d_state * d + 2 * d_state
    return dict(mac=float(mac), ac=0.0, state=float(d_state))


def flint_budget(d: int, d_state: int, k: int, rho: float = 0.10) -> dict[str, float]:
    mac = d * (k * d_state) + d * k + d_state * d + d * d_state
    mac += d + d_state  # gate score + shadow projection
    mac += 2 * d_state  # diagonal carry of state and shadow
    mac += rho * k * (2 * d_state + 1)  # reflections at fired events only
    return dict(mac=float(mac), ac=0.0, state=float(d_state))


def egam_budget(
    d: int,
    n_slots: int = 256,
    d_key: int = 128,
    d_val: int | None = None,
    activation_frac: float = 0.05,
    apot_terms: int | None = None,
) -> dict[str, float]:
    dv = d_val or d
    act = activation_frac * n_slots
    proj = d * 2 + 2 * d * d_key + d * dv + 2 * d  # key_conv, tied key/query, val, write_gate
    resid_2term = dv + d + act * dv  # read variance, gate energy, per-slot scaling
    resid_fp = resid_2term + 2 * dv  # + channelwise read scaling/bias
    ac_base = 2 * n_slots * d_key + act * dv + n_slots * dv + act * dv + dv * d
    state = n_slots * (dv + 1)

    if apot_terms is None:
        return dict(mac=float(proj + resid_fp), ac=float(ac_base), state=float(state))
    return dict(
        mac=float(resid_2term),
        ac=float(ac_base + apot_terms * proj),
        state=float(state),
    )


def attention_budget(d: int, seq_len: int = 1024) -> dict[str, float]:
    mac = 4 * d * d + 2 * d + 2 * ((seq_len + 1) / 2.0) * d
    return dict(mac=float(mac), ac=0.0, state=float(2 * d * seq_len))


def combine(*parts: dict[str, float]) -> dict[str, float]:
    return dict(
        mac=sum(p["mac"] for p in parts),
        ac=sum(p["ac"] for p in parts),
        state=sum(p["state"] for p in parts),
    )


def estimate_energy_uj(
    n_mac: float,
    n_mul: float = 0.0,
    n_fp_add: float = 0.0,
    n_int_add: float = 0.0,
) -> float:
    """Equation (19): estimated arithmetic energy subtotal in microjoules per token per layer."""
    return 1e-6 * (
        COST_FP32_MAC_PJ * n_mac
        + COST_FP32_MUL_PJ * n_mul
        + COST_FP32_ADD_PJ * n_fp_add
        + COST_INT32_ADD_PJ * n_int_add
    )


def print_table(preset: str, seq_len: int = 1024, rho: float = 0.10) -> None:
    if preset == "wikitext":
        d, ds, k, dv = 512, 128, 2, 512
    else:
        d, ds, k, dv = 768, 192, 2, 768

    pd = pdiag_budget(d, ds)
    fl = flint_budget(d, ds, k, rho=rho)
    eg_fp = egam_budget(d, n_slots=256, d_key=128, d_val=dv, apot_terms=None)
    eg_2t = egam_budget(d, n_slots=256, d_key=128, d_val=dv, apot_terms=2)
    at = attention_budget(d, seq_len=seq_len)

    rows = [
        ("Diagonal reference", pd),
        ("Diagonal + FLINT", combine(pd, fl)),
        ("Diagonal + EGAM (FP)", combine(pd, eg_fp)),
        ("Diagonal + EGAM (2-term APoT)", combine(pd, eg_2t)),
        ("Diagonal + FLINT + EGAM (FP)", combine(pd, fl, eg_fp)),
        ("Diagonal + FLINT + EGAM (2-term APoT)", combine(pd, fl, eg_2t)),
        (f"Attention (L={seq_len})", dict(combine(pd, at), state=at["state"])),
    ]

    print(f"\nAnalytical mixer budgets per token & layer ({preset}, d={d}, d_state={ds}, k={k}, L={seq_len}, rho={rho}):")
    print(f"{'Configuration':<40} {'MAC (M)':>10} {'AC (M)':>10} {'Task state':>14}")
    print("-" * 78)
    for name, r in rows:
        print(f"{name:<40} {r['mac']/1e6:10.3f} {r['ac']/1e6:10.3f} {r['state']:14,.1f}")

    # Reconstruct WikiText combined APoT operation-type ledger (Appendix A)
    if preset == "wikitext":
        e_uj = estimate_energy_uj(
            n_mac=460_467.491,
            n_mul=12_917.965,
            n_fp_add=1_201_677.489,
            n_int_add=1_042.978,
        )
        print(f"\nAppendix A 3-seed WikiText combined APoT arithmetic subtotal: {e_uj:.6f} uJ/token/layer")


def main() -> None:
    ap = argparse.ArgumentParser(description="Analytical 45 nm CMOS mixer budgets (Appendix A).")
    ap.add_argument("--preset", default="both", choices=["wikitext", "fineweb", "both"])
    ap.add_argument("--seq_len", type=int, default=1024)
    ap.add_argument("--rho", type=float, default=0.10)
    args = ap.parse_args()

    presets = ["wikitext", "fineweb"] if args.preset == "both" else [args.preset]
    for p in presets:
        print_table(p, seq_len=args.seq_len, rho=args.rho)


if __name__ == "__main__":
    main()
