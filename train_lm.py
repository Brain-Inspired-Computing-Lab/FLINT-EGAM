"""Unified language-model training script (Tables 4--6, Appendix C.4--C.5).

Supports the WikiText-103 (50.7M, 8L-512D) and FineWeb-Edu (122.5M, 12L-768D)
presets, validation checkpointing (`best_val.pt`), and optional post-training
2-term APoT evaluation.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from flint import (
    build_preset,
    configure_fast,
    n_params,
    quantise_egam,
    quantise_linear_projections,
    write_rate_penalty,
)

# Default optimizer settings per preset (Appendix C.4 and C.5)
PRESET_TRAIN_DEFAULTS: dict[str, dict[str, float | int]] = {
    "wikitext": dict(steps=14400, lr=1.2e-3, beta2=0.995, warmup=300, bs=16, seq_len=1024),
    "fineweb": dict(steps=61440, lr=6.0e-4, beta2=0.999, warmup=300, bs=16, seq_len=1024),
}


def get_batch(
    data: np.memmap | np.ndarray,
    batch_size: int,
    seq_len: int,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    ix = torch.randint(0, len(data) - seq_len - 1, (batch_size,), generator=g)
    x = torch.stack([torch.from_numpy(np.array(data[i : i + seq_len + 1], dtype=np.int64)) for i in ix])
    return (
        x[:, :-1].to(device, non_blocking=True),
        x[:, 1:].to(device, non_blocking=True),
    )


@torch.no_grad()
def evaluate_ppl(
    model: torch.nn.Module,
    data: np.memmap | np.ndarray,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    n_batches: int = 40,
    seed_base: int = 777000,
) -> dict[str, object]:
    was_training = model.training
    model.eval()
    losses: list[float] = []
    flint_rates: list[list[float]] = []
    write_rates: list[list[float]] = []
    amp_ctx = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else contextlib.nullcontext()
    )
    for i in range(n_batches):
        xb, yb = get_batch(data, batch_size, seq_len, seed_base + i, device)
        with amp_ctx:
            logits = model(xb)
        loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), yb.reshape(-1))
        losses.append(loss.item())
        fr = model.layer_flint_rates()
        wr = model.layer_write_rates()
        if fr:
            flint_rates.append(fr)
        if wr:
            write_rates.append(wr)
    model.train(was_training)
    mean_nll = sum(losses) / len(losses)
    return dict(
        nll=mean_nll,
        ppl=math.exp(mean_nll),
        batches=n_batches,
        flint_rates=[sum(col) / len(col) for col in zip(*flint_rates)] if flint_rates else None,
        write_rates=[sum(col) / len(col) for col in zip(*write_rates)] if write_rates else None,
    )


def cosine_lr(step: int, total_steps: int, base_lr: float, warmup: int, min_ratio: float = 0.1) -> float:
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total_steps - warmup)
    return base_lr * (min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress)))


def main() -> None:
    ap = argparse.ArgumentParser(description="Train FLINT + EGAM language models.")
    ap.add_argument("--preset", default="wikitext", choices=["wikitext", "fineweb"])
    ap.add_argument(
        "--arm",
        default="combined",
        choices=["diag", "flint", "egam", "combined", "attn", "fla_deltanet", "fla_gdn", "fla_gdn2", "fla_gdp", "fla_gsa"],
    )
    ap.add_argument("--data_dir", type=Path, required=True, help="Directory with train.bin and validation.bin")
    ap.add_argument("--out_dir", type=Path, default=Path("./checkpoints/lm_run"))
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--bs", type=int, default=None)
    ap.add_argument("--seq_len", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--beta2", type=float, default=None)
    ap.add_argument("--weight_decay", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=None)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--flint_target", type=float, default=0.10, help="Target FLINT event rate rho_F (Eq. 11)")
    ap.add_argument("--flint_weight", type=float, default=5.0, help="FLINT rate penalty eta_F (Eq. 11)")
    ap.add_argument("--write_floor", type=float, default=0.05, help="Minimum EGAM write rate rho_W (Eq. 11)")
    ap.add_argument("--write_weight", type=float, default=1.0, help="EGAM write floor penalty eta_W (Eq. 11)")
    ap.add_argument("--eval_every", type=int, default=1200, help="Validation & best-checkpoint interval")
    ap.add_argument("--eval_batches", type=int, default=40)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--fast", action="store_true", help="Use fused Triton event loop and torch.compile")
    ap.add_argument("--compile_egam", action="store_true", help="Apply torch.compile to EGAM layers")
    ap.add_argument("--eval_apot", action="store_true", help="Evaluate paired post-training 2-term APoT")
    ap.add_argument("--unmatched", action="store_true", help="Disable parameter matching via MLP width")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    defaults = PRESET_TRAIN_DEFAULTS[args.preset]
    steps = args.steps or int(defaults["steps"])
    bs = args.bs or int(defaults["bs"])
    seq_len = args.seq_len or int(defaults["seq_len"])
    lr = args.lr or float(defaults["lr"])
    beta2 = args.beta2 or float(defaults["beta2"])
    warmup = args.warmup if args.warmup is not None else int(defaults["warmup"])

    device = torch.device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    if args.fast and device.type == "cuda":
        configure_fast(enable=True, compile_ops=True)
    else:
        configure_fast(enable=False, compile_ops=False)

    model = build_preset(
        preset=args.preset,
        arm=args.arm,
        match_params=not args.unmatched,
        seed=args.seed,
    ).to(device)

    if args.compile_egam and device.type == "cuda":
        for blk in model.blocks:
            if hasattr(blk, "egam"):
                blk.egam.forward = torch.compile(blk.egam.forward, dynamic=False)

    print(
        f"Preset={args.preset} | Arm={args.arm} | Params={n_params(model):,} "
        f"| State/layer={model.task_state_elements_per_layer():,} | Device={device}"
    )

    decay_params = [p for p in model.parameters() if not getattr(p, "_no_weight_decay", False)]
    no_decay_params = [p for p in model.parameters() if getattr(p, "_no_weight_decay", False)]
    param_groups = [{"params": decay_params, "weight_decay": args.weight_decay}]
    if no_decay_params:
        param_groups.append({"params": no_decay_params, "weight_decay": 0.0})
    opt = torch.optim.AdamW(param_groups, lr=lr, betas=(0.9, beta2))

    train_data = np.memmap(args.data_dir / "train.bin", dtype=np.uint16, mode="r")
    val_data = np.memmap(args.data_dir / "validation.bin", dtype=np.uint16, mode="r")

    amp_ctx = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else contextlib.nullcontext()
    )

    best_val_ppl = float("inf")
    t_lap = time.monotonic()
    lap_step = 0
    model.train()

    for step in range(steps):
        cur_lr = cosine_lr(step, steps, lr, warmup)
        for gp in opt.param_groups:
            gp["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        xb, yb = get_batch(train_data, bs, seq_len, 9000 + step * 8, device)
        with amp_ctx:
            logits = model(xb)
            ce = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), yb.reshape(-1))
            loss = ce + args.write_weight * write_rate_penalty(
                model, target=args.write_floor, floor=True
            )
            fr = model.flint_rate()
            if fr is not None:
                loss = loss + args.flint_weight * (fr - args.flint_target) ** 2

        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at step {step + 1}")

        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(
            model.parameters(), args.grad_clip, error_if_nonfinite=True
        )
        opt.step()

        if (step + 1) % 50 == 0 or (step + 1) == steps:
            if device.type == "cuda":
                torch.cuda.synchronize()
            now = time.monotonic()
            tok_s = (step + 1 - lap_step) * bs * seq_len / max(1e-6, now - t_lap)
            fr_val = fr.item() if fr is not None else -1.0
            print(
                f"step {step + 1:6d}/{steps} | ce {ce.item():.4f} | lr {cur_lr:.2e} "
                f"| gnorm {gn.item():.2f} | flint_rate {fr_val:.3f} | {tok_s:,.0f} tok/s",
                flush=True,
            )
            t_lap, lap_step = now, step + 1

        if (step + 1) % args.eval_every == 0 and (step + 1) < steps:
            val_metrics = evaluate_ppl(
                model, val_data, bs, seq_len, device, n_batches=args.eval_batches
            )
            print(f"  [val @ step {step + 1}] ppl={val_metrics['ppl']:.3f}", flush=True)
            if val_metrics["ppl"] < best_val_ppl:
                best_val_ppl = val_metrics["ppl"]
                torch.save(
                    dict(
                        model=model.state_dict(),
                        step=step + 1,
                        preset=args.preset,
                        arm=args.arm,
                        val_ppl=best_val_ppl,
                    ),
                    args.out_dir / "best_val.pt",
                )
            t_lap, lap_step = time.monotonic(), step + 1

    final_val = evaluate_ppl(model, val_data, bs, seq_len, device, n_batches=args.eval_batches)
    ckpt = dict(
        model=model.state_dict(),
        step=steps,
        preset=args.preset,
        arm=args.arm,
        val_ppl=final_val["ppl"],
    )
    torch.save(ckpt, args.out_dir / "final.pt")
    if final_val["ppl"] < best_val_ppl:
        best_val_ppl = final_val["ppl"]
        torch.save(ckpt, args.out_dir / "best_val.pt")

    summary: dict[str, object] = dict(
        preset=args.preset,
        arm=args.arm,
        seed=args.seed,
        params=n_params(model),
        steps=steps,
        fp_val=final_val,
        best_val_ppl=best_val_ppl,
    )

    if args.eval_apot:
        if args.arm in ("combined", "egam"):
            mse = quantise_egam(model, terms=2, min_exp=-8)
        else:
            mse = quantise_linear_projections(model, terms=2, min_exp=-8)
        apot_val = evaluate_ppl(model, val_data, bs, seq_len, device, n_batches=args.eval_batches)
        summary["apot2_val"] = apot_val
        summary["apot2_weight_mse"] = mse
        print(
            f"[final] FP val PPL={final_val['ppl']:.3f} | 2-term APoT val PPL={apot_val['ppl']:.3f} "
            f"(MSE={mse:.3e})"
        )
    else:
        print(f"[final] FP val PPL={final_val['ppl']:.3f} | best val PPL={best_val_ppl:.3f}")

    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
