"""Evaluation, 2-term APoT conversion, and schedule-equivalence verification CLI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from flint import (
    build_preset,
    check_schedule_equivalence,
    n_params,
    quantise_egam,
    quantise_linear_projections,
    scan_forward,
)
from train_lm import evaluate_ppl


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate a trained FLINT + EGAM checkpoint.")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--data_dir", type=Path, required=True)
    ap.add_argument("--split", default="validation", choices=["validation", "test"])
    ap.add_argument("--preset", default=None, choices=["wikitext", "fineweb"])
    ap.add_argument("--arm", default=None)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--seq_len", type=int, default=1024)
    ap.add_argument("--n_batches", type=int, default=40)
    ap.add_argument("--eval_apot", action="store_true", help="Also evaluate 2-term APoT conversion")
    ap.add_argument("--check_schedule_equivalence", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    preset = args.preset or ckpt.get("preset", "wikitext")
    arm = args.arm or ckpt.get("arm", "combined")

    model = build_preset(preset=preset, arm=arm).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    data = np.memmap(args.data_dir / f"{args.split}.bin", dtype=np.uint16, mode="r")
    fp_res = evaluate_ppl(model, data, args.bs, args.seq_len, device, n_batches=args.n_batches)

    report: dict[str, object] = dict(
        checkpoint=str(args.checkpoint),
        preset=preset,
        arm=arm,
        split=args.split,
        params=n_params(model),
        task_state_per_layer=model.task_state_elements_per_layer(),
        fp=fp_res,
    )

    if args.check_schedule_equivalence:
        x = torch.randn(2, 64, model.d_model, device=device)
        checks = {}
        blk = model.blocks[0]
        if hasattr(blk, "egam"):
            checks["egam_parallel_vs_recurrent_max_diff"] = check_schedule_equivalence(blk.egam, x)
        if hasattr(blk, "flint"):
            with torch.no_grad():
                y_seq = blk.flint(x, None)
                y_scan = scan_forward(blk.flint, x, None)
            checks["flint_sequential_vs_event_boundary_max_diff"] = (y_seq - y_scan).abs().max().item()
        report["schedule_equivalence"] = checks

    if args.eval_apot:
        if arm in ("combined", "egam"):
            mse = quantise_egam(model, terms=2, min_exp=-8)
        else:
            mse = quantise_linear_projections(model, terms=2, min_exp=-8)
        apot_res = evaluate_ppl(model, data, args.bs, args.seq_len, device, n_batches=args.n_batches)
        report["apot2"] = apot_res
        report["apot2_weight_mse"] = mse

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
