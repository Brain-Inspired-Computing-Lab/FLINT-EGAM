"""Unified synthetic training script for state tracking, joint tracking+recall, and MQAR.

Covers Tables 2, 3, 8, 9, 10, and 11 with separate training, validation, and
held-out evaluation streams.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from flint import CombinedModel, GroupModel, write_rate_penalty
from flint.tasks import (
    IGNORE_INDEX,
    make_group,
    make_mqar_batch,
    mqar_accuracy,
    sample_batch,
    sample_batch_inert,
    sample_batch_kv,
)


def disjoint_codebook_masks(
    tokens: torch.Tensor,
    n_group: int,
    n_keys: int,
    n_slots: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fixed disjoint slot codebook over ``n_keys`` keys (Appendix D.3, Table 11).

    ``STORE_k`` writes to block ``k`` and ``QUERY_k`` reads from block ``k``
    (``n_slots // n_keys`` contiguous slots per key).
    """
    B, L = tokens.shape
    blk = n_slots // n_keys
    aw = torch.zeros(B, L, n_slots, device=tokens.device)
    ar = torch.zeros(B, L, n_slots, device=tokens.device)
    for k in range(n_keys):
        aw[tokens == n_group + k, k * blk : (k + 1) * blk] = 1.0
        ar[tokens == n_group + n_keys + k, k * blk : (k + 1) * blk] = 1.0
    return aw, ar


@torch.no_grad()
def eval_group(
    model: GroupModel,
    table_t: torch.Tensor,
    seq_len: int,
    density: float,
    contextual: bool,
    p_toggle: float,
    gate_mode: str,
    device: torch.device,
    seed: int,
    n_batches: int = 8,
    batch_size: int = 128,
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    pos_hits = 0.0
    final_hits = 0.0
    total_pos = 0
    total_seq = 0
    for _ in range(n_batches):
        if contextual:
            tok, tgt, ev, _ = sample_batch_inert(
                table_t, batch_size, seq_len, density, p_toggle, gen, device
            )
        else:
            tok, tgt, ev = sample_batch(table_t, batch_size, seq_len, density, gen, device)
        logits = model(tok, ev if gate_mode == "oracle" else None)
        preds = logits.argmax(-1)
        pos_hits += (preds == tgt).float().sum().item()
        final_hits += (preds[:, -1] == tgt[:, -1]).float().sum().item()
        total_pos += tgt.numel()
        total_seq += batch_size
    model.train(was_training)
    return dict(pos_acc=pos_hits / total_pos, final_acc=final_hits / total_seq)


@torch.no_grad()
def eval_joint(
    model: CombinedModel,
    table_t: torch.Tensor,
    seq_len: int,
    density: float,
    n_keys: int,
    p_store: float,
    p_query: float,
    allow_rebind: bool,
    oracle_track: bool,
    oracle_write: bool,
    disjoint_codebook: bool,
    n_slots: int,
    device: torch.device,
    seed: int,
    n_batches: int = 8,
    batch_size: int = 128,
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    n_group = table_t.shape[0]
    gen = torch.Generator().manual_seed(seed)
    q_hits = 0.0
    q_tot = 0
    t_hits = 0.0
    t_tot = 0
    for _ in range(n_batches):
        tok, tgt, trk, sm, qm = sample_batch_kv(
            table_t,
            batch_size,
            seq_len,
            density,
            n_keys,
            p_store,
            p_query,
            gen,
            device,
            allow_rebind=allow_rebind,
        )
        aw, ar = (
            disjoint_codebook_masks(tok, n_group, n_keys, n_slots)
            if disjoint_codebook
            else (None, None)
        )
        logits = model(
            tok,
            mask=trk if oracle_track else None,
            write_mask=sm if oracle_write else None,
            aw_over=aw,
            ar_over=ar,
        )
        preds = logits.argmax(-1)
        if qm.any():
            q_hits += (preds[qm] == tgt[qm]).float().sum().item()
            q_tot += int(qm.sum().item())
        non_q = ~qm
        t_hits += (preds[non_q] == tgt[non_q]).float().sum().item()
        t_tot += int(non_q.sum().item())
    model.train(was_training)
    return dict(
        query_acc=q_hits / max(1, q_tot),
        track_acc=t_hits / max(1, t_tot),
    )


@torch.no_grad()
def eval_mqar(
    model: CombinedModel,
    vocab: int,
    seq_len: int,
    num_pairs: int,
    device: torch.device,
    seed: int,
    n_batches: int = 8,
    batch_size: int = 64,
) -> float:
    was_training = model.training
    model.eval()
    rng = np.random.default_rng(seed)
    accs = []
    for _ in range(n_batches):
        x, y = make_mqar_batch(vocab, seq_len, num_pairs, batch_size=batch_size, rng=rng)
        logits = model(x.to(device))
        accs.append(mqar_accuracy(logits, y.to(device)))
    model.train(was_training)
    return sum(accs) / len(accs)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train FLINT/EGAM on synthetic benchmarks.")
    ap.add_argument("--task", required=True, choices=["group", "contextual", "joint", "mqar"])
    ap.add_argument("--group", default="s5", help="Finite group: z5, s3, s4, a5, s5")
    ap.add_argument("--gate_mode", default="lif", choices=["oracle", "lif", "thresh", "sthresh", "router"])
    ap.add_argument("--gate_state", action="store_true", help="Let threshold gate read true reflected state")
    ap.add_argument("--write_rule", default="add", choices=["add", "erase"])
    ap.add_argument("--allow_rebind", action="store_true", help="Enable repeated writes in joint task")
    ap.add_argument("--oracle_write", action="store_true", help="Use oracle write gate in joint task")
    ap.add_argument("--disjoint_codebook", action="store_true", help="Fixed disjoint 4-key codebook (Table 11)")
    ap.add_argument("--d_model", type=int, default=128)
    ap.add_argument("--d_state", type=int, default=64)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--n_slots", type=int, default=256)
    ap.add_argument("--d_key", type=int, default=64)
    ap.add_argument("--seq_len", type=int, default=128)
    ap.add_argument("--eval_len", type=int, default=512)
    ap.add_argument("--density", type=float, default=0.1)
    ap.add_argument("--p_toggle", type=float, default=0.05)
    ap.add_argument("--n_keys", type=int, default=4)
    ap.add_argument("--p_store", type=float, default=0.04)
    ap.add_argument("--p_query", type=float, default=0.04)
    ap.add_argument("--num_pairs", type=int, default=16)
    ap.add_argument("--vocab", type=int, default=512)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--rate_weight", type=float, default=5.0)
    ap.add_argument("--write_weight", type=float, default=1.0)
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", type=Path, default=Path("./checkpoints/synthetic_run"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    train_seed = 10_000 + args.seed
    val_seed = 200_000 + args.seed
    test_seed = 900_000 + args.seed

    if args.task in ("group", "contextual"):
        table, n_elem = make_group(args.group)
        table_t = torch.from_numpy(table).to(device)
        vocab = n_elem + (1 if args.task == "contextual" else 0)
        gate_state = False if args.gate_mode == "sthresh" else args.gate_state
        model = GroupModel(
            vocab=vocab,
            kind="flint",
            n_layers=1,
            d_model=args.d_model,
            d_state=args.d_state,
            k=args.k,
            pure=True,
            gate_mode=args.gate_mode,
            gate_state=gate_state,
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        gen = torch.Generator().manual_seed(train_seed)
        best_val = -1.0
        high_streak = 0
        lr_scale = 1.0

        for step in range(1, args.steps + 1):
            cur_lr = args.lr * lr_scale * min(1.0, step / max(1, args.warmup))
            for gp in opt.param_groups:
                gp["lr"] = cur_lr
            if args.task == "contextual":
                tok, tgt, ev, _ = sample_batch_inert(
                    table_t, args.bs, args.seq_len, args.density, args.p_toggle, gen, device
                )
            else:
                tok, tgt, ev = sample_batch(table_t, args.bs, args.seq_len, args.density, gen, device)

            opt.zero_grad(set_to_none=True)
            logits = model(tok, ev if args.gate_mode == "oracle" else None)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1))
            g = model.gates()
            if g is not None and args.gate_mode != "oracle":
                loss = loss + args.rate_weight * (g.mean() - 1.2 * args.density) ** 2
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            if step % args.eval_every == 0 or step == args.steps:
                train_acc = (logits.argmax(-1) == tgt).float().mean().item()
                if lr_scale == 1.0:
                    high_streak = high_streak + 1 if train_acc > 0.9 else 0
                    if high_streak >= 2:
                        lr_scale = 0.1
                val_m = eval_group(
                    model,
                    table_t,
                    args.seq_len,
                    args.density,
                    args.task == "contextual",
                    args.p_toggle,
                    args.gate_mode,
                    device,
                    seed=val_seed,
                    batch_size=args.bs,
                )
                print(
                    f"step {step:6d} | loss {loss.item():.4f} | val pos={val_m['pos_acc']:.4f} "
                    f"final={val_m['final_acc']:.4f}",
                    flush=True,
                )
                if val_m["final_acc"] > best_val:
                    best_val = val_m["final_acc"]
                    torch.save(dict(model=model.state_dict(), step=step, val=val_m), args.out_dir / "best_val.pt")

        best_state = torch.load(args.out_dir / "best_val.pt", map_location=device, weights_only=False)
        model.load_state_dict(best_state["model"])
        test_in = eval_group(
            model, table_t, args.seq_len, args.density, args.task == "contextual", args.p_toggle, args.gate_mode, device, seed=test_seed, batch_size=args.bs
        )
        test_long = eval_group(
            model, table_t, args.eval_len, args.density, args.task == "contextual", args.p_toggle, args.gate_mode, device, seed=test_seed + 1, batch_size=args.bs
        )
        res = dict(task=args.task, best_val_final_acc=best_val, test_in_len=test_in, test_eval_len=test_long)
        print("Held-out test (best_val.pt):", json.dumps(res, indent=2))
        (args.out_dir / "summary.json").write_text(json.dumps(res, indent=2) + "\n")

    elif args.task == "joint":
        table, n_elem = make_group(args.group)
        table_t = torch.from_numpy(table).to(device)
        vocab_in = n_elem + 2 * args.n_keys
        model = CombinedModel(
            vocab=vocab_in,
            arch="parallel",
            d_model=args.d_model,
            d_state=args.d_state,
            k=args.k,
            gate_mode=args.gate_mode,
            gate_state=False if args.gate_mode == "sthresh" else args.gate_state,
            n_slots=args.n_slots,
            d_key=args.d_key,
            vocab_out=n_elem,
            write_rule=args.write_rule,
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        gen = torch.Generator().manual_seed(train_seed)
        best_val = -1.0
        high_streak = 0
        lr_scale = 1.0

        for step in range(1, args.steps + 1):
            cur_lr = args.lr * lr_scale * min(1.0, step / max(1, args.warmup))
            for gp in opt.param_groups:
                gp["lr"] = cur_lr
            tok, tgt, trk, sm, qm = sample_batch_kv(
                table_t,
                args.bs,
                args.seq_len,
                args.density,
                args.n_keys,
                args.p_store,
                args.p_query,
                gen,
                device,
                allow_rebind=args.allow_rebind,
            )
            aw, ar = (
                disjoint_codebook_masks(tok, n_elem, args.n_keys, args.n_slots)
                if args.disjoint_codebook
                else (None, None)
            )
            opt.zero_grad(set_to_none=True)
            logits = model(
                tok,
                mask=trk if args.gate_mode == "oracle" else None,
                write_mask=sm if args.oracle_write else None,
                aw_over=aw,
                ar_over=ar,
            )
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1))
            g = model.gates()
            if g is not None and args.gate_mode != "oracle":
                loss = loss + args.rate_weight * (g.mean() - 1.2 * args.density) ** 2
            if not args.oracle_write:
                loss = loss + args.write_weight * write_rate_penalty(
                    model, target=args.p_store, floor=True
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            if step % args.eval_every == 0 or step == args.steps:
                train_acc = (logits.argmax(-1) == tgt).float().mean().item()
                if lr_scale == 1.0:
                    high_streak = high_streak + 1 if train_acc > 0.9 else 0
                    if high_streak >= 2:
                        lr_scale = 0.1
                val_m = eval_joint(
                    model,
                    table_t,
                    args.seq_len,
                    args.density,
                    args.n_keys,
                    args.p_store,
                    args.p_query,
                    args.allow_rebind,
                    args.gate_mode == "oracle",
                    args.oracle_write,
                    args.disjoint_codebook,
                    args.n_slots,
                    device,
                    seed=val_seed,
                    batch_size=args.bs,
                )
                print(
                    f"step {step:6d} | loss {loss.item():.4f} | val query={val_m['query_acc']:.4f} "
                    f"track={val_m['track_acc']:.4f}",
                    flush=True,
                )
                if val_m["query_acc"] > best_val:
                    best_val = val_m["query_acc"]
                    torch.save(dict(model=model.state_dict(), step=step, val=val_m), args.out_dir / "best_val.pt")

        best_state = torch.load(args.out_dir / "best_val.pt", map_location=device, weights_only=False)
        model.load_state_dict(best_state["model"])
        test_in = eval_joint(
            model, table_t, args.seq_len, args.density, args.n_keys, args.p_store, args.p_query, args.allow_rebind,
            args.gate_mode == "oracle", args.oracle_write, args.disjoint_codebook, args.n_slots, device, seed=test_seed, batch_size=args.bs
        )
        test_long = eval_joint(
            model, table_t, args.eval_len, args.density, args.n_keys, args.p_store, args.p_query, args.allow_rebind,
            args.gate_mode == "oracle", args.oracle_write, args.disjoint_codebook, args.n_slots, device, seed=test_seed + 1, batch_size=args.bs
        )
        res = dict(task="joint", best_val_query_acc=best_val, test_in_len=test_in, test_eval_len=test_long)
        print("Held-out test (best_val.pt):", json.dumps(res, indent=2))
        (args.out_dir / "summary.json").write_text(json.dumps(res, indent=2) + "\n")

    else:  # mqar
        model = CombinedModel(
            vocab=args.vocab,
            arch="egam_only",
            d_model=args.d_model,
            d_state=args.d_state,
            k=args.k,
            n_slots=args.n_slots,
            d_key=args.d_key,
            write_rule=args.write_rule,
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        rng = np.random.default_rng(train_seed)
        best_val = -1.0

        for step in range(1, args.steps + 1):
            x, y = make_mqar_batch(args.vocab, args.seq_len, args.num_pairs, batch_size=args.bs, rng=rng)
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=IGNORE_INDEX)
            loss = loss + 0.2 * write_rate_penalty(model, target=args.num_pairs / args.seq_len, floor=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            if step % args.eval_every == 0 or step == args.steps:
                val_acc = eval_mqar(model, args.vocab, args.seq_len, args.num_pairs, device, seed=val_seed, batch_size=args.bs)
                print(f"step {step:6d} | loss {loss.item():.4f} | val_acc={val_acc:.4f}", flush=True)
                if val_acc > best_val:
                    best_val = val_acc
                    torch.save(dict(model=model.state_dict(), step=step, val_acc=val_acc), args.out_dir / "best_val.pt")

        best_state = torch.load(args.out_dir / "best_val.pt", map_location=device, weights_only=False)
        model.load_state_dict(best_state["model"])
        test_acc = eval_mqar(model, args.vocab, args.seq_len, args.num_pairs, device, seed=test_seed, batch_size=args.bs)
        res = dict(task="mqar", best_val_acc=best_val, test_acc=test_acc)
        print("Held-out test (best_val.pt):", json.dumps(res, indent=2))
        (args.out_dir / "summary.json").write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
