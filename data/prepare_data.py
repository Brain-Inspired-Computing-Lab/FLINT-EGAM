"""Prepare GPT-2 BPE uint16 token streams for WikiText-103 and FineWeb-Edu (Appendix C.4--C.5).

We do not distribute dataset files. This script downloads the public corpora from
Hugging Face and tokenizes them into memory-mapped ``{train,validation,test}.bin`` files.

Examples:
    python data/prepare_data.py --dataset wikitext103 --out_dir ./data/wikitext103
    python data/prepare_data.py --dataset fineweb_edu --out_dir ./data/fineweb_edu
"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path

import numpy as np


def prepare_wikitext103(out_dir: Path) -> None:
    """Tokenize Salesforce/wikitext (wikitext-103-raw-v1) with GPT-2 BPE."""
    from datasets import load_dataset
    from transformers import AutoTokenizer

    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained("gpt2")
    tok.model_max_length = 10**12
    eos = tok.eos_token_id
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1")

    for split in ("train", "validation", "test"):
        out_path = out_dir / f"{split}.bin"
        if out_path.exists():
            print(f"Skipping existing {out_path}")
            continue
        ids: list[int] = []
        buf: list[str] = []
        for row in ds[split]["text"]:
            if row.startswith(" = ") and buf:
                ids.extend(tok("".join(buf))["input_ids"])
                ids.append(eos)
                buf = []
            buf.append(row)
        if buf:
            ids.extend(tok("".join(buf))["input_ids"])
            ids.append(eos)
        arr = np.asarray(ids, dtype=np.uint16)
        arr.tofile(out_path)
        print(f"wikitext103/{split}: {len(arr):,} tokens -> {out_path}")


def prepare_fineweb_edu(
    out_dir: Path,
    train_tokens: int = 1_050_000_000,
    val_tokens: int = 2_000_000,
    test_tokens: int = 2_000_000,
    shard_seed: int = 20260919,
) -> None:
    """Tokenize a deterministic SHA-256 document-disjoint split of FineWeb-Edu 10BT (Appendix C.5).

    Parquet shards under ``sample/10BT/`` are shuffled once with ``shard_seed`` (20260919).
    Documents are assigned by the first 8 hex digits of ``SHA256(text)`` modulo 1000:
        - residues 0..4    -> validation
        - residues 5..9    -> test (reserved)
        - residues 10..999 -> train
    """
    import random

    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download
    from transformers import AutoTokenizer

    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained("gpt2")
    tok.model_max_length = 10**12
    eos = tok.eos_token_id

    repo = "HuggingFaceFW/fineweb-edu"
    all_files = HfApi().list_repo_files(repo, repo_type="dataset")
    shards = sorted(f for f in all_files if f.startswith("sample/10BT/") and f.endswith(".parquet"))
    random.Random(shard_seed).shuffle(shards)

    limits = {"train": train_tokens, "validation": val_tokens, "test": test_tokens}
    counts = {k: 0 for k in limits}
    files = {k: open(out_dir / f"{k}.bin", "wb") for k in limits}

    try:
        for shard in shards:
            local_path = hf_hub_download(repo, shard, repo_type="dataset")
            parquet = pq.ParquetFile(local_path)
            for rg in range(parquet.num_row_groups):
                texts = parquet.read_row_group(rg, columns=["text"]).column("text").to_pylist()
                for text in texts:
                    h = hashlib.sha256(text.encode("utf-8")).hexdigest()
                    bucket = int(h[:8], 16) % 1000
                    split = "validation" if bucket < 5 else "test" if bucket < 10 else "train"
                    if counts[split] >= limits[split]:
                        continue
                    ids = tok.encode(text, add_special_tokens=False) + [eos]
                    np.asarray(ids, dtype=np.uint16).tofile(files[split])
                    counts[split] += len(ids)
                if all(counts[k] >= limits[k] for k in limits):
                    break
            if all(counts[k] >= limits[k] for k in limits):
                break
    finally:
        for f in files.values():
            f.close()

    for split, n in counts.items():
        print(f"fineweb_edu/{split}: {n:,} tokens -> {out_dir / f'{split}.bin'}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare GPT-2 BPE token streams.")
    ap.add_argument("--dataset", required=True, choices=["wikitext103", "fineweb_edu"])
    ap.add_argument("--out_dir", type=Path, required=True)
    args = ap.parse_args()

    if args.dataset == "wikitext103":
        prepare_wikitext103(args.out_dir)
    else:
        prepare_fineweb_edu(args.out_dir)


if __name__ == "__main__":
    main()
