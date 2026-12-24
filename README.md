# Pay at the Event (FLINT + EGAM)

**Pay at the Event: Event-Conditioned Recurrent State Tracking and Associative Recall**

**ICLR 2027**

[![Project Page](https://img.shields.io/badge/Project%20Page-FLINT--EGAM-0E6B53?style=flat-square)](https://brain-inspired-computing-lab.github.io/FLINT-EGAM/)
[![arXiv](https://img.shields.io/badge/arXiv-2612.38664-b31b1b?style=flat-square)](https://arxiv.org/abs/2612.38664)
[![ICLR 2027](https://img.shields.io/badge/ICLR-2027-1F3666?style=flat-square)](https://arxiv.org/abs/2612.38664)

---

This repository provides the official PyTorch implementation of **FLINT** and **EGAM**, an event-conditioned recurrent block that separates expensive state-transition work from bounded associative storage:

- **FLINT: Event-conditioned Householder transitions (Eqs. 2–6, Algorithm 1).** Maintains a per-token diagonal carry while applying `k` generalized Householder reflections only at selected events. With precomputed or shadow-state gates (Eq. 10), inter-event segments fold in parallel, so sequential transition depth grows with fired events `E` rather than sequence length `L` (Eqs. 12–13).
- **EGAM: Fixed-size binary-addressed associative memory (Eqs. 7–9, 15).** Uses an immutable random binary address codebook, popcount addressing, gated additive writes (or erase-then-write replacement for rebinding, Eq. 23), and normalized binary reads so output projections use column additions only. Parallel training and constant-state streaming schedules evaluate the same read.
- **Post-training two-term APoT conversion (Eqs. 16–17).** Approximates EGAM's four input projection matrices with two-term signed power-of-two shift-add decompositions without retraining. On WikiText-103, mixer MACs drop from `0.865M` to `0.469M` per token/layer (`26.705 -> 26.709` PPL). On FineWeb-Edu (122.5M), mixer MACs drop from `1.838M` to `1.047M` (`-43.0%`, `29.355 -> 29.366` PPL).

> **Note:** This repository contains the PyTorch model implementations, Triton fused event-loop kernel (with pure-PyTorch fallback), training and evaluation scripts, post-training 2-term APoT conversion, analytical 45 nm CMOS operation/energy accounting, and unit tests. Dataset files, pretrained checkpoints, and FPGA soft-core firmware are not distributed here.

---

## Paper

**Pay at the Event: Event-Conditioned Recurrent State Tracking and Associative Recall**

Si Yong Lee, Ryangjin Lee, and Yoon Seok Yang.

*International Conference on Learning Representations (ICLR)*, 2027.

- **Paper (arXiv):** [arXiv:2612.38664](https://arxiv.org/abs/2612.38664) ([PDF](https://arxiv.org/pdf/2612.38664))
- **Project Page:** [https://brain-inspired-computing-lab.github.io/FLINT-EGAM/](https://brain-inspired-computing-lab.github.io/FLINT-EGAM/)

---

## Installation

```bash
git clone https://github.com/Brain-Inspired-Computing-Lab/FLINT-EGAM.git
cd FLINT-EGAM
pip install -e .

# Optional: Hugging Face datasets/transformers for corpus tokenization
pip install -e ".[data]"

# Optional: pytest for running unit tests
pip install -e ".[dev]"

# Optional: flash-linear-attention for published DeltaNet / Gated DeltaNet / GSA baselines
pip install -e ".[fla]"
```

Triton is used automatically on CUDA GPUs for the fused event-boundary loop (including automatic internal power-of-two padding for `d_state = 192` in the 122.5M FineWeb-Edu model). When Triton or CUDA is unavailable, execution falls back transparently to pure PyTorch.

---

## Datasets

We do **not** distribute dataset files. Use `data/prepare_data.py` to download and tokenize public corpora into GPT-2 BPE `uint16` memory-mapped streams (`train.bin`, `validation.bin`, `test.bin`):

| Corpus | Model Preset | Params | Training Tokens | Source |
|--------|--------------|--------|-----------------|--------|
| WikiText-103 | `wikitext` (8L, `d=512`, `d_state=128`, `k=2`) | 50.72M | 235.9M (14,400 steps) | [Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext) |
| FineWeb-Edu (10BT) | `fineweb` (12L, `d=768`, `d_state=192`, `k=2`) | 122.54M | 1.007B (61,440 steps) | [HuggingFaceFW/fineweb-edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) |

```bash
# Tokenize WikiText-103
python data/prepare_data.py --dataset wikitext103 --out_dir ./data/wikitext103

# Tokenize document-disjoint FineWeb-Edu subset (SHA-256 mod 1000 split)
python data/prepare_data.py --dataset fineweb_edu --out_dir ./data/fineweb_edu
```

---

## Repository Structure

```text
FLINT-EGAM/
├── flint/
│   ├── __init__.py        # Public API exports
│   ├── mixers.py          # RMSNorm, HouseholderMixer (FLINT), AttnMixer, FlaMixer, GroupModel
│   ├── egam.py            # EGAM binary-addressed associative memory (parallel & recurrent schedules)
│   ├── scan.py            # Exact event-boundary execution (Algorithm 1, Eq. 12)
│   ├── fused.py           # Fused Triton event-loop kernel (with d_state padding & PyTorch fallback)
│   ├── lm.py              # PDiagMixer, LMBlock, LMModel, WikiText-103 & FineWeb-Edu presets
│   ├── combined.py        # CombinedBlock & CombinedModel for synthetic joint tracking + recall
│   ├── apot.py            # Post-training 2-term APoT shift-and-add conversion (Eqs. 16–17)
│   └── tasks.py           # Sparse/contextual group word problems, keyed tracking, and MQAR
├── data/
│   ├── __init__.py
│   └── prepare_data.py    # WikiText-103 & FineWeb-Edu GPT-2 BPE tokenization
├── tests/
│   └── test_flint_egam.py # Unit tests (norm bound, scan & schedule parity, APoT, presets, Triton)
├── train_lm.py            # Unified language-model trainer (WikiText-103, FineWeb-Edu, APoT eval)
├── train_synthetic.py     # Synthetic state-tracking, joint tracking+recall, and MQAR trainer
├── eval.py                # Evaluation, paired 2-term APoT check & schedule-equivalence verifier
├── energy_analysis.py     # Analytical 45 nm CMOS mixer budgets & arithmetic-energy ledger (Appendix A)
├── pyproject.toml
├── setup.py
└── LICENSE
```

---

## Training

### Language Models (Tables 4–6)

```bash
# WikiText-103 (50.72M, 8L-512D, ~236M tokens) + paired 2-term APoT evaluation
python train_lm.py --preset wikitext --arm combined --data_dir ./data/wikitext103 \
    --out_dir ./checkpoints/wikitext_combined_s1234 --seed 1234 --fast --compile_egam --eval_apot

# FineWeb-Edu (122.54M, 12L-768D, ~1.007B tokens)
python train_lm.py --preset fineweb --arm combined --data_dir ./data/fineweb_edu \
    --out_dir ./checkpoints/fineweb_combined_s1234 --seed 1234 --fast --compile_egam --eval_apot

# Ablation and reference arms (parameter-matched automatically via GELU MLP width)
python train_lm.py --preset wikitext --arm flint --data_dir ./data/wikitext103 --beta2 0.95 --fast
python train_lm.py --preset wikitext --arm egam --data_dir ./data/wikitext103 --compile_egam --eval_apot
python train_lm.py --preset wikitext --arm attn --data_dir ./data/wikitext103 --lr 3e-4 --beta2 0.95
```

### Synthetic State Tracking, Joint Recall, and MQAR (Tables 2, 3, 10, 11)

```bash
# Sparse S5 tracking with learned LIF gate (Table 2)
python train_synthetic.py --task group --group s5 --gate_mode lif --gate_state --density 0.1

# Contextual TOGGLE S5 with shadow-state threshold gate (Table 2)
python train_synthetic.py --task contextual --group s5 --gate_mode sthresh --density 0.1

# Joint keyed state tracking: store-once (Table 3) and erase-then-write rebinding (Table 11)
python train_synthetic.py --task joint --group s5 --gate_mode lif --gate_state
python train_synthetic.py --task joint --group s5 --gate_mode oracle --oracle_write --allow_rebind --write_rule erase --disjoint_codebook

# Multi-Query Associative Recall (Table 10)
python train_synthetic.py --task mqar --num_pairs 16 --seq_len 256
```

---

## Evaluation & Verification

```bash
# Evaluate a checkpoint on validation/test split with paired 2-term APoT & schedule equivalence checks
python eval.py --checkpoint ./checkpoints/wikitext_combined_s1234/final.pt \
    --data_dir ./data/wikitext103 --split validation --eval_apot --check_schedule_equivalence
```

---

## Analytical Arithmetic & Energy Accounting

```bash
# Reproduce Table 4 & Table 6 mixer MAC/AC/state budgets and Appendix A 45 nm subtotal
python energy_analysis.py --preset both
```

---

## Tests

```bash
pytest tests/test_flint_egam.py -v
```

---

## License

Apache License 2.0 (see [LICENSE](LICENSE)).

---

## Acknowledgments

This work was supported by the Technology Innovation Program (RS-2026-25615326) funded by the Ministry of Trade, Industry and Resources (MOTIR, Korea), and by the National Research Foundation of Korea (NRF) grant funded by the Korean government (MSIT) (RS-2026-25600356).

---

## Citation

If you use FLINT or EGAM in your research, please cite our ICLR 2027 paper:

```bibtex
@inproceedings{lee2027pay,
  title         = {Pay at the Event: Event-Conditioned Recurrent State Tracking and Associative Recall},
  author        = {Lee, Si Yong and Lee, Ryangjin and Yang, Yoon Seok},
  booktitle     = {International Conference on Learning Representations (ICLR)},
  year          = {2027},
  eprint        = {2612.38664},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.38664}
}
```
