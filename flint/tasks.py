"""Synthetic benchmarks for state tracking, associative recall, and joint tracking+recall.

Tasks included (Sections 5.2--5.3, Tables 2--3, Appendix D):
    1. Sparse uniform group word problem (``sample_batch``, Table 2 & Table 8):
       running product in finite groups ``Z5, S3, S4, A5, S5`` with non-identity event rate ``rho``.
    2. Contextual TOGGLE group word problem (``sample_batch_inert``, Table 2):
       TOGGLE tokens flip whether subsequent group tokens take effect.
    3. Joint keyed state tracking (``sample_batch_kv``, Table 3 & Table 11):
       compose group updates while ``STORE_k`` binds the running product and ``QUERY_k``
       retrieves the saved product (supports ``allow_rebind=False`` and ``allow_rebind=True``).
    4. Multi-Query Associative Recall / MQAR (``make_mqar_batch``, Table 10).
"""

from __future__ import annotations

from itertools import permutations

import numpy as np
import torch

IGNORE_INDEX = -100


# ---------------------------------------------------------------------------
# Finite group word problems
# ---------------------------------------------------------------------------

def _perm_compose(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(b[a[i]] for i in range(len(a)))


def _perm_parity(p: tuple[int, ...]) -> int:
    seen = [False] * len(p)
    parity = 0
    for i in range(len(p)):
        if seen[i]:
            continue
        j, clen = i, 0
        while not seen[j]:
            seen[j] = True
            j = p[j]
            clen += 1
        parity ^= (clen - 1) & 1
    return parity


def make_group(name: str) -> tuple[np.ndarray, int]:
    """Build multiplication table ``(table [n, n], n)`` with index 0 as identity."""
    name = name.lower()
    if name.startswith("z"):
        n = int(name[1:])
        idx = np.arange(n)
        table = (idx[:, None] + idx[None, :]) % n
        return table.astype(np.int64), n
    if name.startswith("s") or name.startswith("a"):
        deg = int(name[1:])
        elems = list(permutations(range(deg)))
        if name.startswith("a"):
            elems = [p for p in elems if _perm_parity(p) == 0]
        ident = tuple(range(deg))
        elems.sort(key=lambda p: (p != ident,) + p)
        index = {p: i for i, p in enumerate(elems)}
        n = len(elems)
        table = np.zeros((n, n), dtype=np.int64)
        for i, a in enumerate(elems):
            for j, b in enumerate(elems):
                table[i, j] = index[_perm_compose(a, b)]
        return table, n
    raise ValueError(f"Unsupported group name: {name}")


def sample_batch(
    table_t: torch.Tensor,
    batch_size: int,
    seq_len: int,
    density: float,
    gen: torch.Generator,
    device: torch.device | str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample sparse uniform group word problem: ``(tokens, targets, event_mask)``."""
    n = table_t.shape[0]
    mask = (torch.rand(batch_size, seq_len, generator=gen) < density).to(device)
    nonid = torch.randint(1, n, (batch_size, seq_len), generator=gen).to(device)
    tokens = torch.where(mask, nonid, torch.zeros_like(nonid))
    targets = torch.empty(batch_size, seq_len, dtype=torch.long, device=device)
    state = torch.zeros(batch_size, dtype=torch.long, device=device)
    for t in range(seq_len):
        state = table_t[state, tokens[:, t]]
        targets[:, t] = state
    return tokens, targets, mask


def sample_batch_inert(
    table_t: torch.Tensor,
    batch_size: int,
    seq_len: int,
    density: float,
    p_toggle: float,
    gen: torch.Generator,
    device: torch.device | str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample contextual TOGGLE group word problem: ``(tokens, targets, event_mask, active_mask)``."""
    n = table_t.shape[0]
    tog = torch.rand(batch_size, seq_len, generator=gen) < p_toggle
    grp = (torch.rand(batch_size, seq_len, generator=gen) < density) & ~tog
    nonid = torch.randint(1, n, (batch_size, seq_len), generator=gen)
    tokens = torch.where(grp, nonid, torch.zeros_like(nonid))
    tokens = torch.where(tog, torch.full_like(tokens, n), tokens)
    tokens, tog = tokens.to(device), tog.to(device)
    flips = tog.cumsum(1)
    active = ((flips - tog.long()) % 2) == 0
    event = (tokens >= 1) & (tokens < n) & active
    targets = torch.empty(batch_size, seq_len, dtype=torch.long, device=device)
    state = torch.zeros(batch_size, dtype=torch.long, device=device)
    for t in range(seq_len):
        applied = torch.where(event[:, t], tokens[:, t], torch.zeros_like(state))
        state = table_t[state, applied]
        targets[:, t] = state
    return tokens, targets, event, active


def sample_batch_kv(
    table_t: torch.Tensor,
    batch_size: int,
    seq_len: int,
    density: float,
    n_keys: int,
    p_store: float,
    p_query: float,
    gen: torch.Generator,
    device: torch.device | str,
    allow_rebind: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample joint keyed state tracking (Table 3): ``(tokens, targets, track_mask, store_mask, query_mask)``."""
    n = table_t.shape[0]
    r_type = torch.rand(batch_size, seq_len, generator=gen)
    r_dens = torch.rand(batch_size, seq_len, generator=gen)
    key_pick = torch.randint(0, n_keys, (batch_size, seq_len), generator=gen)
    nonid = torch.randint(1, n, (batch_size, seq_len), generator=gen)

    tokens = torch.zeros(batch_size, seq_len, dtype=torch.long)
    targets = torch.zeros(batch_size, seq_len, dtype=torch.long)
    track = torch.zeros(batch_size, seq_len, dtype=torch.bool)
    store_m = torch.zeros(batch_size, seq_len, dtype=torch.bool)
    query_m = torch.zeros(batch_size, seq_len, dtype=torch.bool)
    state = torch.zeros(batch_size, dtype=torch.long)
    bound = torch.zeros(batch_size, n_keys, dtype=torch.long)
    has = torch.zeros(batch_size, n_keys, dtype=torch.bool)
    table = table_t.cpu()
    key_arange = torch.arange(n_keys).unsqueeze(0)

    for t in range(seq_len):
        k = key_pick[:, t]
        is_store = r_type[:, t] < p_store
        if not allow_rebind:
            is_store = is_store & ~has.gather(1, k.unsqueeze(1)).squeeze(1)
        want_q = (r_type[:, t] >= p_store) & (r_type[:, t] < p_store + p_query)
        can_q = want_q & has.gather(1, k.unsqueeze(1)).squeeze(1)
        is_grp = ~is_store & ~can_q
        ev = is_grp & (r_dens[:, t] < density)
        g_tok = torch.where(ev, nonid[:, t], torch.zeros(batch_size, dtype=torch.long))
        state = torch.where(ev, table[state, g_tok], state)
        tokens[:, t] = torch.where(
            is_store, n + k, torch.where(can_q, n + n_keys + k, g_tok)
        )
        key_match = is_store.unsqueeze(1) & (key_arange == k.unsqueeze(1))
        bound = torch.where(key_match, state.unsqueeze(1).expand(-1, n_keys), bound)
        has = has | key_match
        targets[:, t] = torch.where(
            can_q, bound.gather(1, k.unsqueeze(1)).squeeze(1), state
        )
        track[:, t] = ev
        store_m[:, t] = is_store
        query_m[:, t] = can_q

    return (
        tokens.to(device),
        targets.to(device),
        track.to(device),
        store_m.to(device),
        query_m.to(device),
    )


# ---------------------------------------------------------------------------
# Multi-Query Associative Recall (MQAR)
# ---------------------------------------------------------------------------

def _power_law_slots(
    space: int,
    num_queries: int,
    rng: np.random.Generator,
    power_a: float,
) -> np.ndarray:
    max_slots = space // 2
    gaps = np.arange(1, max_slots + 1, dtype=np.float64)
    probs = gaps ** (power_a - 1.0)
    probs /= probs.sum()
    chosen = rng.choice(max_slots, size=num_queries, replace=False, p=probs)
    return 2 * chosen


def make_mqar_batch(
    vocab_size: int,
    seq_len: int,
    num_pairs: int,
    num_queries: int | None = None,
    batch_size: int = 1,
    rng: np.random.Generator | None = None,
    power_a: float = 0.01,
    random_non_queries: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate one Multi-Query Associative Recall (MQAR) batch (Table 10)."""
    if rng is None:
        rng = np.random.default_rng()
    if num_queries is None:
        num_queries = num_pairs
    if num_queries > num_pairs:
        raise ValueError(f"num_queries ({num_queries}) > num_pairs ({num_pairs})")
    if 2 * num_pairs + 2 * num_queries > seq_len:
        raise ValueError(
            f"seq_len ({seq_len}) too short for {num_pairs} pairs and {num_queries} queries."
        )

    half = (vocab_size - 1) // 2
    key_pool = np.arange(1, 1 + half)
    val_pool = np.arange(1 + half, 1 + 2 * half)

    inputs = np.zeros((batch_size, seq_len), dtype=np.int64)
    targets = np.full((batch_size, seq_len), IGNORE_INDEX, dtype=np.int64)
    written = np.zeros((batch_size, seq_len), dtype=bool)
    kv_span = 2 * num_pairs

    for b in range(batch_size):
        keys = rng.choice(key_pool, size=num_pairs, replace=False)
        vals = rng.choice(val_pool, size=num_pairs, replace=True)
        inputs[b, 0:kv_span:2] = keys
        inputs[b, 1:kv_span:2] = vals
        written[b, :kv_span] = True

        qidx = rng.choice(num_pairs, size=num_queries, replace=False)
        slots = _power_law_slots(seq_len - kv_span, num_queries, rng, power_a)
        for q, slot in zip(qidx, slots):
            pos = kv_span + slot
            inputs[b, pos] = keys[q]
            targets[b, pos] = vals[q]
            written[b, pos] = True

    if random_non_queries:
        gap = ~written
        inputs[gap] = rng.integers(1, vocab_size, size=int(gap.sum()))

    return torch.from_numpy(inputs), torch.from_numpy(targets)


def mqar_accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """Exact-match query accuracy over positions where ``targets != IGNORE_INDEX``."""
    mask = targets != IGNORE_INDEX
    if not mask.any():
        return 0.0
    preds = logits.argmax(dim=-1)
    return (preds[mask] == targets[mask]).float().mean().item()
