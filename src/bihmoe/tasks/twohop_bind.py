from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple
import random
import json
import zlib

PAD = 0
BOS = 1
SEP = 2
NOISE0 = 3  # noise tokens are 3..(3+noise_vocab-1)

@dataclass
class TwoHopBindRecord:
    f_pairs: List[Tuple[int, int]]  # K -> M
    g_pairs: List[Tuple[int, int]]  # M -> V
    query_k: int
    fmt: str                        # "train" | "perturb_gap" | "braid"
    gap_max: int

def _stable_seed_from_record(record: TwoHopBindRecord) -> int:
    payload = json.dumps(asdict(record), sort_keys=True).encode("utf-8")
    return zlib.crc32(payload) & 0xffffffff

def _add_noise(rng: random.Random, ids: List[int], noise_vocab: int, gap_max: int) -> None:
    if gap_max <= 0:
        return
    gap = rng.randint(0, gap_max)
    for _ in range(gap):
        ids.append(NOISE0 + rng.randint(0, noise_vocab - 1))

def make_record(
    rng: random.Random,
    n_pairs: int,
    key_ids: List[int],
    mid_ids: List[int],
    val_ids: List[int],
    fmt: str = "train",
    gap_max: int = 0,
) -> TwoHopBindRecord:
    # sample unique keys and mids
    keys = rng.sample(key_ids, k=n_pairs)
    mids = rng.sample(mid_ids, k=n_pairs)

    # f: K->M (aligned lists)
    f_pairs = list(zip(keys, mids))

    # g: M->V for exactly those mids (keeps two-hop well-defined)
    vals = rng.sample(val_ids, k=n_pairs)
    g_pairs = list(zip(mids, vals))

    # query picks one key from f_pairs
    query_k, _m = rng.choice(f_pairs)

    return TwoHopBindRecord(
        f_pairs=f_pairs,
        g_pairs=g_pairs,
        query_k=query_k,
        fmt=fmt,
        gap_max=gap_max,
    )

def solve(record: TwoHopBindRecord) -> int:
    f = {k: m for (k, m) in record.f_pairs}
    g = {m: v for (m, v) in record.g_pairs}
    m = f[record.query_k]
    return g[m]

def encode(
    record: TwoHopBindRecord,
    vocab_size: int,
    noise_vocab: int = 16,
    max_len: int = 256,
) -> Tuple[List[int], int]:
    """
    Formats:
      - train:
        [BOS, k1, m1, k2, m2, ..., SEP, m1, v1, m2, v2, ..., SEP, query_k]

      - perturb_gap:
        same as train, but with random NOISE tokens inserted between elements (up to gap_max)

      - braid (breaks adjacency shortcuts):
        [BOS,
           k1, noise*, k2, noise*, ..., SEP,
           m1, noise*, m2, noise*, ..., SEP,
           m1, noise*, m2, noise*, ..., SEP,
           v1, noise*, v2, noise*, ..., SEP,
           query_k
        ]
        Here, k_i aligns with m_i (in the first two blocks), and m_i aligns with v_i (in the next two blocks).
    """
    rng = random.Random(_stable_seed_from_record(record))

    ids: List[int] = [BOS]

    if record.fmt in ("train", "perturb_gap"):
        # f block: (k,m) pairs
        for (k, m) in record.f_pairs:
            ids.append(k)
            if record.fmt == "perturb_gap":
                _add_noise(rng, ids, noise_vocab, record.gap_max)
            ids.append(m)
            if record.fmt == "perturb_gap":
                _add_noise(rng, ids, noise_vocab, record.gap_max)
        ids.append(SEP)

        # g block: (m,v) pairs
        for (m, v) in record.g_pairs:
            ids.append(m)
            if record.fmt == "perturb_gap":
                _add_noise(rng, ids, noise_vocab, record.gap_max)
            ids.append(v)
            if record.fmt == "perturb_gap":
                _add_noise(rng, ids, noise_vocab, record.gap_max)
        ids.append(SEP)
        ids.append(record.query_k)

    elif record.fmt == "braid":
        # keys block
        for (k, _m) in record.f_pairs:
            ids.append(k)
            _add_noise(rng, ids, noise_vocab, record.gap_max)
        ids.append(SEP)

        # mids block for f (aligned with keys)
        for (_k, m) in record.f_pairs:
            ids.append(m)
            _add_noise(rng, ids, noise_vocab, record.gap_max)
        ids.append(SEP)

        # mids block for g (aligned with vals)
        for (m, _v) in record.g_pairs:
            ids.append(m)
            _add_noise(rng, ids, noise_vocab, record.gap_max)
        ids.append(SEP)

        # vals block
        for (_m, v) in record.g_pairs:
            ids.append(v)
            _add_noise(rng, ids, noise_vocab, record.gap_max)
        ids.append(SEP)

        ids.append(record.query_k)

    else:
        raise ValueError(f"Unknown fmt={record.fmt}")

    # bounds check
    for t in ids:
        if t < 0 or t >= vocab_size:
            raise ValueError(f"token {t} out of vocab_size {vocab_size}")
    target = solve(record)
    if target < 0 or target >= vocab_size:
        raise ValueError(f"target {target} out of vocab_size {vocab_size}")

    if len(ids) > max_len:
        ids = ids[:max_len]
    return ids, target

def record_to_json(record: TwoHopBindRecord) -> Dict:
    return asdict(record)
