from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple
import random

# Token conventions (small, explicit)
PAD = 0
BOS = 1
SEP = 2
NOISE0 = 3  # noise tokens are 3..(3+noise_vocab-1)

@dataclass
class BindQueryRecord:
    pairs: List[Tuple[int, int]]   # [(k,v),...]
    query_k: int
    fmt: str                       # "train" or "perturb_gap"
    gap_max: int                   # max noise tokens inserted between k and v (perturb only)

def _rand_pairs(rng: random.Random, n_pairs: int, key_ids: List[int], val_ids: List[int]) -> List[Tuple[int,int]]:
    # sample without replacement for keys to avoid duplicates (simplifies evaluation)
    keys = rng.sample(key_ids, k=n_pairs)
    vals = rng.sample(val_ids, k=n_pairs)
    return list(zip(keys, vals))

def make_record(
    rng: random.Random,
    n_pairs: int,
    key_ids: List[int],
    val_ids: List[int],
    fmt: str = "train",
    gap_max: int = 0,
) -> BindQueryRecord:
    pairs = _rand_pairs(rng, n_pairs, key_ids, val_ids)
    query_k, target_v = rng.choice(pairs)
    return BindQueryRecord(pairs=pairs, query_k=query_k, fmt=fmt, gap_max=gap_max)

def solve(record: BindQueryRecord) -> int:
    # deterministic lookup
    m = {k: v for (k, v) in record.pairs}
    return m[record.query_k]

def encode(
    record: BindQueryRecord,
    vocab_size: int,
    noise_vocab: int = 16,
    max_len: int = 256,
) -> Tuple[List[int], int]:
    """
    Returns:
      input_ids: list[int]
      target_id: int (value token)
    Formats:
      - train: [BOS, k1, v1, k2, v2, ..., SEP, query_k]
      - perturb_gap: inserts random NOISE tokens between each k and v:
          [BOS, k1, noise*, v1, k2, noise*, v2, ..., SEP, query_k]
    """
    rng = random.Random(hash((tuple(record.pairs), record.query_k, record.fmt, record.gap_max)) & 0xffffffff)

    ids: List[int] = [BOS]
    for (k, v) in record.pairs:
        ids.append(k)
        if record.fmt == "perturb_gap":
            gap = rng.randint(0, max(0, record.gap_max))
            for _ in range(gap):
                ids.append(NOISE0 + rng.randint(0, noise_vocab - 1))
        ids.append(v)

    ids.append(SEP)
    ids.append(record.query_k)

    # truncate/pad handled in collate; ensure within vocab
    for t in ids:
        if t < 0 or t >= vocab_size:
            raise ValueError(f"token {t} out of vocab_size {vocab_size}")

    target = solve(record)
    if target < 0 or target >= vocab_size:
        raise ValueError(f"target {target} out of vocab_size {vocab_size}")

    if len(ids) > max_len:
        ids = ids[:max_len]
    return ids, target

def record_to_json(record: BindQueryRecord) -> Dict:
    return asdict(record)
