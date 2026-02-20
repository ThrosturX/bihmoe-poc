from __future__ import annotations
from typing import Dict, List, Tuple

def _name_key(k: int) -> str:
    # deterministic readable alias
    return f"Key-{k}"

def _name_val(v: int) -> str:
    return f"Value-{v}"

def render_bind_query_q(record: Dict) -> str:
    pairs: List[List[int]] = record["pairs"]
    query_k: int = record["query_k"]
    fmt: str = record.get("fmt", "train")
    gap_max: int = record.get("gap_max", 0)

    lines = []
    lines.append(f"Task: Given key→value bindings, answer the value for the queried key.")
    lines.append(f"Bindings ({len(pairs)}):")
    for k, v in pairs:
        lines.append(f"  {_name_key(k)} → {_name_val(v)}")
    lines.append(f"Query: What is the value for {_name_key(query_k)}?")
    if fmt == "perturb_gap":
        lines.append(f"(Note: token-level encoding uses variable gaps up to {gap_max} noise tokens between key and value.)")
    return "\n".join(lines)

def render_bind_query_a(value_token: int) -> str:
    return f"Answer: { _name_val(value_token) }"
