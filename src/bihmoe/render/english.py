from __future__ import annotations
from typing import Dict, List

def _name_key(k: int) -> str:
    return f"Key-{k}"

def _name_mid(m: int) -> str:
    return f"Mid-{m}"

def _name_val(v: int) -> str:
    return f"Value-{v}"

# --- BindQuery ---
def render_bind_query_q(record: Dict) -> str:
    pairs: List[List[int]] = record["pairs"]
    query_k: int = record["query_k"]
    fmt: str = record.get("fmt", "train")
    gap_max: int = record.get("gap_max", 0)

    lines = []
    lines.append("Task: Given key→value bindings, answer the value for the queried key.")
    lines.append(f"Bindings ({len(pairs)}):")
    for k, v in pairs:
        lines.append(f"  {_name_key(k)} → {_name_val(v)}")
    lines.append(f"Query: What is the value for {_name_key(query_k)}?")
    if fmt in ("perturb_gap", "braid"):
        lines.append(f"(Encoding mode: {fmt}, gap_max={gap_max})")
    return "\n".join(lines)

def render_bind_query_a(value_token: int) -> str:
    return f"Answer: {_name_val(value_token)}"

# --- TwoHopBind ---
def render_twohop_q(record: Dict) -> str:
    f_pairs: List[List[int]] = record["f_pairs"]
    g_pairs: List[List[int]] = record["g_pairs"]
    query_k: int = record["query_k"]
    fmt: str = record.get("fmt", "train")
    gap_max: int = record.get("gap_max", 0)

    lines = []
    lines.append("Task: Two-hop binding. You have f: Key→Mid and g: Mid→Value. Answer g(f(query_key)).")
    lines.append(f"f bindings ({len(f_pairs)}):")
    for k, m in f_pairs:
        lines.append(f"  {_name_key(k)} → {_name_mid(m)}")
    lines.append(f"g bindings ({len(g_pairs)}):")
    for m, v in g_pairs:
        lines.append(f"  {_name_mid(m)} → {_name_val(v)}")
    lines.append(f"Query: What is g(f({_name_key(query_k)}))?")
    if fmt in ("perturb_gap", "braid"):
        lines.append(f"(Encoding mode: {fmt}, gap_max={gap_max})")
    return "\n".join(lines)

def render_twohop_a(value_token: int) -> str:
    return f"Answer: {_name_val(value_token)}"
