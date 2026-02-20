from __future__ import annotations
import os, json, time
import random
from typing import Dict, List, Tuple

import yaml
import numpy as np
import torch
import torch.nn.functional as F

from bihmoe.models.dense import DenseModel
from bihmoe.models.structured import StructuredBiHMoE
from bihmoe.tasks.bind_query import make_record, encode, record_to_json
from bihmoe.render.english import render_bind_query_q, render_bind_query_a
from bihmoe.utils.misc import set_seed, fmt_bytes
from bihmoe.utils.metrics import accuracy

def now_run_id(tag: str) -> str:
    return time.strftime("%Y%m%d-%H%M%S") + f"_{tag}"

def amp_setup(device: torch.device, mode: str):
    """
    mode: "fp32" | "fp16" | "bf16"
    Returns: (use_amp, amp_dtype, scaler_or_none)
    """
    mode = str(mode).lower()
    if device.type != "cuda":
        return (False, None, None)

    if mode == "bf16":
        # some consumer cards may not truly support bf16; pytorch provides a helper
        try:
            if hasattr(torch.cuda, "is_bf16_supported") and not torch.cuda.is_bf16_supported():
                print("WARN: bf16 not supported on this CUDA device; falling back to fp16 AMP")
                mode = "fp16"
        except Exception:
            mode = "fp16"

    if mode == "fp16":
        scaler = torch.cuda.amp.GradScaler(enabled=True)
        return (True, torch.float16, scaler)

    if mode == "bf16":
        return (True, torch.bfloat16, torch.cuda.amp.GradScaler(enabled=False))

    return (False, None, None)

def compute_match_dense(struct_cfg: Dict, round_multiple: int = 256) -> Tuple[int,int]:
    Ls = int(struct_cfg["stem_layers"])
    Lh = int(struct_cfg["hemi_layers"])
    dff_dense = int(struct_cfg["dff_dense"])
    dff_expert = int(struct_cfg["dff_expert"])
    topk = int(struct_cfg["topk"])

    dense_layers = Ls + 2 * Lh
    moe_per_hemi = Lh // 2
    dense_per_hemi = Lh - moe_per_hemi

    ffn_units = (Ls * dff_dense) + (2 * dense_per_hemi * dff_dense) + (2 * moe_per_hemi * topk * dff_expert)
    dense_dff = ffn_units / dense_layers
    dense_dff_round = max(round_multiple, int(round_multiple * round(dense_dff / round_multiple)))
    return dense_layers, dense_dff_round

def collate(batch_ids: List[List[int]], pad_id: int, max_len: int) -> torch.Tensor:
    B = len(batch_ids)
    T = min(max(len(x) for x in batch_ids), max_len)
    out = torch.full((B, T), pad_id, dtype=torch.long)
    for i, ids in enumerate(batch_ids):
        ids = ids[:T]
        out[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
    return out

def encode_obj(r: Dict, vocab: int, noise_vocab: int, max_len: int):
    from bihmoe.tasks.bind_query import BindQueryRecord
    rec = BindQueryRecord(
        pairs=[tuple(p) for p in r["pairs"]],
        query_k=int(r["query_k"]),
        fmt=str(r.get("fmt","train")),
        gap_max=int(r.get("gap_max",0)),
    )
    return encode(rec, vocab, noise_vocab=noise_vocab, max_len=max_len)

@torch.no_grad()
def eval_split(model_s, model_d, device, use_amp: bool, amp_dtype, split_name: str, records: List[Dict], cfg: Dict) -> Dict:
    vocab = int(cfg["task"]["vocab_size"])
    max_len = int(cfg["train"]["seq_max_len"])
    noise_vocab = int(cfg["task"]["noise_vocab"])

    y_gold, y_pred_s, y_pred_d = [], [], []
    losses_s, losses_d = [], []
    disag, incorrect = [], []

    autocast_ctx = torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=(use_amp and device.type=="cuda"))

    for r in records:
        ids, tgt = encode_obj(r, vocab, noise_vocab, max_len)
        inp = collate([ids], pad_id=0, max_len=max_len).to(device)

        with autocast_ctx:
            logits_s, aux = model_s(inp, return_aux=True)
            logits_d = model_d(inp)

        loss_s = F.cross_entropy(logits_s.float(), torch.tensor([tgt], device=device))
        loss_d = F.cross_entropy(logits_d.float(), torch.tensor([tgt], device=device))

        ps = int(torch.argmax(logits_s, dim=-1).item())
        pd = int(torch.argmax(logits_d, dim=-1).item())

        y_gold.append(tgt)
        y_pred_s.append(ps)
        y_pred_d.append(pd)
        losses_s.append(float(loss_s.item()))
        losses_d.append(float(loss_d.item()))

        dk = float(aux["sym_kl"].float().item())
        disag.append(dk)
        err = 1 if ps != tgt else 0
        incorrect.append(err)

    y_gold_np = np.array(y_gold, dtype=np.int64)
    acc_s = accuracy(np.array(y_pred_s), y_gold_np)
    acc_d = accuracy(np.array(y_pred_d), y_gold_np)

    disag_np = np.array(disag, dtype=np.float64)
    incorrect_np = np.array(incorrect, dtype=np.int64)

    return {
        f"{split_name}/loss_s": float(np.mean(losses_s)),
        f"{split_name}/loss_d": float(np.mean(losses_d)),
        f"{split_name}/acc_s": acc_s,
        f"{split_name}/acc_d": acc_d,
        f"{split_name}/disagree_mean": float(disag_np.mean()),
        f"{split_name}/disagree_correct_mean": float(disag_np[incorrect_np==0].mean()) if (incorrect_np==0).any() else float("nan"),
        f"{split_name}/disagree_incorrect_mean": float(disag_np[incorrect_np==1].mean()) if (incorrect_np==1).any() else float("nan"),
    }

def build_eval_sets(cfg: Dict, seed: int) -> Dict[str, List[Dict]]:
    rng = random.Random(seed)
    tcfg = cfg["task"]
    scfg = cfg["splits"]

    key_ids = list(range(int(tcfg["key_start"]), int(tcfg["key_start"]) + int(tcfg["key_count"])))
    val_ids = list(range(int(tcfg["val_start"]), int(tcfg["val_start"]) + int(tcfg["val_count"])))

    def mk(n, nmin, nmax, fmt="train", gap_max=0):
        out = []
        for _ in range(n):
            npairs = rng.randint(nmin, nmax)
            rec = make_record(rng, npairs, key_ids, val_ids, fmt=fmt, gap_max=gap_max)
            out.append(record_to_json(rec))
        return out

    return {
        "iid": mk(int(cfg["train"]["eval_size_iid"]), int(scfg["train_pairs_min"]), int(scfg["train_pairs_max"]), fmt="train", gap_max=0),
        "ood": mk(int(cfg["train"]["eval_size_ood"]), int(scfg["ood_pairs_min"]), int(scfg["ood_pairs_max"]), fmt="train", gap_max=0),
        "pert": mk(int(cfg["train"]["eval_size_pert"]), int(scfg["train_pairs_min"]), int(scfg["train_pairs_max"]), fmt="perturb_gap", gap_max=int(scfg["pert_gap_max"])),
    }

def dump_english_examples(out_dir: str, eval_sets: Dict[str, List[Dict]], n: int = 8):
    os.makedirs(out_dir, exist_ok=True)
    from bihmoe.tasks.bind_query import BindQueryRecord, solve

    for split, recs in eval_sets.items():
        path = os.path.join(out_dir, f"examples_{split}.txt")
        with open(path, "w", encoding="utf-8") as f:
            for r in recs[:n]:
                f.write(render_bind_query_q(r))
                f.write("\n")
                rec = BindQueryRecord(pairs=[tuple(p) for p in r["pairs"]], query_k=int(r["query_k"]), fmt=r.get("fmt","train"), gap_max=int(r.get("gap_max",0)))
                gold = solve(rec)
                f.write(render_bind_query_a(gold))
                f.write("\n" + ("-"*60) + "\n")

def mem_snapshot():
    if not torch.cuda.is_available():
        return {}
    return {
        "cuda_alloc": int(torch.cuda.memory_allocated()),
        "cuda_reserved": int(torch.cuda.memory_reserved()),
        "cuda_peak": int(torch.cuda.max_memory_allocated()),
    }

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, "r", encoding="utf-8"))
    seed = int(cfg["run"]["seed"])
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True if device.type=="cuda" else False

    use_amp, amp_dtype, scaler = amp_setup(device, cfg["model_common"]["dtype"])
    vocab = int(cfg["task"]["vocab_size"])

    run_id = now_run_id(str(cfg["run"]["tag"]))
    out_dir = os.path.join(str(cfg["run"]["out_root"]), run_id)
    os.makedirs(out_dir, exist_ok=True)

    with open(os.path.join(out_dir, "config.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    # Eval sets (fixed)
    eval_sets = build_eval_sets(cfg, seed=seed + 999)
    with open(os.path.join(out_dir, "eval_sets.json"), "w", encoding="utf-8") as f:
        json.dump(eval_sets, f)
    dump_english_examples(out_dir, eval_sets, n=8)

    # Dense compute-match
    if bool(cfg["dense"].get("auto_from_struct", True)):
        dense_layers, dense_dff = compute_match_dense(cfg["structured"], int(cfg["dense"].get("round_multiple",256)))
    else:
        dense_layers = int(cfg["dense"]["layers"])
        dense_dff = int(cfg["dense"]["dff"])

    d_model = int(cfg["model_common"]["d_model"])
    n_heads = int(cfg["model_common"]["n_heads"])

    # IMPORTANT: keep weights FP32; AMP handles compute dtype
    model_d = DenseModel(vocab, d_model, n_heads, dense_layers, dense_dff, dropout=0.0, head_mode="cls", pool="mean").to(device)
    model_s = StructuredBiHMoE(
        vocab_size=vocab,
        d_model=d_model,
        n_heads=n_heads,
        n_layers_stem=int(cfg["structured"]["stem_layers"]),
        n_layers_hemi=int(cfg["structured"]["hemi_layers"]),
        d_ff_dense=int(cfg["structured"]["dff_dense"]),
        d_ff_expert=int(cfg["structured"]["dff_expert"]),
        n_experts=int(cfg["structured"]["experts"]),
        top_k=int(cfg["structured"]["topk"]),
        workspace_tokens=int(cfg["structured"]["workspace"]),
        reconcile_every=int(cfg["structured"]["reconcile_every"]),
        dropout=0.0,
    ).to(device)

    opt_d = torch.optim.AdamW(model_d.parameters(), lr=float(cfg["train"]["lr"]))
    opt_s = torch.optim.AdamW(model_s.parameters(), lr=float(cfg["train"]["lr"]))

    # Token pools
    tcfg = cfg["task"]
    key_ids = list(range(int(tcfg["key_start"]), int(tcfg["key_start"]) + int(tcfg["key_count"])))
    val_ids = list(range(int(tcfg["val_start"]), int(tcfg["val_start"]) + int(tcfg["val_count"])))

    scfg = cfg["splits"]
    train_min = int(scfg["train_pairs_min"])
    train_max = int(scfg["train_pairs_max"])

    batch = int(cfg["train"]["batch_size"])
    max_len = int(cfg["train"]["seq_max_len"])
    noise_vocab = int(cfg["task"]["noise_vocab"])
    steps = int(cfg["train"]["steps"])
    eval_every = int(cfg["train"]["eval_every"])
    grad_clip = float(cfg["train"].get("grad_clip", 1.0))

    metrics_path = os.path.join(out_dir, "metrics.jsonl")

    print("run_id:", run_id)
    print("out_dir:", out_dir)
    print("device:", device, "amp:", use_amp, "amp_dtype:", amp_dtype)
    print("dense_layers/dff:", dense_layers, dense_dff)

    autocast_ctx = torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=(use_amp and device.type=="cuda"))

    for step in range(1, steps + 1):
        rng = random.Random((seed * 1_000_000) + step)

        # Build batch
        recs = []
        tgts = []
        for _ in range(batch):
            npairs = rng.randint(train_min, train_max)
            rec = make_record(rng, npairs, key_ids, val_ids, fmt="train", gap_max=0)
            ids, tgt = encode(rec, vocab, noise_vocab=noise_vocab, max_len=max_len)
            recs.append(ids)
            tgts.append(tgt)

        inp = collate(recs, pad_id=0, max_len=max_len).to(device)
        tgt = torch.tensor(tgts, device=device, dtype=torch.long)

        # --- Structured step ---
        opt_s.zero_grad(set_to_none=True)
        with autocast_ctx:
            logits_s = model_s(inp)
            loss_s = F.cross_entropy(logits_s.float(), tgt)

        if not torch.isfinite(loss_s):
            print("NON-FINITE loss_s at step", step, "=", float(loss_s))
            break

        if scaler is not None and scaler.is_enabled():
            scaler.scale(loss_s).backward()
            scaler.unscale_(opt_s)
            torch.nn.utils.clip_grad_norm_(model_s.parameters(), grad_clip)
            scaler.step(opt_s)
        else:
            loss_s.backward()
            torch.nn.utils.clip_grad_norm_(model_s.parameters(), grad_clip)
            opt_s.step()

        # --- Dense step ---
        opt_d.zero_grad(set_to_none=True)
        with autocast_ctx:
            logits_d = model_d(inp)
            loss_d = F.cross_entropy(logits_d.float(), tgt)

        if not torch.isfinite(loss_d):
            print("NON-FINITE loss_d at step", step, "=", float(loss_d))
            break

        if scaler is not None and scaler.is_enabled():
            scaler.scale(loss_d).backward()
            scaler.unscale_(opt_d)
            torch.nn.utils.clip_grad_norm_(model_d.parameters(), grad_clip)
            scaler.step(opt_d)
            scaler.update()
        else:
            loss_d.backward()
            torch.nn.utils.clip_grad_norm_(model_d.parameters(), grad_clip)
            opt_d.step()

        # Eval + log
        if step % eval_every == 0 or step == 1:
            model_s.eval()
            model_d.eval()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()

            metrics = {"step": step, "loss_s_train": float(loss_s.item()), "loss_d_train": float(loss_d.item())}
            for split in ["iid","ood","pert"]:
                metrics.update(eval_split(model_s, model_d, device, use_amp, amp_dtype, split, eval_sets[split], cfg))

            ms = mem_snapshot()
            metrics.update(ms)
            metrics["cuda_alloc_h"] = fmt_bytes(metrics.get("cuda_alloc",0))
            metrics["cuda_reserved_h"] = fmt_bytes(metrics.get("cuda_reserved",0))
            metrics["cuda_peak_h"] = fmt_bytes(metrics.get("cuda_peak",0))

            with open(metrics_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(metrics) + "\n")

            print(json.dumps(metrics))

            model_s.train()
            model_d.train()

    print("done:", out_dir)

if __name__ == "__main__":
    main()
