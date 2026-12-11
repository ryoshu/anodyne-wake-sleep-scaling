"""Path 2a: Matched-Recovery Pareto Frontier & Signed Parallel/Perpendicular Sleep Decomposition.

Forks an identical B = 1,000 Online float64 C^{-1}-LoRA checkpoint on Llama-3.2-3B and:
  1. Traces the recovery-vs-retention Pareto frontier across (high_var, random, low_var, unconstrained)
     by sweeping optimization budgets (steps = 10, 25, 50, 100, 200; plus higher lr for low_var so it
     reaches matched WT2-PPL / KL recovery), measuring All-1,000 retention, flips, WT2-PPL, C4-PPL,
     and KL vs. base at each point.
  2. Decomposes unconstrained WT2 Sleep and cross-corpus C4 Sleep into:
       dW_par  = (<dW_s, dW_w>_F / ||dW_w||_F^2) * dW_w
       dW_perp = dW_s - dW_par
     and evaluates dW_par alone vs. dW_perp alone vs. full dW_s to directly test perpendicular
     functional compensation vs. parallel weight reversal.
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import time
from pathlib import Path
from typing import Sequence

import torch
import torch.nn.functional as F
from datasets import load_dataset

from src.covariance import EigenspaceDiagnostics, Float64CovarianceState, compute_or_load_key_covariance
from src.data import (
    FactExample,
    get_device,
    load_counterfact,
    load_model_and_tokenizer,
    load_regression_and_unseen_facts,
    load_wikitext_chunks,
    score_fact_recall,
)
from src.editors import apply_weight_deltas, train_wake_lora_step
from src.eval import eval_wikitext_ppl


def _free() -> None:
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()


def _load_c4_chunks(tokenizer, n_train: int = 80, n_val: int = 64, seq_len: int = 128) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    ds = load_dataset("allenai/c4", "en", split="validation", streaming=True)
    chunks: list[torch.Tensor] = []
    need = n_train + n_val
    for row in ds:
        text = row["text"].strip()
        if len(text) < 120:
            continue
        ids = tokenizer(text, return_tensors="pt", truncation=True, max_length=seq_len)["input_ids"]
        if ids.shape[1] >= 32:
            chunks.append(ids)
            if len(chunks) >= need:
                break
    return chunks[:n_train], chunks[n_train : n_train + n_val]


@torch.no_grad()
def _collect_base_logprobs(model, chunks: Sequence[torch.Tensor], device: torch.device) -> list[torch.Tensor]:
    out = []
    for ids in chunks:
        inp = ids.to(device)
        logits = model(input_ids=inp, use_cache=False).logits[0, :-1, :].float()
        out.append(F.log_softmax(logits, dim=-1).to(torch.float16).cpu())
    return out


@torch.no_grad()
def _eval_kl(model, chunks: Sequence[torch.Tensor], base_lps: Sequence[torch.Tensor], device: torch.device) -> float:
    kl_sum, tok_sum = 0.0, 0
    for ids, blp in zip(chunks, base_lps):
        inp = ids.to(device)
        curr_lp = F.log_softmax(model(input_ids=inp, use_cache=False).logits[0, :-1, :].float(), dim=-1)
        base_lp = blp.to(device=device, dtype=torch.float32)
        kl = (base_lp.exp() * (base_lp - curr_lp)).sum(dim=-1)
        kl_sum += float(kl.sum().item())
        tok_sum += int(kl.numel())
    return round(kl_sum / max(tok_sum, 1), 5)


@torch.no_grad()
def _eval_point(
    model,
    tokenizer,
    edit_facts: Sequence[FactExample],
    wt_val: Sequence[torch.Tensor],
    c4_val: Sequence[torch.Tensor],
    kl_chunks: Sequence[torch.Tensor],
    base_lps: Sequence[torch.Tensor],
    device: torch.device,
    pre_recall: dict[int, bool] | None = None,
) -> tuple[dict, dict[int, bool]]:
    stats = score_fact_recall(model, tokenizer, edit_facts, device, batch_size=32)
    cur = {f.case_id: stats[f.case_id].recalled for f in edit_facts}
    n = len(edit_facts)
    acc = sum(int(cur[f.case_id]) for f in edit_facts) / max(n, 1)
    old50 = sum(int(cur[f.case_id]) for f in edit_facts[: min(50, n)]) / max(min(50, n), 1)
    flips = None
    if pre_recall is not None:
        c10 = sum(1 for cid, ok in cur.items() if pre_recall[cid] and not ok)
        c01 = sum(1 for cid, ok in cur.items() if not pre_recall[cid] and ok)
        flips = {"forgotten_1_to_0": c10, "rescued_0_to_1": c01, "net": c01 - c10}
    return {
        "all_acc": round(acc, 4),
        "old50_acc": round(old50, 4),
        "flips": flips,
        "wt2_ppl": round(eval_wikitext_ppl(model, wt_val, device), 3),
        "c4_ppl": round(eval_wikitext_ppl(model, c4_val, device), 3),
        "kl_vs_base": _eval_kl(model, kl_chunks, base_lps, device),
    }, cur


def _run_projected_sleep_trajectory(
    model,
    chunks: Sequence[torch.Tensor],
    layers: Sequence[int],
    device: torch.device,
    basis_by_layer: dict[int, torch.Tensor] | None,
    step_snapshots: Sequence[int],
    rank: int = 8,
    lr: float = 2e-4,
    seed: int = 42,
) -> dict[int, dict[int, torch.Tensor]]:
    """Train rank-8 projected Sleep up to max(step_snapshots), returning deltas at each snapshot."""
    torch.manual_seed(seed)
    max_steps = max(step_snapshots)
    snap_set = set(step_snapshots)
    snapshots: dict[int, dict[int, torch.Tensor]] = {}

    lora_a, lora_b, handles = {}, {}, []
    u_dev = (
        {l: basis_by_layer[l].to(device=device, dtype=torch.float32) for l in layers}
        if basis_by_layer is not None
        else None
    )

    for l in layers:
        w = model.model.layers[l].mlp.down_proj.weight
        d_out, d_in = w.shape
        a = torch.nn.Parameter(torch.randn(rank, d_in, device=device, dtype=torch.float32) * 0.01)
        b = torch.nn.Parameter(torch.zeros(d_out, rank, device=device, dtype=torch.float32))
        lora_a[l], lora_b[l] = a, b
        u_mat = u_dev[l] if u_dev is not None else None

        def make_hook(pa, pb, pm):
            def h(_m, inp, out):
                x = inp[0].float()
                a_eff = ((pa @ pm) @ pm.T) if pm is not None else pa
                return out + ((x @ a_eff.T) @ pb.T).to(out.dtype)
            return h

        handles.append(model.model.layers[l].mlp.down_proj.register_forward_hook(make_hook(a, b, u_mat)))

    opt = torch.optim.AdamW(list(lora_a.values()) + list(lora_b.values()), lr=lr)
    try:
        n_chunks = len(chunks)
        for s in range(1, max_steps + 1):
            opt.zero_grad(set_to_none=True)
            inp = chunks[(s - 1) % n_chunks].to(device)
            loss = model(input_ids=inp, labels=inp, use_cache=False).loss
            loss.backward()
            opt.step()
            if s in snap_set:
                with torch.no_grad():
                    snapshots[s] = {
                        l: (
                            lora_b[l].detach()
                            @ (((lora_a[l].detach() @ u_dev[l]) @ u_dev[l].T) if u_dev is not None else lora_a[l].detach())
                        ).cpu()
                        for l in layers
                    }
    finally:
        for h in handles:
            h.remove()

    del u_dev, lora_a, lora_b, opt
    _free()
    return snapshots


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, default="unsloth/Llama-3.2-3B")
    p.add_argument("--n-edits", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", type=Path, default=Path("results/pareto_and_decomp_b1000.json"))
    args = p.parse_args()

    device = get_device()
    layers = [6, 7, 8, 9, 10]
    t0 = time.time()
    print(f"Device: {device} | Model: {args.model} | B={args.n_edits}", flush=True)

    model, tokenizer = load_model_and_tokenizer(args.model, device)
    for param in model.parameters():
        param.requires_grad_(False)
    orig_weights = {l: model.model.layers[l].mlp.down_proj.weight.detach().clone().cpu() for l in layers}

    all_cf = load_counterfact(max_examples=None)
    sib = Path("../platos-weight-space/cache/qwen7b_llama3b")
    _, edit_facts = load_regression_and_unseen_facts(all_cf, args.n_edits, 100, args.seed, sib, model, tokenizer, device)

    wt_train = load_wikitext_chunks(tokenizer, split="train", n_chunks=220, seq_len=128)
    wt_val = load_wikitext_chunks(tokenizer, split="validation", n_chunks=64, seq_len=128)
    c4_train, c4_val = _load_c4_chunks(tokenizer, n_train=80, n_val=64, seq_len=128)
    kl_chunks = wt_val[:32]
    base_lps = _collect_base_logprobs(model, kl_chunks, device)

    covs = compute_or_load_key_covariance(model, tokenizer, layers, device, Path("cache/llama3b/cov"), sib / "cov")
    eig_diag = {l: EigenspaceDiagnostics(covs[l]) for l in layers}
    k_dim = eig_diag[layers[0]].d_in // 4
    u_high = {l: eig_diag[l].evecs[:, -k_dim:].contiguous() for l in layers}
    u_low = {l: eig_diag[l].evecs[:, :k_dim].contiguous() for l in layers}
    u_rand = {}
    g_r = torch.Generator().manual_seed(args.seed + 777)
    for l in layers:
        q, _ = torch.linalg.qr(torch.randn(eig_diag[l].d_in, k_dim, generator=g_r))
        u_rand[l] = q.contiguous()

    # Build B = 1,000 damaged Wake checkpoint
    print(f"Running B={args.n_edits} Wake edits...", flush=True)
    cov_states = {l: Float64CovarianceState(covs[l], ridge_lambda=0.1, beta=1.0) for l in layers}
    accum_wake = {l: torch.zeros_like(orig_weights[l], dtype=torch.float32) for l in layers}
    for idx, fact in enumerate(edit_facts, start=1):
        info = train_wake_lora_step(
            model, tokenizer, fact, layers, device, cov_states,
            steps=5, lr=5e-3, sm_weight=0.05, max_norm_ratio=0.03,
            online_update=True, fact_seed=args.seed * 10000 + idx,
        )
        for l in layers:
            accum_wake[l].add_(info.deltas[l].float())
        if idx % 50 == 0:
            _free()
        if idx % 250 == 0:
            print(f"[Wake] {idx}/{args.n_edits} ({time.time() - t0:.1f}s)", flush=True)

    for st in cov_states.values():
        st.release()
    cov_states = None
    _free()

    damaged = {l: model.model.layers[l].mlp.down_proj.weight.detach().clone().cpu() for l in layers}

    def restore_damaged() -> None:
        with torch.no_grad():
            for l in layers:
                w = model.model.layers[l].mlp.down_proj.weight
                w.copy_(damaged[l].to(device=w.device, dtype=w.dtype))

    pre_m, pre_recall = _eval_point(model, tokenizer, edit_facts, wt_val, c4_val, kl_chunks, base_lps, device)
    print(f"[Pre-Sleep] All={pre_m['all_acc']*100:.1f}% | WT2={pre_m['wt2_ppl']} | C4={pre_m['c4_ppl']} | KL={pre_m['kl_vs_base']}", flush=True)

    out: dict = {"pre_sleep": pre_m, "pareto": {}, "signed_decomposition": {}}

    # 1. Matched-recovery Pareto frontier
    pareto_specs = [
        ("high_var", wt_train, u_high, [10, 25, 50, 100, 150], 2e-4),
        ("random", wt_train, u_rand, [10, 25, 50, 100, 150], 2e-4),
        ("unconstrained", wt_train, None, [10, 25, 50, 100], 2e-4),
        ("low_var_lr2e4", wt_train, u_low, [25, 50, 100, 200], 2e-4),
        ("low_var_lr6e4", wt_train, u_low, [25, 50, 100, 200], 6e-4),
        ("cross_corpus_c4", c4_train, None, [25, 50], 2e-4),
    ]

    saved_for_decomp: dict[str, dict[int, torch.Tensor]] = {}

    for name, chunks, basis, snaps, lr in pareto_specs:
        print(f"\n=== Pareto sweep: {name} (lr={lr}, steps={snaps}) ===", flush=True)
        restore_damaged()
        traj = _run_projected_sleep_trajectory(model, chunks, layers, device, basis, snaps, rank=8, lr=lr, seed=args.seed)
        out["pareto"][name] = []
        for stp in snaps:
            deltas = traj[stp]
            if name in ("unconstrained", "cross_corpus_c4") and stp == 50:
                saved_for_decomp[name] = deltas
            restore_damaged()
            apply_weight_deltas(model, deltas, max_norm_ratio=None)
            m, _ = _eval_point(model, tokenizer, edit_facts, wt_val, c4_val, kl_chunks, base_lps, device, pre_recall)
            m["steps"] = stp
            m["mean_frob_norm"] = round(statistics.mean(float(deltas[l].float().norm().item()) for l in layers), 4)
            out["pareto"][name].append(m)
            print(
                f"  [{name:15s} s={stp:3d}] All={m['all_acc']*100:5.1f}% | Flips={m['flips']['forgotten_1_to_0']}/{m['flips']['rescued_0_to_1']} | "
                f"WT2={m['wt2_ppl']:6.2f} | C4={m['c4_ppl']:6.2f} | KL={m['kl_vs_base']:.4f} | ||dW||={m['mean_frob_norm']:.3f}",
                flush=True,
            )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(out, indent=2))

    # 2. Signed Parallel / Perpendicular Decomposition (§4)
    print("\n=== Signed Parallel / Perpendicular Decomposition ===", flush=True)
    for name, d_sleep in saved_for_decomp.items():
        d_par, d_perp = {}, {}
        signed_cos, par_frac, perp_frac = [], [], []
        for l in layers:
            ww = accum_wake[l].float()
            ws = d_sleep[l].float()
            dot = float((ws * ww).sum().item())
            ww_sq = max(float((ww * ww).sum().item()), 1e-12)
            ws_n = max(float(ws.norm().item()), 1e-12)
            ww_n = max(float(ww.norm().item()), 1e-12)
            signed_cos.append(dot / (ws_n * ww_n))
            p_mat = (dot / ww_sq) * ww
            q_mat = ws - p_mat
            d_par[l] = p_mat
            d_perp[l] = q_mat
            par_frac.append(float(p_mat.norm().item()) / ws_n)
            perp_frac.append(float(q_mat.norm().item()) / ws_n)

        decomp_res = {
            "signed_cosine_mean": round(statistics.mean(signed_cos), 6),
            "parallel_norm_frac": round(statistics.mean(par_frac), 6),
            "perp_norm_frac": round(statistics.mean(perp_frac), 6),
        }
        for comp_name, comp_deltas in [("parallel_only", d_par), ("perp_only", d_perp), ("full", d_sleep)]:
            restore_damaged()
            apply_weight_deltas(model, comp_deltas, max_norm_ratio=None)
            cm, _ = _eval_point(model, tokenizer, edit_facts, wt_val, c4_val, kl_chunks, base_lps, device, pre_recall)
            decomp_res[comp_name] = cm
            print(
                f"  [{name:15s} | {comp_name:13s}] All={cm['all_acc']*100:5.1f}% | WT2={cm['wt2_ppl']:6.2f} | "
                f"C4={cm['c4_ppl']:6.2f} | KL={cm['kl_vs_base']:.4f}",
                flush=True,
            )
        out["signed_decomposition"][name] = decomp_res

    args.output.write_text(json.dumps(out, indent=2))
    print(f"\nSaved Path 2a results -> {args.output} ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
