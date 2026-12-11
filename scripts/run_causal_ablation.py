"""Experiment A: Causal Spectral Ablation + Functional, Distributional & Covariance-Drift Diagnostics.

Forks an identical damaged Wake checkpoint (B = 1,000 Online float64 C^{-1}-LoRA edits on
Llama-3.2-3B) into 5 recovery conditions:
  1. sleep_unconstrained : Standard 50-step rank-8 WikiText-2 self-supervised recovery
  2. sleep_high_var      : Projected strictly into top-25% eigenspace of C_0 (Delta W U_h U_h^T)
  3. sleep_low_var       : Projected strictly into bottom-25% eigenspace of C_0 (Delta W U_l U_l^T)
  4. sleep_random        : Projected strictly into a random orthonormal 25% subspace (Delta W U_r U_r^T)
  5. sleep_cross_corpus  : Unconstrained 50-step recovery trained on C4 web text (not WikiText-2)

Also evaluates matched-Frobenius-norm variants of high_var / low_var / random (scaled to match
sleep_unconstrained's per-layer ||Delta W||_F) to remove update-magnitude confounds.

Logs:
  - Full retention across all B edits (binned by edit age) + Old50 + per-edit flip rates (1->0, 0->1)
  - WikiText-2 validation PPL + held-out C4 web-text PPL
  - Teacher-student KL divergence vs. original base model on held-out clean text
  - First-order factual interference <grad_W L_i, Delta W_sleep>_F on Old50
  - Random rank-8 low-rank cosine null control vs. observed |cos(Delta W_wake, Delta W_sleep)|
  - Covariance drift D_t = ||C_t - C_0||_F / ||C_0||_F and top-64 eigenspace principal-angle cosine
  - ARC-Easy (200) and Reg / 100
"""

from __future__ import annotations

import argparse
import gc
import json
import math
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
    first_target_token_id,
    get_device,
    load_arc_easy,
    load_counterfact,
    load_model_and_tokenizer,
    load_regression_and_unseen_facts,
    load_wikitext_chunks,
    score_fact_recall,
)
from src.editors import apply_weight_deltas, train_wake_lora_step
from src.eval import eval_arc_easy, eval_wikitext_ppl


def _free() -> None:
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()


def _load_c4_chunks(tokenizer, n_train: int = 80, n_val: int = 64, seq_len: int = 128) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Stream held-out C4 English web-text chunks for cross-corpus Sleep and out-of-distribution PPL."""
    ds = load_dataset("allenai/c4", "en", split="validation", streaming=True)
    all_chunks: list[torch.Tensor] = []
    need = n_train + n_val
    for row in ds:
        text = row["text"].strip()
        if len(text) < 120:
            continue
        ids = tokenizer(text, return_tensors="pt", truncation=True, max_length=seq_len)["input_ids"]
        if ids.shape[1] >= 32:
            all_chunks.append(ids)
            if len(all_chunks) >= need:
                break
    return all_chunks[:n_train], all_chunks[n_train : n_train + n_val]


@torch.no_grad()
def _compute_live_covariance(
    model,
    chunks: Sequence[torch.Tensor],
    layers: Sequence[int],
    device: torch.device,
) -> dict[int, torch.Tensor]:
    """Compute empirical uncentered MLP key covariance C_t on `chunks` for covariance-drift tracking."""
    d_ff = model.model.layers[layers[0]].mlp.down_proj.in_features
    acc = {l: torch.zeros((d_ff, d_ff), dtype=torch.float64) for l in layers}
    n_tok = 0
    handles = []

    def make_h(layer_idx: int):
        def h(_m, inp, _o):
            k = inp[0].detach().float().reshape(-1, d_ff).cpu().to(torch.float64)
            acc[layer_idx].addmm_(k.T, k)
        return h

    for l in layers:
        handles.append(model.model.layers[l].mlp.down_proj.register_forward_hook(make_h(l)))

    try:
        for ids in chunks:
            inp = ids.to(device)
            model(input_ids=inp, use_cache=False)
            n_tok += int(inp.shape[1])
    finally:
        for h in handles:
            h.remove()

    return {l: (acc[l] / max(n_tok, 1)).to(torch.float32) for l in layers}


@torch.no_grad()
def _covariance_drift_metrics(
    c0_by_layer: dict[int, torch.Tensor],
    ct_by_layer: dict[int, torch.Tensor],
    eig_diag: dict[int, EigenspaceDiagnostics],
    top_k: int = 64,
) -> dict[str, float]:
    """Compute D_t = ||C_t - C_0||_F / ||C_0||_F and mean principal-angle cosine of top-k eigenspaces."""
    rel_drifts = []
    pa_cosines = []
    for l, c0 in c0_by_layer.items():
        ct = 0.5 * (ct_by_layer[l].float().cpu() + ct_by_layer[l].float().cpu().T)
        c0s = 0.5 * (c0.float().cpu() + c0.float().cpu().T)
        rel_drifts.append(float((ct - c0s).norm().item() / max(float(c0s.norm().item()), 1e-12)))

        # Top-k eigenvectors of C_t vs C_0 via fast randomized SVD (~160x faster than full eigh)
        u_t_full, _, _ = torch.svd_lowrank(ct, q=min(top_k + 16, ct.shape[0]), niter=3)
        u_t = u_t_full[:, :top_k]
        u_0 = eig_diag[l].evecs[:, -top_k:]
        svals = torch.linalg.svdvals(u_0.T @ u_t)
        pa_cosines.append(float(svals.clamp(0.0, 1.0).mean().item()))

    return {
        "rel_cov_drift_dt": round(statistics.mean(rel_drifts), 5),
        "top64_principal_angle_cos": round(statistics.mean(pa_cosines), 5),
    }


@torch.no_grad()
def _collect_base_logprobs(
    model,
    chunks: Sequence[torch.Tensor],
    device: torch.device,
) -> list[torch.Tensor]:
    """Collect base-model next-token log-probabilities on held-out clean chunks (CPU float16)."""
    base_lps: list[torch.Tensor] = []
    for ids in chunks:
        inp = ids.to(device)
        logits = model(input_ids=inp, use_cache=False).logits[0, :-1, :].float()
        base_lps.append(F.log_softmax(logits, dim=-1).to(torch.float16).cpu())
    return base_lps


@torch.no_grad()
def _eval_kl_vs_base(
    model,
    chunks: Sequence[torch.Tensor],
    base_lps: Sequence[torch.Tensor],
    device: torch.device,
) -> float:
    """Compute mean token-level KL(p_base || p_curr) on held-out clean-text chunks."""
    kl_sum = 0.0
    tok_sum = 0
    for ids, blp_cpu in zip(chunks, base_lps):
        inp = ids.to(device)
        logits = model(input_ids=inp, use_cache=False).logits[0, :-1, :].float()
        curr_lp = F.log_softmax(logits, dim=-1)
        base_lp = blp_cpu.to(device=device, dtype=torch.float32)
        base_p = base_lp.exp()
        kl_tok = (base_p * (base_lp - curr_lp)).sum(dim=-1)
        kl_sum += float(kl_tok.sum().item())
        tok_sum += int(kl_tok.numel())
    return round(kl_sum / max(tok_sum, 1), 5)


def _compute_first_order_interference(
    model,
    tokenizer,
    facts: Sequence[FactExample],
    sleep_deltas: dict[int, torch.Tensor],
    layers: Sequence[int],
    device: torch.device,
) -> dict[str, float]:
    """Compute first-order loss change Delta L_i = <grad_W L_i, Delta W_sleep>_F on `facts`.

    Evaluated at the damaged pre-Sleep weights (before applying `sleep_deltas`) using
    efficient per-layer input/grad-output hooks without materializing full gradients.
    """
    per_fact_dl: list[float] = []
    dw_dev = {l: sleep_deltas[l].to(device=device, dtype=torch.float32) for l in layers}

    for f in facts:
        tid = first_target_token_id(tokenizer, f.target_true)
        enc = tokenizer(f.prompt, return_tensors="pt", add_special_tokens=True).to(device)
        target = torch.tensor([tid], device=device, dtype=torch.long)

        saved_x: dict[int, torch.Tensor] = {}
        inner_sum = [0.0]
        handles = []

        for l in layers:
            def make_fwd(layer_idx: int):
                def fh(_m, inp, _out):
                    saved_x[layer_idx] = inp[0].detach().float()
                return fh

            def make_bwd(layer_idx: int):
                def bh(_m, _gin, gout):
                    # grad_W L = g^T x  =>  <grad_W L, dW>_F = sum_t g_t^T (dW x_t)
                    g = gout[0].detach().float()  # (1, T, d_out)
                    x = saved_x[layer_idx]         # (1, T, d_in)
                    dwx = x @ dw_dev[layer_idx].T  # (1, T, d_out)
                    inner_sum[0] += float((g * dwx).sum().item())
                return bh

            mod = model.model.layers[l].mlp.down_proj
            handles.append(mod.register_forward_hook(make_fwd(l)))
            handles.append(mod.register_full_backward_hook(make_bwd(l)))

        try:
            # Enable grad only on down_proj weights temporarily to trigger backward hooks
            for l in layers:
                model.model.layers[l].mlp.down_proj.weight.requires_grad_(True)
            logits = model(**enc, use_cache=False).logits[:, -1, :].float()
            loss = F.cross_entropy(logits, target)
            loss.backward()
        finally:
            for h in handles:
                h.remove()
            for l in layers:
                w = model.model.layers[l].mlp.down_proj.weight
                w.grad = None
                w.requires_grad_(False)

        per_fact_dl.append(inner_sum[0])

    del dw_dev
    return {
        "mean_first_order_dl": round(statistics.mean(per_fact_dl), 6),
        "mean_abs_first_order_dl": round(statistics.mean(abs(x) for x in per_fact_dl), 6),
        "frac_positive_dl": round(sum(1 for x in per_fact_dl if x > 0) / max(len(per_fact_dl), 1), 4),
    }


def _run_projected_sleep(
    model,
    sft_chunks: Sequence[torch.Tensor],
    layers: Sequence[int],
    device: torch.device,
    basis_by_layer: dict[int, torch.Tensor] | None = None,
    steps: int = 50,
    rank: int = 8,
    lr: float = 2e-4,
    seed: int = 42,
) -> dict[int, torch.Tensor]:
    """Run 50-step rank-8 self-supervised recovery with optional orthonormal subspace projection U U^T.

    When `basis_by_layer[l]` is provided (shape (d_in, k), orthonormal columns), parameterizes
    `A_eff = (A @ U) @ U^T` in O(r k d_in) FLOPs so both forward outputs and gradients live
    strictly inside span(U). Returns the raw per-layer deltas on CPU without mutating weights.
    """
    torch.manual_seed(seed)
    lora_a: dict[int, torch.nn.Parameter] = {}
    lora_b: dict[int, torch.nn.Parameter] = {}
    u_dev: dict[int, torch.Tensor] | None = (
        {l: basis_by_layer[l].to(device=device, dtype=torch.float32) for l in layers}
        if basis_by_layer is not None
        else None
    )
    handles = []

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
                if pm is not None:
                    a_eff = (pa @ pm) @ pm.T
                else:
                    a_eff = pa
                delta = (x @ a_eff.T) @ pb.T
                return out + delta.to(out.dtype)
            return h

        handles.append(model.model.layers[l].mlp.down_proj.register_forward_hook(make_hook(a, b, u_mat)))

    opt = torch.optim.AdamW(list(lora_a.values()) + list(lora_b.values()), lr=lr)
    try:
        n_chunks = len(sft_chunks)
        for s in range(steps):
            opt.zero_grad(set_to_none=True)
            inp = sft_chunks[s % n_chunks].to(device)
            loss = model(input_ids=inp, labels=inp, use_cache=False).loss
            loss.backward()
            opt.step()
    finally:
        for h in handles:
            h.remove()

    deltas: dict[int, torch.Tensor] = {}
    with torch.no_grad():
        for l in layers:
            pa = lora_a[l].detach()
            a_eff = ((pa @ u_dev[l]) @ u_dev[l].T) if u_dev is not None else pa
            deltas[l] = (lora_b[l].detach() @ a_eff).cpu()

    del u_dev, lora_a, lora_b, opt
    _free()
    return deltas


@torch.no_grad()
def _random_lowrank_null_cosine(
    dw_wake: dict[int, torch.Tensor],
    rank: int = 8,
    n_trials: int = 10,
    seed: int = 123,
) -> float:
    """Empirical null control: mean |cos(Delta W_wake, B_rand A_rand)| for isotropic rank-r updates."""
    g = torch.Generator().manual_seed(seed)
    vals = []
    for l, ww in dw_wake.items():
        w = ww.float().cpu()
        nw = max(float(w.norm().item()), 1e-12)
        d_out, d_in = w.shape
        for _ in range(n_trials):
            b = torch.randn(d_out, rank, generator=g)
            a = torch.randn(rank, d_in, generator=g)
            r_mat = b @ a
            nr = max(float(r_mat.norm().item()), 1e-12)
            vals.append(abs(float((w * r_mat).sum().item()) / (nw * nr)))
    return round(statistics.mean(vals), 6)


def _eval_full_state(
    model,
    tokenizer,
    edit_facts: Sequence[FactExample],
    reg_facts: Sequence[FactExample],
    wt_ppl_chunks: Sequence[torch.Tensor],
    c4_ppl_chunks: Sequence[torch.Tensor],
    kl_chunks: Sequence[torch.Tensor],
    base_lps: Sequence[torch.Tensor],
    arc_questions,
    device: torch.device,
    pre_sleep_recall: dict[int, bool] | None = None,
) -> tuple[dict, dict[int, bool]]:
    """Evaluate all B edits (by age bin + flip rates), WT2 PPL, C4 PPL, KL vs base, Reg, ARC-Easy."""
    all_stats = score_fact_recall(model, tokenizer, edit_facts, device, batch_size=32)
    cur_recall = {f.case_id: all_stats[f.case_id].recalled for f in edit_facts}

    n = len(edit_facts)
    all_acc = sum(int(cur_recall[f.case_id]) for f in edit_facts) / max(n, 1)
    old50_acc = sum(int(cur_recall[f.case_id]) for f in edit_facts[: min(50, n)]) / max(min(50, n), 1)
    new50_acc = sum(int(cur_recall[f.case_id]) for f in edit_facts[max(0, n - 50) :]) / max(min(50, n), 1)

    # 5 equal age quintiles
    q_size = max(1, n // 5)
    age_bins = {}
    for qi in range(5):
        sl = edit_facts[qi * q_size : (qi + 1) * q_size if qi < 4 else n]
        if sl:
            age_bins[f"q{qi+1}"] = round(sum(int(cur_recall[f.case_id]) for f in sl) / len(sl), 4)

    flips = None
    if pre_sleep_recall is not None:
        c11 = sum(1 for cid, ok in cur_recall.items() if pre_sleep_recall[cid] and ok)
        c10 = sum(1 for cid, ok in cur_recall.items() if pre_sleep_recall[cid] and not ok)
        c01 = sum(1 for cid, ok in cur_recall.items() if not pre_sleep_recall[cid] and ok)
        c00 = sum(1 for cid, ok in cur_recall.items() if not pre_sleep_recall[cid] and not ok)
        flips = {
            "kept_1_to_1": c11,
            "forgotten_1_to_0": c10,
            "rescued_0_to_1": c01,
            "missed_0_to_0": c00,
            "forget_rate_of_known": round(c10 / max(c11 + c10, 1), 4),
            "net_change": c01 - c10,
        }

    reg_stats = score_fact_recall(model, tokenizer, reg_facts, device, batch_size=32)
    regs = sum(1 for s in reg_stats.values() if not s.recalled)
    wt_ppl = round(eval_wikitext_ppl(model, wt_ppl_chunks, device), 3)
    c4_ppl = round(eval_wikitext_ppl(model, c4_ppl_chunks, device), 3)
    kl_base = _eval_kl_vs_base(model, kl_chunks, base_lps, device)
    arc = round(eval_arc_easy(model, tokenizer, arc_questions, device), 4)

    return {
        "all_edits_acc": round(all_acc, 4),
        "old50_acc": round(old50_acc, 4),
        "new50_acc": round(new50_acc, 4),
        "age_quintiles": age_bins,
        "flips_vs_pre_sleep": flips,
        "regs": regs,
        "n_reg": len(reg_facts),
        "wt2_ppl": wt_ppl,
        "c4_ppl": c4_ppl,
        "kl_vs_base": kl_base,
        "arc_easy": arc,
    }, cur_recall


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Experiment A: Causal Spectral Ablation & Functional Diagnostics")
    p.add_argument("--model", type=str, default="unsloth/Llama-3.2-3B")
    p.add_argument("--layers", type=int, nargs="+", default=[6, 7, 8, 9, 10])
    p.add_argument("--n-edits", type=int, default=1000)
    p.add_argument("--subspace-frac", type=float, default=0.25, help="Equal fraction of d_in for high/low/random projectors.")
    p.add_argument("--sleep-steps", type=int, default=50)
    p.add_argument("--sleep-rank", type=int, default=8)
    p.add_argument("--sleep-lr", type=float, default=2e-4)
    p.add_argument("--n-arc", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cache-dir", type=Path, default=Path("cache/llama3b"))
    p.add_argument("--sibling-cache-dir", type=Path, default=Path("../platos-weight-space/cache/qwen7b_llama3b"))
    p.add_argument("--output", type=Path, default=Path("results/causal_ablation_b1000.json"))
    p.add_argument("--smoke", action="store_true", help="Fast smoke test (B=20, 5 sleep steps, small eval).")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    if args.smoke:
        args.n_edits = 20
        args.sleep_steps = 5
        args.n_arc = 10
        args.output = Path("results/causal_ablation_smoke.json")

    device = get_device()
    layers = list(args.layers)
    t0 = time.time()
    print(f"Device: {device} | Model: {args.model} | B={args.n_edits} | Subspace frac={args.subspace_frac}", flush=True)

    model, tokenizer = load_model_and_tokenizer(args.model, device)
    for p in model.parameters():
        p.requires_grad_(False)
    orig_weights = {l: model.model.layers[l].mlp.down_proj.weight.detach().clone().cpu() for l in layers}

    all_cf = load_counterfact(max_examples=None)
    sibling_dir = args.sibling_cache_dir if args.sibling_cache_dir.exists() else None
    reg_facts, edit_facts = load_regression_and_unseen_facts(
        all_cf=all_cf,
        n_edits=args.n_edits,
        n_reg=20 if args.smoke else 100,
        seed=args.seed,
        sibling_cache_dir=sibling_dir,
        model=model,
        tokenizer=tokenizer,
        device=device,
    )

    wt_train_chunks = load_wikitext_chunks(tokenizer, split="train", n_chunks=100, seq_len=128)
    wt_val_chunks = load_wikitext_chunks(tokenizer, split="validation", n_chunks=16 if args.smoke else 64, seq_len=128)
    c4_train_chunks, c4_val_chunks = _load_c4_chunks(
        tokenizer, n_train=60, n_val=16 if args.smoke else 64, seq_len=128
    )
    kl_chunks = wt_val_chunks[: min(16 if args.smoke else 32, len(wt_val_chunks))]
    cov_probe_chunks = wt_train_chunks[: min(8 if args.smoke else 24, len(wt_train_chunks))]
    arc_questions = load_arc_easy(n_questions=args.n_arc, seed=args.seed)

    print("Collecting base model logits (for KL) and base metrics...", flush=True)
    base_lps = _collect_base_logprobs(model, kl_chunks, device)
    base_wt_ppl = round(eval_wikitext_ppl(model, wt_val_chunks, device), 3)
    base_c4_ppl = round(eval_wikitext_ppl(model, c4_val_chunks, device), 3)
    base_arc = round(eval_arc_easy(model, tokenizer, arc_questions, device), 4)
    print(f"Base: WT2-PPL={base_wt_ppl} | C4-PPL={base_c4_ppl} | ARC={base_arc*100:.1f}%", flush=True)

    fallback_cov = (sibling_dir / "cov") if sibling_dir is not None else None
    covs = compute_or_load_key_covariance(
        model=model,
        tokenizer=tokenizer,
        layers=layers,
        device=device,
        cache_dir=args.cache_dir / "cov",
        fallback_cache_dir=fallback_cov,
    )
    # Reference live covariance on exact same probe chunks for apples-to-apples D_t drift
    c0_probe = _compute_live_covariance(model, cov_probe_chunks, layers, device)

    print("Precomputing eigenspaces & equal-dimension (25%) causal projectors...", flush=True)
    eig_diag = {l: EigenspaceDiagnostics(covs[l]) for l in layers}
    k_dim = max(1, int(round(eig_diag[layers[0]].d_in * args.subspace_frac)))
    u_high = {l: eig_diag[l].evecs[:, -k_dim:].contiguous() for l in layers}
    u_low = {l: eig_diag[l].evecs[:, :k_dim].contiguous() for l in layers}
    u_rand = {}
    g_rand = torch.Generator().manual_seed(args.seed + 777)
    for l in layers:
        q_mat, _ = torch.linalg.qr(torch.randn(eig_diag[l].d_in, k_dim, generator=g_rand))
        u_rand[l] = q_mat.contiguous()

    # Phase 1: Run Online float64 C^{-1}-LoRA for B edits to create the shared damaged checkpoint
    print(f"\n=== Phase 1: Running B={args.n_edits} Wake edits (Online float64 C^-1-LoRA) ===", flush=True)
    cov_states = {l: Float64CovarianceState(covs[l], ridge_lambda=0.1, beta=1.0) for l in layers}
    accum_wake = {l: torch.zeros_like(orig_weights[l], dtype=torch.float32) for l in layers}

    for step_idx, fact in enumerate(edit_facts, start=1):
        info = train_wake_lora_step(
            model=model,
            tokenizer=tokenizer,
            fact=fact,
            layers=layers,
            device=device,
            cov_states=cov_states,
            steps=5,
            lr=5e-3,
            sm_weight=0.05,
            max_norm_ratio=0.03,
            online_update=True,
            fact_seed=args.seed * 10000 + step_idx,
        )
        for l in layers:
            accum_wake[l].add_(info.deltas[l].float())
        if step_idx % 50 == 0:
            _free()
        if step_idx % 200 == 0 or step_idx == len(edit_facts):
            print(f"[Wake] {step_idx}/{len(edit_facts)} edits ({time.time() - t0:.1f}s)", flush=True)

    # Free P_inv before forking Sleep conditions!
    for st in cov_states.values():
        st.release()
    cov_states = None
    _free()

    damaged_weights = {l: model.model.layers[l].mlp.down_proj.weight.detach().clone().cpu() for l in layers}

    def restore_damaged() -> None:
        with torch.no_grad():
            for l in layers:
                w = model.model.layers[l].mlp.down_proj.weight
                w.copy_(damaged_weights[l].to(device=w.device, dtype=w.dtype))

    pre_metrics, pre_recall = _eval_full_state(
        model, tokenizer, edit_facts, reg_facts, wt_val_chunks, c4_val_chunks, kl_chunks, base_lps, arc_questions, device
    )
    ct_wake = _compute_live_covariance(model, cov_probe_chunks, layers, device)
    pre_metrics["cov_drift_vs_base"] = _covariance_drift_metrics(c0_probe, ct_wake, eig_diag)
    null_cos = _random_lowrank_null_cosine(accum_wake, rank=args.sleep_rank, n_trials=10, seed=args.seed)
    print(
        f"[Pre-Sleep B={args.n_edits}] All={pre_metrics['all_edits_acc']*100:.1f}% | "
        f"Old50={pre_metrics['old50_acc']*100:.1f}% | WT2-PPL={pre_metrics['wt2_ppl']} | "
        f"C4-PPL={pre_metrics['c4_ppl']} | KL={pre_metrics['kl_vs_base']} | "
        f"ARC={pre_metrics['arc_easy']*100:.1f}% | D_t={pre_metrics['cov_drift_vs_base']['rel_cov_drift_dt']}",
        flush=True,
    )

    # Phase 2: Fork into 5 Sleep conditions (+ matched-norm controls)
    conditions = [
        ("sleep_unconstrained", wt_train_chunks, None),
        ("sleep_high_var", wt_train_chunks, u_high),
        ("sleep_low_var", wt_train_chunks, u_low),
        ("sleep_random", wt_train_chunks, u_rand),
        ("sleep_cross_corpus_c4", c4_train_chunks, None),
    ]

    results: dict = {
        "config": {
            "model": args.model,
            "layers": layers,
            "n_edits": args.n_edits,
            "subspace_frac": args.subspace_frac,
            "subspace_dim": k_dim,
            "sleep_steps": args.sleep_steps,
            "sleep_rank": args.sleep_rank,
            "sleep_lr": args.sleep_lr,
            "seed": args.seed,
            "base_wt2_ppl": base_wt_ppl,
            "base_c4_ppl": base_c4_ppl,
            "base_arc_easy": base_arc,
            "random_rank8_null_abs_cosine": null_cos,
        },
        "pre_sleep": pre_metrics,
        "forks": {},
    }

    unconstrained_norms: dict[int, float] = {}
    old50_facts = edit_facts[: min(50, len(edit_facts))]

    for name, chunks, basis in conditions:
        print(f"\n=== Fork: {name} ===", flush=True)
        restore_damaged()
        _free()

        deltas = _run_projected_sleep(
            model=model,
            sft_chunks=chunks,
            layers=layers,
            device=device,
            basis_by_layer=basis,
            steps=args.sleep_steps,
            rank=args.sleep_rank,
            lr=args.sleep_lr,
            seed=args.seed,
        )
        delta_norms = {l: float(deltas[l].float().norm().item()) for l in layers}
        if name == "sleep_unconstrained":
            unconstrained_norms = delta_norms

        # First-order factual interference evaluated at damaged checkpoint before applying delta
        fo_interf = _compute_first_order_interference(model, tokenizer, old50_facts, deltas, layers, device)

        # Subspace overlap & C-weighted spectral ratio
        per_l_sub = {l: eig_diag[l].compare_wake_sleep(accum_wake[l], deltas[l]) for l in layers}
        sub_keys = list(next(iter(per_l_sub.values())).keys())
        sub_summary = {k: round(statistics.mean(per_l_sub[l][k] for l in layers), 5) for k in sub_keys}

        # Apply raw Sleep delta and evaluate
        apply_weight_deltas(model, deltas, max_norm_ratio=None)
        m_raw, _ = _eval_full_state(
            model, tokenizer, edit_facts, reg_facts, wt_val_chunks, c4_val_chunks,
            kl_chunks, base_lps, arc_questions, device, pre_sleep_recall=pre_recall
        )
        ct_post = _compute_live_covariance(model, cov_probe_chunks, layers, device)
        m_raw["cov_drift_vs_base"] = _covariance_drift_metrics(c0_probe, ct_post, eig_diag)
        m_raw["mean_delta_frob_norm"] = round(statistics.mean(delta_norms.values()), 4)
        m_raw["first_order_interference_old50"] = fo_interf
        m_raw["subspace_metrics"] = sub_summary

        print(
            f"[{name:22s}] All={m_raw['all_edits_acc']*100:5.1f}% | Old50={m_raw['old50_acc']*100:5.1f}% | "
            f"Flips(1->0/0->1)={m_raw['flips_vs_pre_sleep']['forgotten_1_to_0']}/{m_raw['flips_vs_pre_sleep']['rescued_0_to_1']} | "
            f"WT2={m_raw['wt2_ppl']:6.2f} | C4={m_raw['c4_ppl']:6.2f} | KL={m_raw['kl_vs_base']:.4f} | "
            f"ARC={m_raw['arc_easy']*100:5.1f}% | <g,dW>={fo_interf['mean_first_order_dl']:+.4f}",
            flush=True,
        )

        # Also evaluate matched-norm variant for projected conditions to remove update-magnitude confound
        m_matched = None
        if basis is not None and unconstrained_norms:
            restore_damaged()
            scaled_deltas = {
                l: deltas[l] * (unconstrained_norms[l] / max(delta_norms[l], 1e-12))
                for l in layers
            }
            apply_weight_deltas(model, scaled_deltas, max_norm_ratio=None)
            m_matched, _ = _eval_full_state(
                model, tokenizer, edit_facts, reg_facts, wt_val_chunks, c4_val_chunks,
                kl_chunks, base_lps, arc_questions, device, pre_sleep_recall=pre_recall
            )
            m_matched["mean_delta_frob_norm"] = round(statistics.mean(unconstrained_norms.values()), 4)
            print(
                f"[{name + ' (norm-eq)':22s}] All={m_matched['all_edits_acc']*100:5.1f}% | Old50={m_matched['old50_acc']*100:5.1f}% | "
                f"Flips(1->0/0->1)={m_matched['flips_vs_pre_sleep']['forgotten_1_to_0']}/{m_matched['flips_vs_pre_sleep']['rescued_0_to_1']} | "
                f"WT2={m_matched['wt2_ppl']:6.2f} | C4={m_matched['c4_ppl']:6.2f} | KL={m_matched['kl_vs_base']:.4f} | "
                f"ARC={m_matched['arc_easy']*100:5.1f}%",
                flush=True,
            )

        results["forks"][name] = {"raw": m_raw, "matched_norm": m_matched}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2))

    print(f"\nSaved Experiment A causal ablation -> {args.output} ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
