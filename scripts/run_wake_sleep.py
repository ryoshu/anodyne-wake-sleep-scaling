"""Part 1 & Part 2: Multi-Cycle Geometric Wake-Sleep Scaling (B = 2,000) & Subspace Separation.

Compares 5 continual editing methods across B sequential unseen CounterFact edits:
  1. online_c_inv           : Online float64 Sherman-Morrison P_beta-LoRA (no Sleep)
  2. wake_sleep_500         : Online P_beta-LoRA + 50-step WikiText-2 Sleep SFT every 500 edits
  3. wake_sleep_250         : Online P_beta-LoRA + 50-step WikiText-2 Sleep SFT every 250 edits
  4. rls_edit               : Full published RLSEdit (Wang et al., IJCAI 2026)
  5. vr_whiten_lora         : VR-WhitenLoRA (Wang & Ma, arXiv:2612.12461)

Logs pre-Sleep and post-Sleep checkpoints (Old50, Mid50, New50, Reg/100, ARC-Easy, WT-PPL)
and Part 2 mechanistic eigenspace overlap between Wake and Sleep deltas.
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import time
from pathlib import Path

import torch

from src.covariance import EigenspaceDiagnostics, Float64CovarianceState, compute_or_load_key_covariance
from src.data import (
    get_device,
    load_arc_easy,
    load_counterfact,
    load_model_and_tokenizer,
    load_regression_and_unseen_facts,
    load_wikitext_chunks,
)
from src.editors import (
    RLSEditLayerState,
    VRWhitenLayerState,
    apply_rls_edit_step,
    extract_fact_keys,
    run_sleep_sft,
    train_vr_whiten_lora_step,
    train_wake_lora_step,
)
from src.eval import eval_arc_easy, eval_wake_sleep_checkpoint, eval_wikitext_ppl

ALL_METHODS = [
    "online_c_inv",
    "wake_sleep_500",
    "wake_sleep_250",
    "rls_edit",
    "vr_whiten_lora",
]


def _free() -> None:
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Part 1 & 2: Multi-Cycle Wake-Sleep Scaling + Subspace Diagnostics")
    p.add_argument("--model", type=str, default="unsloth/Llama-3.2-3B")
    p.add_argument("--layers", type=int, nargs="+", default=[6, 7, 8, 9, 10])
    p.add_argument("--n-edits", type=int, default=2000)
    p.add_argument("--checkpoint-every", type=int, default=250)
    p.add_argument("--beta", type=float, default=1.0, help="Exponent for P_beta = (C + lambda I)^{-beta}")
    p.add_argument("--ridge-lambda", type=float, default=1e-1)
    p.add_argument("--sm-weight", type=float, default=0.05)
    p.add_argument("--norm-cap", type=float, default=0.03)
    p.add_argument("--wake-steps", type=int, default=5)
    p.add_argument("--wake-lr", type=float, default=5e-3)
    p.add_argument("--sleep-steps", type=int, default=50)
    p.add_argument("--sleep-rank", type=int, default=8)
    p.add_argument("--sleep-lr", type=float, default=2e-4)
    p.add_argument("--rls-lambda", type=float, default=1.0)
    p.add_argument("--rls-mu", type=float, default=10.0)
    p.add_argument("--rls-lr", type=float, default=5e-2)
    p.add_argument("--vr-sketch-rank", type=int, default=64)
    p.add_argument("--n-arc", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--methods", type=str, nargs="+", default=ALL_METHODS, choices=ALL_METHODS)
    p.add_argument("--cache-dir", type=Path, default=Path("cache/llama3b"))
    p.add_argument("--sibling-cache-dir", type=Path, default=Path("../platos-weight-space/cache/qwen7b_llama3b"))
    p.add_argument("--output", type=Path, default=Path("results/wake_sleep_b2000.json"))
    p.add_argument("--smoke", action="store_true", help="Fast end-to-end smoke test (B=20, sleep=10, small eval).")
    return p.parse_args()


def _aggregate_subspace_metrics(per_layer: dict[int, dict[str, float]]) -> dict[str, float]:
    keys = list(next(iter(per_layer.values())).keys())
    return {k: round(statistics.mean(per_layer[l][k] for l in per_layer), 5) for k in keys}


def _key_drift_cosine(
    before_keys: list[dict[int, torch.Tensor]],
    after_keys: list[dict[int, torch.Tensor]],
    layers: list[int],
) -> float:
    cosines: list[float] = []
    for bk, ak in zip(before_keys, after_keys):
        for l in layers:
            u, v = bk[l].float(), ak[l].float()
            cos = float(torch.dot(u, v).item()) / max(float(u.norm().item() * v.norm().item()), 1e-12)
            cosines.append(cos)
    return round(statistics.mean(cosines), 5) if cosines else 1.0


def main() -> None:
    args = _parse_args()
    if args.smoke:
        args.n_edits = 20
        args.checkpoint_every = 10
        args.sleep_steps = 5
        args.n_arc = 10
        args.output = Path("results/wake_sleep_smoke.json")

    device = get_device()
    layers = list(args.layers)
    print(f"Device: {device} | Model: {args.model} | B={args.n_edits} | Layers={layers}", flush=True)

    model, tokenizer = load_model_and_tokenizer(args.model, device)
    for p in model.parameters():
        p.requires_grad_(False)
    orig_weights = {l: model.model.layers[l].mlp.down_proj.weight.detach().clone().cpu() for l in layers}

    def restore_orig() -> None:
        with torch.no_grad():
            for l in layers:
                w = model.model.layers[l].mlp.down_proj.weight
                w.copy_(orig_weights[l].to(device=w.device, dtype=w.dtype))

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
    print(f"Loaded {len(edit_facts)} unseen edits and {len(reg_facts)} regression facts.", flush=True)

    sft_chunks = load_wikitext_chunks(tokenizer, split="train", n_chunks=400, seq_len=128)
    ppl_chunks = load_wikitext_chunks(tokenizer, split="validation", n_chunks=16 if args.smoke else 64, seq_len=128)
    arc_questions = load_arc_easy(n_questions=args.n_arc, seed=args.seed)

    base_ppl = round(eval_wikitext_ppl(model, ppl_chunks, device), 3)
    base_arc = round(eval_arc_easy(model, tokenizer, arc_questions, device), 4)
    print(f"Base metrics: WT-PPL={base_ppl} | ARC-Easy={base_arc * 100:.1f}%", flush=True)

    fallback_cov = (sibling_dir / "cov") if sibling_dir is not None else None
    covs = compute_or_load_key_covariance(
        model=model,
        tokenizer=tokenizer,
        layers=layers,
        device=device,
        cache_dir=args.cache_dir / "cov",
        fallback_cache_dir=fallback_cov,
    )

    print("Precomputing eigenspace diagnostics for Part 2...", flush=True)
    eig_diag = {l: EigenspaceDiagnostics(covs[l]) for l in layers}
    base_p_inv: dict[int, torch.Tensor] | None = None
    if any(m in ("online_c_inv", "wake_sleep_500", "wake_sleep_250") for m in args.methods):
        print("Precomputing base float64 P_beta^{-1} once across layers...", flush=True)
        base_p_inv = {
            l: Float64CovarianceState(covs[l], ridge_lambda=args.ridge_lambda, beta=args.beta).p_inv
            for l in layers
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload: dict = (
        json.loads(args.output.read_text())
        if args.output.exists()
        else {
            "config": {
                "model": args.model,
                "layers": layers,
                "n_edits": args.n_edits,
                "checkpoint_every": args.checkpoint_every,
                "beta": args.beta,
                "ridge_lambda": args.ridge_lambda,
                "sm_weight": args.sm_weight,
                "norm_cap": args.norm_cap,
                "sleep_steps": args.sleep_steps,
                "sleep_rank": args.sleep_rank,
                "sleep_lr": args.sleep_lr,
                "seed": args.seed,
                "base_wikitext_ppl": base_ppl,
                "base_arc_easy": base_arc,
            },
            "methods": {},
        }
    )

    probe_facts = edit_facts[: min(10, len(edit_facts))]

    for method in args.methods:
        print(f"\n==================== Running method: {method} ====================", flush=True)
        restore_orig()
        _free()
        t0 = time.time()

        sleep_period: int | None = None
        if method == "wake_sleep_500":
            sleep_period = 10 if args.smoke else 500
        elif method == "wake_sleep_250":
            sleep_period = 10 if args.smoke else 250

        cov_states = None
        rls_states = None
        vr_states = None
        if method in ("online_c_inv", "wake_sleep_500", "wake_sleep_250"):
            assert base_p_inv is not None
            cov_states = {
                l: Float64CovarianceState(
                    covs[l], ridge_lambda=args.ridge_lambda, beta=args.beta, p_inv_init=base_p_inv[l]
                )
                for l in layers
            }
        elif method == "rls_edit":
            rls_states = {
                l: RLSEditLayerState(covs[l], weight_lambda=args.rls_lambda, anchor_mu=args.rls_mu)
                for l in layers
            }
        elif method == "vr_whiten_lora":
            vr_states = {
                l: VRWhitenLayerState(
                    covs[l],
                    sketch_rank=args.vr_sketch_rank,
                    ridge_lambda=args.ridge_lambda,
                    precomputed_eigh=(eig_diag[l].evals, eig_diag[l].evecs),
                )
                for l in layers
            }

        accum_wake = {l: torch.zeros_like(orig_weights[l], dtype=torch.float32) for l in layers}
        accum_sleep = {l: torch.zeros_like(orig_weights[l], dtype=torch.float32) for l in layers}
        checkpoints: list[dict] = []
        sleep_diagnostics: list[dict] = []
        sleep_cycle_idx = 0

        for step_idx, fact in enumerate(edit_facts, start=1):
            if cov_states is not None:
                info = train_wake_lora_step(
                    model=model,
                    tokenizer=tokenizer,
                    fact=fact,
                    layers=layers,
                    device=device,
                    cov_states=cov_states,
                    steps=args.wake_steps,
                    lr=args.wake_lr,
                    sm_weight=args.sm_weight,
                    max_norm_ratio=args.norm_cap,
                    online_update=True,
                    fact_seed=args.seed * 10000 + step_idx,
                )
                step_deltas = info.deltas
            elif rls_states is not None:
                step_deltas = apply_rls_edit_step(
                    model=model,
                    tokenizer=tokenizer,
                    fact=fact,
                    layers=layers,
                    device=device,
                    rls_states=rls_states,
                    steps=args.wake_steps,
                    lr=args.rls_lr,
                    max_norm_ratio=args.norm_cap,
                )
            else:
                assert vr_states is not None
                step_deltas = train_vr_whiten_lora_step(
                    model=model,
                    tokenizer=tokenizer,
                    fact=fact,
                    layers=layers,
                    device=device,
                    vr_states=vr_states,
                    steps=args.wake_steps,
                    lr=args.wake_lr,
                    sm_weight=args.sm_weight,
                    max_norm_ratio=args.norm_cap,
                    fact_seed=args.seed * 10000 + step_idx,
                )

            for l in layers:
                accum_wake[l].add_(step_deltas[l].float())

            if step_idx % 50 == 0:
                _free()

            is_ckpt = (step_idx % args.checkpoint_every == 0) or (step_idx == len(edit_facts))
            is_sleep = sleep_period is not None and (step_idx % sleep_period == 0)

            if is_ckpt or is_sleep:
                ckpt = eval_wake_sleep_checkpoint(
                    model=model,
                    tokenizer=tokenizer,
                    edited_facts=edit_facts[:step_idx],
                    reg_facts=reg_facts,
                    ppl_chunks=ppl_chunks,
                    arc_questions=arc_questions,
                    device=device,
                    eval_arc=is_ckpt,
                )
                ckpt["phase"] = "pre_sleep" if is_sleep else "wake"
                ckpt["elapsed_sec"] = round(time.time() - t0, 1)
                checkpoints.append(ckpt)
                print(
                    f"[{method}] B={step_idx:4d} ({ckpt['phase']:9s}) | "
                    f"Old50={ckpt['old50_acc']*100:5.1f}% | New50={ckpt['new50_acc']*100:5.1f}% | "
                    f"Reg={ckpt['regs']:2d}/{ckpt['n_reg']} | PPL={ckpt['wikitext_ppl']:6.2f} | "
                    f"ARC={ckpt['arc_easy']*100 if ckpt['arc_easy'] is not None else -1:5.1f}%",
                    flush=True,
                )

            if is_sleep:
                keys_before = [extract_fact_keys(model, tokenizer, pf, layers, device) for pf in probe_facts]
                sleep_deltas = run_sleep_sft(
                    model=model,
                    sft_chunks=sft_chunks,
                    layers=layers,
                    device=device,
                    steps=args.sleep_steps,
                    rank=args.sleep_rank,
                    lr=args.sleep_lr,
                    chunk_offset=sleep_cycle_idx * args.sleep_steps,
                    seed=args.seed + sleep_cycle_idx,
                )
                keys_after = [extract_fact_keys(model, tokenizer, pf, layers, device) for pf in probe_facts]
                drift_cos = _key_drift_cosine(keys_before, keys_after, layers)
                sleep_cycle_idx += 1

                for l in layers:
                    accum_sleep[l].add_(sleep_deltas[l].float())

                per_layer_sub = {
                    l: eig_diag[l].compare_wake_sleep(accum_wake[l], sleep_deltas[l])
                    for l in layers
                }
                sub_summary = _aggregate_subspace_metrics(per_layer_sub)
                sub_summary["B"] = step_idx
                sub_summary["cycle"] = sleep_cycle_idx
                sub_summary["probe_key_cosine_post_sleep"] = drift_cos
                sleep_diagnostics.append(sub_summary)

                post_ckpt = eval_wake_sleep_checkpoint(
                    model=model,
                    tokenizer=tokenizer,
                    edited_facts=edit_facts[:step_idx],
                    reg_facts=reg_facts,
                    ppl_chunks=ppl_chunks,
                    arc_questions=arc_questions,
                    device=device,
                    eval_arc=is_ckpt,
                )
                post_ckpt["phase"] = "post_sleep"
                post_ckpt["elapsed_sec"] = round(time.time() - t0, 1)
                checkpoints.append(post_ckpt)
                print(
                    f"[{method}] B={step_idx:4d} (post_sleep) | "
                    f"Old50={post_ckpt['old50_acc']*100:5.1f}% | New50={post_ckpt['new50_acc']*100:5.1f}% | "
                    f"Reg={post_ckpt['regs']:2d}/{post_ckpt['n_reg']} | PPL={post_ckpt['wikitext_ppl']:6.2f} | "
                    f"|cos(W,S)|={sub_summary['abs_cosine_full']:.4f} | key_cos={drift_cos:.4f}",
                    flush=True,
                )

        # Final cumulative Wake vs Sleep subspace separation (if any Sleep occurred)
        cumulative_subspace = None
        if sleep_cycle_idx > 0:
            per_layer_cum = {l: eig_diag[l].compare_wake_sleep(accum_wake[l], accum_sleep[l]) for l in layers}
            cumulative_subspace = _aggregate_subspace_metrics(per_layer_cum)

        payload["methods"][method] = {
            "checkpoints": checkpoints,
            "sleep_diagnostics": sleep_diagnostics,
            "cumulative_subspace": cumulative_subspace,
            "total_elapsed_sec": round(time.time() - t0, 1),
        }
        args.output.write_text(json.dumps(payload, indent=2))
        print(f"Saved results for {method} -> {args.output}", flush=True)

        # Explicitly release large float64/MPS state before next method
        if cov_states is not None:
            for st in cov_states.values():
                st.release()
            cov_states = None
        if rls_states is not None:
            for st in rls_states.values():
                st.release()
            rls_states = None
        if vr_states is not None:
            for st in vr_states.values():
                st.release()
            vr_states = None
        accum_wake.clear()
        accum_sleep.clear()
        _free()


if __name__ == "__main__":
    main()
