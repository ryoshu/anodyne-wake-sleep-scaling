"""Experiment B & C:
  Part B1 — Baseline x Sleep Factorial & Wake beta Sweep (B = 500, Llama-3.2-3B, Sleep every 250):
            Compares 5 editors x {no_sleep, with_sleep}:
              1. std_lora        (beta = 0.0, unconstrained rank-1 LoRA, 3% norm cap)
              2. beta_05         (beta = 0.5, dense right-whitening, 3% norm cap)
              3. vr_whiten_lora  (sketched variance-restored right-whitening, rank = 64)
              4. rls_edit        (full published RLSEdit, IJCAI 2026)
              5. online_c_inv    (beta = 1.0, online float64 Sherman-Morrison, 3% norm cap)
            Logs full B=500 retention (by edit age quintile), final Sleep flip rates (1->0 / 0->1),
            WT2-PPL, C4-PPL, Reg/100, ARC-Easy (200), subspace ratios, and separate Wake/Sleep timings.

  Part B2 — Unified Wake-Sleep + Belief Revision (50 A->B->C chains + 500 BG = 650 edits):
            Runs coord_dd_090 + periodic 50-step WikiText-2 Sleep (every 250 edits + final Sleep)
            to test whether the unified acquisition + recovery + revision system works end-to-end.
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
from datasets import load_dataset

from src.covariance import EigenspaceDiagnostics, Float64CovarianceState, compute_or_load_key_covariance
from src.data import (
    FactExample,
    build_belief_revision_stream,
    get_device,
    load_arc_easy,
    load_counterfact,
    load_model_and_tokenizer,
    load_regression_and_unseen_facts,
    load_wikitext_chunks,
    score_fact_recall,
)
from src.editors import (
    RLSEditLayerState,
    VRWhitenLayerState,
    apply_rls_edit_step,
    run_sleep_sft,
    train_vr_whiten_lora_step,
    train_wake_lora_step,
)
from src.eval import eval_arc_easy, eval_belief_revision, eval_wikitext_ppl

ALL_EDITORS = ["std_lora", "beta_05", "vr_whiten_lora", "rls_edit", "online_c_inv"]


def _free() -> None:
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()


def _load_c4_val_chunks(tokenizer, n_val: int = 64, seq_len: int = 128) -> list[torch.Tensor]:
    ds = load_dataset("allenai/c4", "en", split="validation", streaming=True)
    chunks: list[torch.Tensor] = []
    for row in ds:
        text = row["text"].strip()
        if len(text) < 120:
            continue
        ids = tokenizer(text, return_tensors="pt", truncation=True, max_length=seq_len)["input_ids"]
        if ids.shape[1] >= 32:
            chunks.append(ids)
            if len(chunks) >= n_val:
                break
    return chunks


def _eval_factorial_state(
    model,
    tokenizer,
    edit_facts: Sequence[FactExample],
    reg_facts: Sequence[FactExample],
    wt_val_chunks: Sequence[torch.Tensor],
    c4_val_chunks: Sequence[torch.Tensor],
    arc_questions,
    device: torch.device,
    pre_sleep_recall: dict[int, bool] | None = None,
) -> tuple[dict, dict[int, bool]]:
    all_stats = score_fact_recall(model, tokenizer, edit_facts, device, batch_size=32)
    cur_recall = {f.case_id: all_stats[f.case_id].recalled for f in edit_facts}
    n = len(edit_facts)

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
    wt_ppl = round(eval_wikitext_ppl(model, wt_val_chunks, device), 3)
    c4_ppl = round(eval_wikitext_ppl(model, c4_val_chunks, device), 3)
    arc = round(eval_arc_easy(model, tokenizer, arc_questions, device), 4)

    return {
        "all_edits_acc": round(sum(int(cur_recall[f.case_id]) for f in edit_facts) / max(n, 1), 4),
        "old50_acc": round(sum(int(cur_recall[f.case_id]) for f in edit_facts[: min(50, n)]) / max(min(50, n), 1), 4),
        "new50_acc": round(sum(int(cur_recall[f.case_id]) for f in edit_facts[max(0, n - 50) :]) / max(min(50, n), 1), 4),
        "age_quintiles": age_bins,
        "flips_vs_pre_sleep": flips,
        "regs": regs,
        "n_reg": len(reg_facts),
        "wt2_ppl": wt_ppl,
        "c4_ppl": c4_ppl,
        "arc_easy": arc,
    }, cur_recall


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Experiment B & C: Baseline x Sleep Factorial + Unified Belief Revision")
    p.add_argument("--model", type=str, default="unsloth/Llama-3.2-3B")
    p.add_argument("--layers", type=int, nargs="+", default=[6, 7, 8, 9, 10])
    p.add_argument("--n-edits", type=int, default=500)
    p.add_argument("--sleep-every", type=int, default=250)
    p.add_argument("--sleep-steps", type=int, default=50)
    p.add_argument("--sleep-rank", type=int, default=8)
    p.add_argument("--sleep-lr", type=float, default=2e-4)
    p.add_argument("--n-arc", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--editors", type=str, nargs="+", default=ALL_EDITORS, choices=ALL_EDITORS)
    p.add_argument("--skip-factorial", action="store_true")
    p.add_argument("--skip-unified", action="store_true")
    p.add_argument("--cache-dir", type=Path, default=Path("cache/llama3b"))
    p.add_argument("--sibling-cache-dir", type=Path, default=Path("../platos-weight-space/cache/qwen7b_llama3b"))
    p.add_argument("--output", type=Path, default=Path("results/factorial_and_unified_b500.json"))
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    device = get_device()
    layers = list(args.layers)
    print(f"Device: {device} | Model: {args.model} | B={args.n_edits} | Sleep every {args.sleep_every}", flush=True)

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
        n_reg=100,
        seed=args.seed,
        sibling_cache_dir=sibling_dir,
        model=model,
        tokenizer=tokenizer,
        device=device,
    )

    wt_train_chunks = load_wikitext_chunks(tokenizer, split="train", n_chunks=250, seq_len=128)
    wt_val_chunks = load_wikitext_chunks(tokenizer, split="validation", n_chunks=64, seq_len=128)
    c4_val_chunks = _load_c4_val_chunks(tokenizer, n_val=64, seq_len=128)
    arc_questions = load_arc_easy(n_questions=args.n_arc, seed=args.seed)

    base_wt_ppl = round(eval_wikitext_ppl(model, wt_val_chunks, device), 3)
    base_c4_ppl = round(eval_wikitext_ppl(model, c4_val_chunks, device), 3)
    base_arc = round(eval_arc_easy(model, tokenizer, arc_questions, device), 4)
    print(f"Base: WT2={base_wt_ppl} | C4={base_c4_ppl} | ARC={base_arc*100:.1f}%", flush=True)

    fallback_cov = (sibling_dir / "cov") if sibling_dir is not None else None
    covs = compute_or_load_key_covariance(
        model=model,
        tokenizer=tokenizer,
        layers=layers,
        device=device,
        cache_dir=args.cache_dir / "cov",
        fallback_cache_dir=fallback_cov,
    )
    eig_diag = {l: EigenspaceDiagnostics(covs[l]) for l in layers}

    # Precompute base P_inv for beta=1.0 and beta=0.5 once
    base_p_beta1 = {l: Float64CovarianceState(covs[l], ridge_lambda=0.1, beta=1.0).p_inv for l in layers}
    base_p_beta05 = None
    if not args.skip_factorial and "beta_05" in args.editors:
        print("Precomputing dense beta=0.5 right-whitening operator...", flush=True)
        base_p_beta05 = {}
        for l in layers:
            c64 = covs[l].detach().cpu().to(torch.float64)
            c64 = 0.5 * (c64 + c64.T)
            reg = 0.1 * max(float(torch.diag(c64).mean().item()), 1e-6)
            evals, evecs = torch.linalg.eigh(c64 + reg * torch.eye(c64.shape[0], dtype=torch.float64))
            p05 = (evecs * evals.clamp_min(1e-12).pow(-0.5).unsqueeze(0)) @ evecs.T
            base_p_beta05[l] = 0.5 * (p05 + p05.T)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload: dict = (
        json.loads(args.output.read_text())
        if args.output.exists()
        else {
            "config": {
                "model": args.model,
                "layers": layers,
                "n_edits": args.n_edits,
                "sleep_every": args.sleep_every,
                "sleep_steps": args.sleep_steps,
                "seed": args.seed,
                "base_wt2_ppl": base_wt_ppl,
                "base_c4_ppl": base_c4_ppl,
                "base_arc_easy": base_arc,
            },
            "factorial": {},
            "unified_belief_revision": {},
        }
    )

    # =========================================================================
    # PART B1: Baseline x Sleep Factorial (5 editors x {no_sleep, with_sleep})
    # =========================================================================
    if not args.skip_factorial:
        for editor in args.editors:
            payload["factorial"].setdefault(editor, {})
            for mode in ("no_sleep", "with_sleep"):
                print(f"\n=== Factorial: {editor} | {mode} (B={args.n_edits}) ===", flush=True)
                restore_orig()
                _free()

                cov_states = None
                rls_states = None
                vr_states = None
                online_upd = False

                if editor == "std_lora":
                    cov_states = None
                elif editor == "beta_05":
                    assert base_p_beta05 is not None
                    cov_states = {
                        l: Float64CovarianceState(covs[l], ridge_lambda=0.1, beta=0.5, p_inv_init=base_p_beta05[l])
                        for l in layers
                    }
                    online_upd = False
                elif editor == "online_c_inv":
                    cov_states = {
                        l: Float64CovarianceState(covs[l], ridge_lambda=0.1, beta=1.0, p_inv_init=base_p_beta1[l])
                        for l in layers
                    }
                    online_upd = True
                elif editor == "rls_edit":
                    rls_states = {l: RLSEditLayerState(covs[l], weight_lambda=1.0, anchor_mu=10.0) for l in layers}
                elif editor == "vr_whiten_lora":
                    vr_states = {
                        l: VRWhitenLayerState(
                            covs[l], sketch_rank=64, ridge_lambda=0.1, precomputed_eigh=(eig_diag[l].evals, eig_diag[l].evecs)
                        )
                        for l in layers
                    }

                accum_wake = {l: torch.zeros_like(orig_weights[l], dtype=torch.float32) for l in layers}
                accum_sleep = {l: torch.zeros_like(orig_weights[l], dtype=torch.float32) for l in layers}
                wake_sec = 0.0
                sleep_sec = 0.0
                sleep_cycle = 0
                pre_final_recall: dict[int, bool] | None = None

                for step_idx, fact in enumerate(edit_facts, start=1):
                    tw0 = time.time()
                    if editor in ("std_lora", "beta_05", "online_c_inv"):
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
                            online_update=online_upd,
                            fact_seed=args.seed * 10000 + step_idx,
                        )
                        step_deltas = info.deltas
                    elif editor == "rls_edit":
                        assert rls_states is not None
                        step_deltas = apply_rls_edit_step(
                            model=model,
                            tokenizer=tokenizer,
                            fact=fact,
                            layers=layers,
                            device=device,
                            rls_states=rls_states,
                            steps=5,
                            lr=5e-2,
                            max_norm_ratio=0.03,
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
                            steps=5,
                            lr=5e-3,
                            sm_weight=0.05,
                            max_norm_ratio=0.03,
                            fact_seed=args.seed * 10000 + step_idx,
                        )
                    wake_sec += time.time() - tw0

                    for l in layers:
                        accum_wake[l].add_(step_deltas[l].float())
                    if step_idx % 50 == 0:
                        _free()

                    if mode == "with_sleep" and (step_idx % args.sleep_every == 0):
                        if step_idx == len(edit_facts):
                            # Snapshot recall right before final Sleep to measure exact flip rates
                            pre_stats = score_fact_recall(model, tokenizer, edit_facts, device, batch_size=32)
                            pre_final_recall = {f.case_id: pre_stats[f.case_id].recalled for f in edit_facts}
                        ts0 = time.time()
                        s_deltas = run_sleep_sft(
                            model=model,
                            sft_chunks=wt_train_chunks,
                            layers=layers,
                            device=device,
                            steps=args.sleep_steps,
                            rank=args.sleep_rank,
                            lr=args.sleep_lr,
                            chunk_offset=sleep_cycle * args.sleep_steps,
                            seed=args.seed + sleep_cycle,
                        )
                        sleep_sec += time.time() - ts0
                        sleep_cycle += 1
                        for l in layers:
                            accum_sleep[l].add_(s_deltas[l].float())
                        _free()

                final_metrics, _ = _eval_factorial_state(
                    model, tokenizer, edit_facts, reg_facts, wt_val_chunks, c4_val_chunks,
                    arc_questions, device, pre_sleep_recall=pre_final_recall
                )
                sub_summary = None
                if sleep_cycle > 0:
                    per_l = {l: eig_diag[l].compare_wake_sleep(accum_wake[l], accum_sleep[l]) for l in layers}
                    keys = list(next(iter(per_l.values())).keys())
                    sub_summary = {k: round(statistics.mean(per_l[l][k] for l in layers), 5) for k in keys}

                final_metrics["subspace_metrics"] = sub_summary
                final_metrics["wake_sec"] = round(wake_sec, 1)
                final_metrics["sleep_sec"] = round(sleep_sec, 1)
                payload["factorial"][editor][mode] = final_metrics
                args.output.write_text(json.dumps(payload, indent=2))

                print(
                    f"[{editor:14s} | {mode:10s}] All={final_metrics['all_edits_acc']*100:5.1f}% | "
                    f"Old50={final_metrics['old50_acc']*100:5.1f}% | Reg={final_metrics['regs']:2d} | "
                    f"WT2={final_metrics['wt2_ppl']:7.2f} | C4={final_metrics['c4_ppl']:7.2f} | "
                    f"ARC={final_metrics['arc_easy']*100:5.1f}% | wake={wake_sec:.0f}s sleep={sleep_sec:.0f}s",
                    flush=True,
                )

                if cov_states is not None:
                    for st in cov_states.values():
                        st.release()
                if rls_states is not None:
                    for st in rls_states.values():
                        st.release()
                if vr_states is not None:
                    for st in vr_states.values():
                        st.release()
                accum_wake.clear()
                accum_sleep.clear()
                _free()

    # =========================================================================
    # PART B2: Unified Wake-Sleep + Entry-Layer Coordinated Belief Revision
    # =========================================================================
    if not args.skip_unified:
        print("\n=== Part B2: Unified Wake-Sleep + Belief Revision (coord_dd_090 + Sleep every 250) ===", flush=True)
        restore_orig()
        _free()
        t0 = time.time()

        exclude_ids = {f.case_id for f in reg_facts}
        chains, bg_facts, stream = build_belief_revision_stream(
            all_cf=all_cf,
            exclude_ids=exclude_ids,
            n_chains=50,
            n_background=500,
            seed=args.seed,
            tokenizer=tokenizer,
        )
        cov_states = {
            l: Float64CovarianceState(covs[l], ridge_lambda=0.1, beta=1.0, track_keys=True, p_inv_init=base_p_beta1[l])
            for l in layers
        }
        dd_stats = {"total_matched": 0, "total_downdated": 0, "total_guard_skips": 0, "min_denom": None}
        sleep_cycle = 0

        for idx, item in enumerate(stream, start=1):
            info = train_wake_lora_step(
                model=model,
                tokenizer=tokenizer,
                fact=item.fact,
                layers=layers,
                device=device,
                cov_states=cov_states,
                steps=5,
                lr=5e-3,
                sm_weight=0.05,
                max_norm_ratio=0.03,
                online_update=True,
                downdate_cos_threshold=0.90,
                downdate_guard_eps=1e-6,
                coordinated_entry_layer=True,
                edit_id=idx,
                fact_seed=args.seed * 10000 + idx,
            )
            for dr in info.downdate_results.values():
                dd_stats["total_matched"] += len(dr.matched_ids)
                dd_stats["total_downdated"] += len(dr.downdated_ids)
                dd_stats["total_guard_skips"] += len(dr.skipped_guard_ids)
                if dr.min_denom is not None:
                    dd_stats["min_denom"] = (
                        dr.min_denom if dd_stats["min_denom"] is None else min(dd_stats["min_denom"], dr.min_denom)
                    )
            if idx % 50 == 0:
                _free()

            # Periodic Sleep at 250, 500, and final 650
            if idx in (250, 500, len(stream)):
                run_sleep_sft(
                    model=model,
                    sft_chunks=wt_train_chunks,
                    layers=layers,
                    device=device,
                    steps=args.sleep_steps,
                    rank=args.sleep_rank,
                    lr=args.sleep_lr,
                    chunk_offset=sleep_cycle * args.sleep_steps,
                    seed=args.seed + sleep_cycle,
                )
                sleep_cycle += 1
                _free()
                print(f"[Unified] Completed Sleep cycle {sleep_cycle} at edit {idx}/{len(stream)}", flush=True)

        u_metrics = eval_belief_revision(model, tokenizer, chains, bg_facts, reg_facts, wt_val_chunks, device)
        u_metrics["c4_ppl"] = round(eval_wikitext_ppl(model, c4_val_chunks, device), 3)
        u_metrics["arc_easy"] = round(eval_arc_easy(model, tokenizer, arc_questions, device), 4)
        u_metrics["downdate_stats"] = dd_stats
        u_metrics["sleep_cycles"] = sleep_cycle
        u_metrics["total_elapsed_sec"] = round(time.time() - t0, 1)

        payload["unified_belief_revision"]["coord_dd_090_with_sleep"] = u_metrics
        args.output.write_text(json.dumps(payload, indent=2))
        print(
            f"[Unified coord_dd_090 + Sleep] Latest C={u_metrics['latest_c_acc']*100:5.1f}% | "
            f"Stale A/B={u_metrics['stale_ab_reversion']*100:4.1f}% | "
            f"C>max={u_metrics['latest_beats_stale_logit']*100:5.1f}% | "
            f"BG={u_metrics['background_acc']*100:5.1f}% | Reg={u_metrics['regs']:2d} | "
            f"WT2={u_metrics['wikitext_ppl']:6.2f} | C4={u_metrics['c4_ppl']:6.2f} | ARC={u_metrics['arc_easy']*100:5.1f}%",
            flush=True,
        )

        for st in cov_states.values():
            st.release()
        _free()

    print(f"\nAll Experiment B & C results saved -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
