"""Part 3: Belief Revision (A -> B -> C) via Guarded Float64 Sherman-Morrison Downdating.

Constructs 50 multi-hop revision chains (Entity -> A -> B -> C) interleaved randomly among
500 non-conflicting background CounterFact edits, and compares:
  1. online_c_inv            : Standard Online float64 Sherman-Morrison P_beta-LoRA (no downdating)
  2. online_c_inv_dd_085     : Cosine-matched (tau=0.85) guarded float64 SM downdating
  3. online_c_inv_dd_090     : Cosine-matched (tau=0.90) guarded float64 SM downdating
  4. rls_edit                : Full published RLSEdit (anchor-penalized Woodbury baseline)
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import torch

from src.covariance import Float64CovarianceState, compute_or_load_key_covariance
from src.data import (
    build_belief_revision_stream,
    get_device,
    load_counterfact,
    load_model_and_tokenizer,
    load_regression_and_unseen_facts,
    load_wikitext_chunks,
)
from src.editors import RLSEditLayerState, apply_rls_edit_step, train_wake_lora_step
from src.eval import eval_belief_revision

ALL_METHODS = [
    "online_c_inv",
    "online_c_inv_dd_085",
    "online_c_inv_dd_090",
    "coord_dd_090",
    "coord_dd_090_a025",
    "coord_dd_090_a050",
    "coord_dd_090_a075",
    "coord_dd_090_adapt10",
    "coord_dd_unwrite_090",
    "rls_edit",
]


def _free() -> None:
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Part 3: Belief Revision (A -> B -> C) via Guarded SM Downdating")
    p.add_argument("--model", type=str, default="unsloth/Llama-3.2-3B")
    p.add_argument("--layers", type=int, nargs="+", default=[6, 7, 8, 9, 10])
    p.add_argument("--n-chains", type=int, default=50)
    p.add_argument("--n-background", type=int, default=500)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--ridge-lambda", type=float, default=1e-1)
    p.add_argument("--sm-weight", type=float, default=0.05)
    p.add_argument("--guard-eps", type=float, default=1e-6)
    p.add_argument("--norm-cap", type=float, default=0.03)
    p.add_argument("--wake-steps", type=int, default=5)
    p.add_argument("--wake-lr", type=float, default=5e-3)
    p.add_argument("--rls-lambda", type=float, default=1.0)
    p.add_argument("--rls-mu", type=float, default=10.0)
    p.add_argument("--rls-lr", type=float, default=5e-2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--methods", type=str, nargs="+", default=ALL_METHODS, choices=ALL_METHODS)
    p.add_argument("--cache-dir", type=Path, default=Path("cache/llama3b"))
    p.add_argument("--sibling-cache-dir", type=Path, default=Path("../platos-weight-space/cache/qwen7b_llama3b"))
    p.add_argument("--output", type=Path, default=Path("results/belief_revision.json"))
    p.add_argument("--smoke", action="store_true", help="Fast smoke test (5 chains + 20 background edits).")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    if args.smoke:
        args.n_chains = 5
        args.n_background = 20
        args.output = Path("results/belief_revision_smoke.json")

    device = get_device()
    layers = list(args.layers)
    print(
        f"Device: {device} | Model: {args.model} | Chains={args.n_chains} | Background={args.n_background}",
        flush=True,
    )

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
    reg_facts, _ = load_regression_and_unseen_facts(
        all_cf=all_cf,
        n_edits=10,
        n_reg=20 if args.smoke else 100,
        seed=args.seed,
        sibling_cache_dir=sibling_dir,
        model=model,
        tokenizer=tokenizer,
        device=device,
    )
    exclude_ids = {f.case_id for f in reg_facts}

    chains, bg_facts, stream = build_belief_revision_stream(
        all_cf=all_cf,
        exclude_ids=exclude_ids,
        n_chains=args.n_chains,
        n_background=args.n_background,
        seed=args.seed,
        tokenizer=tokenizer,
    )
    print(f"Built stream of {len(stream)} edits ({len(chains)} chains x 3 + {len(bg_facts)} bg).", flush=True)

    ppl_chunks = load_wikitext_chunks(tokenizer, split="validation", n_chunks=16 if args.smoke else 64, seq_len=128)
    fallback_cov = (sibling_dir / "cov") if sibling_dir is not None else None
    covs = compute_or_load_key_covariance(
        model=model,
        tokenizer=tokenizer,
        layers=layers,
        device=device,
        cache_dir=args.cache_dir / "cov",
        fallback_cache_dir=fallback_cov,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload: dict = (
        json.loads(args.output.read_text())
        if args.output.exists()
        else {
            "config": {
                "model": args.model,
                "layers": layers,
                "n_chains": args.n_chains,
                "n_background": args.n_background,
                "stream_len": len(stream),
                "beta": args.beta,
                "ridge_lambda": args.ridge_lambda,
                "sm_weight": args.sm_weight,
                "guard_eps": args.guard_eps,
                "norm_cap": args.norm_cap,
                "seed": args.seed,
            },
            "methods": {},
        }
    )

    base_p_inv: dict[int, torch.Tensor] | None = None
    if any(m != "rls_edit" for m in args.methods):
        print("Precomputing base float64 P_beta^{-1} once across layers...", flush=True)
        base_p_inv = {
            l: Float64CovarianceState(covs[l], ridge_lambda=args.ridge_lambda, beta=args.beta).p_inv
            for l in layers
        }

    for method in args.methods:
        print(f"\n==================== Running method: {method} ====================", flush=True)
        restore_orig()
        _free()
        t0 = time.time()

        dd_tau: float | None = None
        dd_alpha: float = 1.0
        coordinated = False
        use_unwrite = False
        collision_steps: int | None = None
        if method == "online_c_inv_dd_085":
            dd_tau = 0.85
        elif method == "online_c_inv_dd_090":
            dd_tau = 0.90
        elif method == "coord_dd_090":
            dd_tau = 0.90
            coordinated = True
        elif method == "coord_dd_090_a025":
            dd_tau = 0.90
            dd_alpha = 0.25
            coordinated = True
        elif method == "coord_dd_090_a050":
            dd_tau = 0.90
            dd_alpha = 0.50
            coordinated = True
        elif method == "coord_dd_090_a075":
            dd_tau = 0.90
            dd_alpha = 0.75
            coordinated = True
        elif method == "coord_dd_090_adapt10":
            dd_tau = 0.90
            coordinated = True
            collision_steps = 10
        elif method == "coord_dd_unwrite_090":
            dd_tau = 0.90
            coordinated = True
            use_unwrite = True

        cov_states = None
        rls_states = None
        rank1_bank = {} if use_unwrite else None
        if method == "rls_edit":
            rls_states = {
                l: RLSEditLayerState(covs[l], weight_lambda=args.rls_lambda, anchor_mu=args.rls_mu)
                for l in layers
            }
        else:
            assert base_p_inv is not None
            cov_states = {
                l: Float64CovarianceState(
                    covs[l],
                    ridge_lambda=args.ridge_lambda,
                    beta=args.beta,
                    track_keys=(dd_tau is not None),
                    p_inv_init=base_p_inv[l],
                )
                for l in layers
            }

        dd_stats = {"total_matched": 0, "total_downdated": 0, "total_guard_skips": 0, "min_denom": None}

        for idx, item in enumerate(stream, start=1):
            if cov_states is not None:
                info = train_wake_lora_step(
                    model=model,
                    tokenizer=tokenizer,
                    fact=item.fact,
                    layers=layers,
                    device=device,
                    cov_states=cov_states,
                    steps=args.wake_steps,
                    lr=args.wake_lr,
                    sm_weight=args.sm_weight,
                    max_norm_ratio=args.norm_cap,
                    online_update=True,
                    downdate_cos_threshold=dd_tau,
                    downdate_guard_eps=args.guard_eps,
                    downdate_alpha=dd_alpha,
                    coordinated_entry_layer=coordinated,
                    collision_steps=collision_steps,
                    rank1_bank=rank1_bank,
                    edit_id=idx,
                    fact_seed=args.seed * 10000 + idx,
                )
                for dr in info.downdate_results.values():
                    dd_stats["total_matched"] += len(dr.matched_ids)
                    dd_stats["total_downdated"] += len(dr.downdated_ids)
                    dd_stats["total_guard_skips"] += len(dr.skipped_guard_ids)
                    if dr.min_denom is not None:
                        dd_stats["min_denom"] = (
                            dr.min_denom
                            if dd_stats["min_denom"] is None
                            else min(dd_stats["min_denom"], dr.min_denom)
                        )
            else:
                assert rls_states is not None
                apply_rls_edit_step(
                    model=model,
                    tokenizer=tokenizer,
                    fact=item.fact,
                    layers=layers,
                    device=device,
                    rls_states=rls_states,
                    steps=args.wake_steps,
                    lr=args.rls_lr,
                    max_norm_ratio=args.norm_cap,
                )

            if idx % 50 == 0:
                _free()
            if idx % 100 == 0 or idx == len(stream):
                print(f"[{method}] Processed {idx}/{len(stream)} edits ({time.time() - t0:.1f}s)", flush=True)

        metrics = eval_belief_revision(
            model=model,
            tokenizer=tokenizer,
            chains=chains,
            background_facts=bg_facts,
            reg_facts=reg_facts,
            ppl_chunks=ppl_chunks,
            device=device,
        )
        metrics["downdate_stats"] = dd_stats
        metrics["total_elapsed_sec"] = round(time.time() - t0, 1)

        print(
            f"[{method}] Latest C={metrics['latest_c_acc']*100:5.1f}% | "
            f"Stale A/B={metrics['stale_ab_reversion']*100:4.1f}% | "
            f"BG={metrics['background_acc']*100:5.1f}% | "
            f"Reg={metrics['regs']:2d}/{metrics['n_reg']} | PPL={metrics['wikitext_ppl']:6.2f}",
            flush=True,
        )

        payload["methods"][method] = metrics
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
        rank1_bank = None
        _free()


if __name__ == "__main__":
    main()
