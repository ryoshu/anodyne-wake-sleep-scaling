"""Path 2c: 3-Seed Replication (B = 2,000) on Llama-3.2-3B with Full-2,000 Canonical & Paraphrase Retention.

Runs 3 independent edit-stream permutations (seeds 42, 123, 777) comparing:
  - online_c_inv    (no Sleep)
  - wake_sleep_250  (8 Sleep cycles, 50 steps WikiText-2 rank-8 LoRA every 250 edits)

At B = 2,000, evaluates:
  - Full canonical next-token recall across ALL 2,000 edited facts (and 4 age quartiles)
  - Distractor-stripped paraphrase recall across a stratified 200-fact sample (50 per quartile)
  - Old50, Mid50, New50, Reg/100, WT2-PPL, C4-PPL, ARC-Easy (200), and subspace separation metrics
Saves incrementally after each (seed, method) run and computes mean ± std + paired deltas.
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
    get_device,
    load_arc_easy,
    load_counterfact,
    load_model_and_tokenizer,
    load_regression_and_unseen_facts,
    load_wikitext_chunks,
    score_fact_recall,
    strip_distractor_prefix,
)
from src.editors import run_sleep_sft, train_wake_lora_step
from src.eval import eval_arc_easy, eval_prompt_recall, eval_wikitext_ppl


def _free() -> None:
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()


def _load_c4_val(tokenizer, n_val: int = 64, seq_len: int = 128) -> list[torch.Tensor]:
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


@torch.no_grad()
def _eval_stratified_paraphrase(
    model,
    tokenizer,
    edit_facts: Sequence[FactExample],
    device: torch.device,
    per_quartile: int = 50,
) -> dict[str, float]:
    """Evaluate clean distractor-stripped paraphrase recall on 50 facts per 500-edit quartile (200 total)."""
    n = len(edit_facts)
    q = max(1, n // 4)
    q_scores = {}
    all_hits = []
    for qi in range(4):
        sl = edit_facts[qi * q : qi * q + min(per_quartile, q)]
        hits = []
        for f in sl:
            raw_ps = f.paraphrase_prompts[1:] if len(f.paraphrase_prompts) > 1 else f.paraphrase_prompts
            clean_ps = [strip_distractor_prefix(p, f.subject) for p in raw_ps]
            if clean_ps:
                ph = sum(int(eval_prompt_recall(model, tokenizer, p, f.target_true, device)[0]) for p in clean_ps) / len(clean_ps)
                hits.append(ph)
                all_hits.append(ph)
        q_scores[f"q{qi+1}_para"] = round(statistics.mean(hits), 4) if hits else 0.0
    q_scores["all_para_200"] = round(statistics.mean(all_hits), 4) if all_hits else 0.0
    return q_scores


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, default="unsloth/Llama-3.2-3B")
    p.add_argument("--n-edits", type=int, default=2000)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 777])
    p.add_argument("--output", type=Path, default=Path("results/multiseed_llama3b_b2000.json"))
    args = p.parse_args()

    device = get_device()
    layers = [6, 7, 8, 9, 10]
    print(f"Device: {device} | Model: {args.model} | B={args.n_edits} | Seeds={args.seeds}", flush=True)

    model, tokenizer = load_model_and_tokenizer(args.model, device)
    for param in model.parameters():
        param.requires_grad_(False)
    orig_weights = {l: model.model.layers[l].mlp.down_proj.weight.detach().clone().cpu() for l in layers}

    def restore_orig() -> None:
        with torch.no_grad():
            for l in layers:
                w = model.model.layers[l].mlp.down_proj.weight
                w.copy_(orig_weights[l].to(device=w.device, dtype=w.dtype))

    all_cf = load_counterfact(max_examples=None)
    sib = Path("../platos-weight-space/cache/qwen7b_llama3b")
    wt_train = load_wikitext_chunks(tokenizer, split="train", n_chunks=450, seq_len=128)
    wt_val = load_wikitext_chunks(tokenizer, split="validation", n_chunks=64, seq_len=128)
    c4_val = _load_c4_val(tokenizer, n_val=64, seq_len=128)
    arc_questions = load_arc_easy(n_questions=200, seed=42)

    base_wt = round(eval_wikitext_ppl(model, wt_val, device), 3)
    base_c4 = round(eval_wikitext_ppl(model, c4_val, device), 3)
    base_arc = round(eval_arc_easy(model, tokenizer, arc_questions, device), 4)
    print(f"Base: WT2={base_wt} | C4={base_c4} | ARC={base_arc*100:.1f}%", flush=True)

    covs = compute_or_load_key_covariance(model, tokenizer, layers, device, Path("cache/llama3b/cov"), sib / "cov")
    eig_diag = {l: EigenspaceDiagnostics(covs[l]) for l in layers}
    base_p_inv = {l: Float64CovarianceState(covs[l], ridge_lambda=0.1, beta=1.0).p_inv for l in layers}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload: dict = (
        json.loads(args.output.read_text())
        if args.output.exists()
        else {
            "config": {
                "model": args.model,
                "n_edits": args.n_edits,
                "seeds": args.seeds,
                "base_wt2_ppl": base_wt,
                "base_c4_ppl": base_c4,
                "base_arc_easy": base_arc,
            },
            "runs": {},
            "summary": {},
        }
    )

    for seed in args.seeds:
        skey = str(seed)
        payload["runs"].setdefault(skey, {})
        reg_facts, edit_facts = load_regression_and_unseen_facts(
            all_cf, args.n_edits, 100, seed, sib, model, tokenizer, device
        )

        for method in ("online_c_inv", "wake_sleep_250"):
            if method in payload["runs"][skey]:
                print(f"[Skip] seed={seed} {method} already saved.", flush=True)
                continue

            print(f"\n=== Seed {seed} | {method} (B={args.n_edits}) ===", flush=True)
            restore_orig()
            _free()
            t0 = time.time()

            cov_states = {
                l: Float64CovarianceState(covs[l], ridge_lambda=0.1, beta=1.0, p_inv_init=base_p_inv[l])
                for l in layers
            }
            accum_wake = {l: torch.zeros_like(orig_weights[l], dtype=torch.float32) for l in layers}
            accum_sleep = {l: torch.zeros_like(orig_weights[l], dtype=torch.float32) for l in layers}
            sleep_cycle = 0

            for idx, fact in enumerate(edit_facts, start=1):
                info = train_wake_lora_step(
                    model, tokenizer, fact, layers, device, cov_states,
                    steps=5, lr=5e-3, sm_weight=0.05, max_norm_ratio=0.03,
                    online_update=True, fact_seed=seed * 10000 + idx,
                )
                for l in layers:
                    accum_wake[l].add_(info.deltas[l].float())
                if idx % 50 == 0:
                    _free()

                if method == "wake_sleep_250" and (idx % 250 == 0):
                    s_deltas = run_sleep_sft(
                        model, wt_train, layers, device,
                        steps=50, rank=8, lr=2e-4,
                        chunk_offset=sleep_cycle * 50, seed=seed + sleep_cycle,
                    )
                    sleep_cycle += 1
                    for l in layers:
                        accum_sleep[l].add_(s_deltas[l].float())
                    _free()

                if idx % 500 == 0:
                    print(f"  [seed={seed} {method}] {idx}/{args.n_edits} ({time.time() - t0:.1f}s)", flush=True)

            # Release P_inv before full-2,000 evaluation
            for st in cov_states.values():
                st.release()
            cov_states = None
            _free()

            # Full 2,000-edit canonical recall + quartiles
            all_stats = score_fact_recall(model, tokenizer, edit_facts, device, batch_size=32)
            n = len(edit_facts)
            all_2000_acc = sum(int(all_stats[f.case_id].recalled) for f in edit_facts) / n
            old50_acc = sum(int(all_stats[f.case_id].recalled) for f in edit_facts[:50]) / 50
            mid50_acc = sum(int(all_stats[f.case_id].recalled) for f in edit_facts[975:1025]) / 50
            new50_acc = sum(int(all_stats[f.case_id].recalled) for f in edit_facts[-50:]) / 50
            q_size = n // 4
            quartiles = {
                f"q{qi+1}": round(
                    sum(int(all_stats[f.case_id].recalled) for f in edit_facts[qi * q_size : (qi + 1) * q_size]) / q_size, 4
                )
                for qi in range(4)
            }

            para_res = _eval_stratified_paraphrase(model, tokenizer, edit_facts, device, per_quartile=50)
            reg_stats = score_fact_recall(model, tokenizer, reg_facts, device, batch_size=32)
            regs = sum(1 for s in reg_stats.values() if not s.recalled)
            wt_ppl = round(eval_wikitext_ppl(model, wt_val, device), 3)
            c4_ppl = round(eval_wikitext_ppl(model, c4_val, device), 3)
            arc = round(eval_arc_easy(model, tokenizer, arc_questions, device), 4)

            sub_summary = None
            if sleep_cycle > 0:
                per_l = {l: eig_diag[l].compare_wake_sleep(accum_wake[l], accum_sleep[l]) for l in layers}
                keys = list(next(iter(per_l.values())).keys())
                sub_summary = {k: round(statistics.mean(per_l[l][k] for l in layers), 5) for k in keys}

            res = {
                "all_2000_acc": round(all_2000_acc, 4),
                "quartiles": quartiles,
                "paraphrase": para_res,
                "old50_acc": round(old50_acc, 4),
                "mid50_acc": round(mid50_acc, 4),
                "new50_acc": round(new50_acc, 4),
                "regs": regs,
                "wt2_ppl": wt_ppl,
                "c4_ppl": c4_ppl,
                "arc_easy": arc,
                "subspace": sub_summary,
                "elapsed_sec": round(time.time() - t0, 1),
            }
            payload["runs"][skey][method] = res
            args.output.write_text(json.dumps(payload, indent=2))
            print(
                f"[seed={seed} {method:14s}] All2k={all_2000_acc*100:5.1f}% | Para={para_res['all_para_200']*100:5.1f}% | "
                f"Old50={old50_acc*100:5.1f}% | Reg={regs:2d} | WT2={wt_ppl:6.2f} | C4={c4_ppl:6.2f} | ARC={arc*100:5.1f}%",
                flush=True,
            )

            accum_wake.clear()
            accum_sleep.clear()
            _free()

    # Compute mean ± std across seeds
    for method in ("online_c_inv", "wake_sleep_250"):
        m_runs = [payload["runs"][str(s)][method] for s in args.seeds if method in payload["runs"].get(str(s), {})]
        if len(m_runs) >= 2:
            def _ms(vals):
                return {"mean": round(statistics.mean(vals), 4), "std": round(statistics.stdev(vals), 4)}
            payload["summary"][method] = {
                "n_seeds": len(m_runs),
                "all_2000_acc": _ms([r["all_2000_acc"] for r in m_runs]),
                "all_para_200": _ms([r["paraphrase"]["all_para_200"] for r in m_runs]),
                "old50_acc": _ms([r["old50_acc"] for r in m_runs]),
                "mid50_acc": _ms([r["mid50_acc"] for r in m_runs]),
                "regs": _ms([r["regs"] for r in m_runs]),
                "wt2_ppl": _ms([r["wt2_ppl"] for r in m_runs]),
                "c4_ppl": _ms([r["c4_ppl"] for r in m_runs]),
                "arc_easy": _ms([r["arc_easy"] for r in m_runs]),
            }

    args.output.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved 3-seed replication -> {args.output}", flush=True)
    print(json.dumps(payload["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
