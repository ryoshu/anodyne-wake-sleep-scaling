"""Evaluation metrics for Wake-Sleep scaling, ARC-Easy, WikiText-2 PPL, and Belief Revision."""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn.functional as F

from src.data import (
    ArcQuestion,
    BeliefRevisionChain,
    FactExample,
    first_target_token_id,
    score_fact_recall,
    strip_distractor_prefix,
)


@torch.no_grad()
def eval_prompt_recall(
    model,
    tokenizer,
    prompt: str,
    target_true: str,
    device: torch.device,
) -> tuple[bool, int, float, int]:
    """Evaluate greedy next-token recall; returns (is_top1, rank, prob, top_token_id)."""
    enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=True).to(device)
    logits = model(**enc, use_cache=False).logits[0, -1, :].float()
    probs = torch.softmax(logits, dim=-1)
    tid = first_target_token_id(tokenizer, target_true)
    top_id = int(torch.argmax(logits).item())
    rank = int((logits > logits[tid]).sum().item()) + 1
    prob = float(probs[tid].item())
    return (top_id == tid), rank, prob, top_id


@torch.no_grad()
def eval_wikitext_ppl(
    model,
    ppl_chunks: Sequence[torch.Tensor],
    device: torch.device,
) -> float:
    """Compute validation perplexity over tokenized WikiText-2 chunks."""
    nll_sum = 0.0
    tok_sum = 0
    for ids in ppl_chunks:
        inp = ids.to(device)
        out = model(input_ids=inp, labels=inp, use_cache=False)
        n_tok = int(inp.shape[1]) - 1
        nll_sum += float(out.loss.item()) * n_tok
        tok_sum += n_tok
    return math.exp(min(nll_sum / max(tok_sum, 1), 20.0))


@torch.no_grad()
def eval_arc_easy(
    model,
    tokenizer,
    questions: Sequence[ArcQuestion],
    device: torch.device,
) -> float:
    """Length-normalized log-likelihood multiple-choice accuracy on ARC-Easy."""
    if not questions:
        return 0.0
    correct = 0
    for q in questions:
        prefix = f"Question: {q.question}\nAnswer:"
        prefix_ids = tokenizer.encode(prefix, add_special_tokens=True)
        best_score = -1e9
        best_idx = 0
        for idx, choice in enumerate(q.choices):
            full_ids = tokenizer.encode(f"{prefix} {choice}", add_special_tokens=True)
            if len(full_ids) <= len(prefix_ids):
                continue
            inp = torch.tensor([full_ids], device=device, dtype=torch.long)
            logits = model(input_ids=inp, use_cache=False).logits[0, :-1, :].float()
            targets = inp[0, 1:]
            log_probs = F.log_softmax(logits, dim=-1)
            start = max(len(prefix_ids) - 1, 0)
            choice_lp = log_probs[start:].gather(1, targets[start:].unsqueeze(1)).squeeze(1)
            score = float(choice_lp.mean().item())
            if score > best_score:
                best_score = score
                best_idx = idx
        correct += int(best_idx == q.answer_idx)
    return correct / len(questions)


@torch.no_grad()
def score_fact_subset(
    model,
    tokenizer,
    facts: Sequence[FactExample],
    device: torch.device,
) -> tuple[float, float]:
    """Compute canonical recall and distractor-stripped paraphrase recall on a fact slice."""
    if not facts:
        return 0.0, 0.0
    can_hits = 0
    para_sum = 0.0
    for f in facts:
        ok, _, _, _ = eval_prompt_recall(model, tokenizer, f.prompt, f.target_true, device)
        can_hits += int(ok)
        raw_ps = f.paraphrase_prompts[1:] if len(f.paraphrase_prompts) > 1 else f.paraphrase_prompts
        clean_ps = [strip_distractor_prefix(p, f.subject) for p in raw_ps]
        if clean_ps:
            p_hits = sum(int(eval_prompt_recall(model, tokenizer, p, f.target_true, device)[0]) for p in clean_ps)
            para_sum += p_hits / len(clean_ps)
    n = len(facts)
    return can_hits / n, para_sum / n


@torch.no_grad()
def eval_wake_sleep_checkpoint(
    model,
    tokenizer,
    edited_facts: Sequence[FactExample],
    reg_facts: Sequence[FactExample],
    ppl_chunks: Sequence[torch.Tensor],
    arc_questions: Sequence[ArcQuestion],
    device: torch.device,
    eval_arc: bool = True,
) -> dict:
    """Evaluate Old50, Mid50 (when B >= 1025), New50, Reg/100, WT-PPL, and ARC-Easy."""
    b = len(edited_facts)
    old_slice = edited_facts[: min(50, b)]
    new_slice = edited_facts[max(0, b - 50) :]

    old_acc, old_para = score_fact_subset(model, tokenizer, old_slice, device)
    if b <= 50:
        new_acc, new_para = old_acc, old_para
    else:
        new_acc, new_para = score_fact_subset(model, tokenizer, new_slice, device)

    mid_acc: float | None = None
    mid_para: float | None = None
    if b >= 1025:
        mid_slice = edited_facts[975:1025]
        mid_acc, mid_para = score_fact_subset(model, tokenizer, mid_slice, device)

    reg_stats = score_fact_recall(model, tokenizer, reg_facts, device, batch_size=32)
    regs = sum(1 for s in reg_stats.values() if not s.recalled)
    ppl = eval_wikitext_ppl(model, ppl_chunks, device)
    arc = eval_arc_easy(model, tokenizer, arc_questions, device) if (eval_arc and arc_questions) else None

    return {
        "B": b,
        "old50_acc": round(old_acc, 4),
        "old50_para": round(old_para, 4),
        "mid50_acc": round(mid_acc, 4) if mid_acc is not None else None,
        "mid50_para": round(mid_para, 4) if mid_para is not None else None,
        "new50_acc": round(new_acc, 4),
        "new50_para": round(new_para, 4),
        "regs": regs,
        "n_reg": len(reg_facts),
        "wikitext_ppl": round(ppl, 3),
        "arc_easy": round(arc, 4) if arc is not None else None,
    }


@torch.no_grad()
def eval_belief_revision(
    model,
    tokenizer,
    chains: Sequence[BeliefRevisionChain],
    background_facts: Sequence[FactExample],
    reg_facts: Sequence[FactExample],
    ppl_chunks: Sequence[torch.Tensor],
    device: torch.device,
) -> dict:
    """Evaluate A -> B -> C belief revision: latest C accuracy, stale A/B reversion, background retention."""
    latest_hits = 0
    stale_a_hits = 0
    stale_b_hits = 0
    latest_beats_stale = 0

    for chain in chains:
        enc = tokenizer(chain.prompt, return_tensors="pt", add_special_tokens=True).to(device)
        logits = model(**enc, use_cache=False).logits[0, -1, :].float()
        top_id = int(torch.argmax(logits).item())
        tid_a = first_target_token_id(tokenizer, chain.targets[0])
        tid_b = first_target_token_id(tokenizer, chain.targets[1])
        tid_c = first_target_token_id(tokenizer, chain.targets[2])

        if top_id == tid_c:
            latest_hits += 1
        elif top_id == tid_a:
            stale_a_hits += 1
        elif top_id == tid_b:
            stale_b_hits += 1

        if float(logits[tid_c].item()) > max(float(logits[tid_a].item()), float(logits[tid_b].item())):
            latest_beats_stale += 1

    n_chains = max(len(chains), 1)
    bg_stats = score_fact_recall(model, tokenizer, background_facts, device, batch_size=32)
    bg_acc = sum(1 for s in bg_stats.values() if s.recalled) / max(len(background_facts), 1)

    reg_stats = score_fact_recall(model, tokenizer, reg_facts, device, batch_size=32)
    regs = sum(1 for s in reg_stats.values() if not s.recalled)
    ppl = eval_wikitext_ppl(model, ppl_chunks, device)

    return {
        "n_chains": len(chains),
        "latest_c_acc": round(latest_hits / n_chains, 4),
        "stale_a_reversion": round(stale_a_hits / n_chains, 4),
        "stale_b_reversion": round(stale_b_hits / n_chains, 4),
        "stale_ab_reversion": round((stale_a_hits + stale_b_hits) / n_chains, 4),
        "latest_beats_stale_logit": round(latest_beats_stale / n_chains, 4),
        "background_acc": round(bg_acc, 4),
        "n_background": len(background_facts),
        "regs": regs,
        "n_reg": len(reg_facts),
        "wikitext_ppl": round(ppl, 3),
    }
