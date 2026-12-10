"""Dataset loading, model helpers, and A -> B -> C belief-revision stream construction."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass
class FactExample:
    case_id: int
    subject: str
    prompt: str
    target_true: str
    relation_id: str
    paraphrase_prompts: list[str]
    neighborhood_prompts: list[str]


@dataclass
class RecallStat:
    case_id: int
    recalled: bool
    target_rank: int
    target_prob: float
    predicted_token: str


@dataclass
class BeliefRevisionChain:
    """A 3-stage conflicting edit chain (A -> B -> C) on a single entity/prompt."""

    chain_id: int
    case_id: int
    subject: str
    prompt: str
    relation_id: str
    targets: list[str]  # [A, B, C]
    paraphrase_prompts: list[str]


@dataclass
class RevisionStreamItem:
    """Single edit step in an interleaved belief-revision + background stream."""

    fact: FactExample
    is_revision: bool
    chain_id: int | None = None
    stage: int | None = None  # 0=A, 1=B, 2=C


@dataclass
class ArcQuestion:
    question: str
    choices: list[str]
    answer_idx: int


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_model_and_tokenizer(
    model_name: str,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
):
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=dtype,
        low_cpu_mem_usage=True,
    )
    model.to(device)
    model.eval()
    return model, tokenizer


def first_target_token_id(tokenizer, target_str: str) -> int:
    """Return the first token ID of `target_str` with a leading space."""
    text = target_str if target_str.startswith(" ") else f" {target_str}"
    ids = tokenizer.encode(text, add_special_tokens=False)
    if not ids:
        ids = tokenizer.encode(target_str, add_special_tokens=False)
    return int(ids[0])


def find_last_subject_token_idx(tokenizer, prompt: str, subject: str) -> int:
    """Return the token index of the last token belonging to `subject` in `prompt`."""
    char_start = prompt.find(subject)
    enc = tokenizer(prompt, return_offsets_mapping=True, add_special_tokens=True)
    input_ids = enc["input_ids"]
    offsets = enc["offset_mapping"]

    if char_start == -1:
        return len(input_ids) - 1

    char_end = char_start + len(subject)
    last_idx = None
    for idx, (s, e) in enumerate(offsets):
        if e == 0 and s == 0:
            continue
        if s < char_end and e > char_start:
            last_idx = idx

    return last_idx if last_idx is not None else len(input_ids) - 1


def strip_distractor_prefix(prompt: str, subject: str) -> str:
    """Strip CounterFact's random prepended distractor sentence before `subject`."""
    idx = prompt.find(subject)
    if idx <= 0:
        return prompt.strip()
    prefix = prompt[:idx]
    cut = -1
    for sep in (". ", "! ", "? ", "\n"):
        pos = prefix.rfind(sep)
        if pos != -1:
            cut = max(cut, pos + len(sep))
    return prompt[cut:].strip() if cut != -1 else prompt.strip()


def load_counterfact(
    dataset_name: str = "azhx/counterfact",
    split: str = "train",
    max_examples: int | None = None,
) -> list[FactExample]:
    """Load CounterFact examples with paraphrases and neighborhood prompts."""
    ds = load_dataset(dataset_name, split=split)
    examples: list[FactExample] = []

    for i, row in enumerate(ds):
        if max_examples is not None and len(examples) >= max_examples:
            break

        if "requested_rewrite" in row and isinstance(row["requested_rewrite"], dict):
            rw = row["requested_rewrite"]
            subject = rw["subject"].strip()
            prompt_template = rw["prompt"]
            prompt = prompt_template.format(subject) if "{}" in prompt_template else prompt_template
            target_true = (
                rw["target_true"]["str"].strip()
                if isinstance(rw["target_true"], dict)
                else str(rw["target_true"]).strip()
            )
            relation_id = rw.get("relation_id", "")
        else:
            subject = str(row["subject"]).strip()
            prompt = str(row["prompt"])
            target_true = str(row["target_true"]).strip()
            relation_id = str(row.get("relation_id", ""))

        if subject not in prompt:
            continue

        paraphrases = [p for p in row.get("paraphrase_prompts", []) if isinstance(p, str) and p.strip()]
        neighborhood = [p for p in row.get("neighborhood_prompts", []) if isinstance(p, str) and p.strip()]

        examples.append(
            FactExample(
                case_id=int(row.get("case_id", i)),
                subject=subject,
                prompt=prompt,
                target_true=target_true,
                relation_id=relation_id,
                paraphrase_prompts=paraphrases,
                neighborhood_prompts=neighborhood,
            )
        )

    return examples


@torch.no_grad()
def score_fact_recall(
    model,
    tokenizer,
    facts: Iterable[FactExample],
    device: torch.device,
    batch_size: int = 32,
    desc: str = "Scoring recall",
    show_progress: bool = False,
) -> dict[int, RecallStat]:
    """Evaluate greedy next-token recall and rank of `target_true` for each fact."""
    facts_list = list(facts)
    stats: dict[int, RecallStat] = {}

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    try:
        iterator = range(0, len(facts_list), batch_size)
        if show_progress:
            iterator = tqdm(iterator, desc=desc)
        for start in iterator:
            batch = facts_list[start : start + batch_size]
            prompts = [f.prompt for f in batch]
            enc = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
            logits = model(**enc, use_cache=False).logits[:, -1, :].float()
            probs = torch.softmax(logits, dim=-1)

            for idx, fact in enumerate(batch):
                tid = first_target_token_id(tokenizer, fact.target_true)
                row_logits = logits[idx]
                top_id = int(torch.argmax(row_logits).item())
                target_logit = row_logits[tid]
                rank = int((row_logits > target_logit).sum().item()) + 1
                prob = float(probs[idx, tid].item())
                stats[fact.case_id] = RecallStat(
                    case_id=fact.case_id,
                    recalled=(top_id == tid),
                    target_rank=rank,
                    target_prob=prob,
                    predicted_token=tokenizer.decode([top_id]),
                )
    finally:
        tokenizer.padding_side = orig_padding_side

    return stats


def load_regression_and_unseen_facts(
    all_cf: list[FactExample],
    n_edits: int,
    n_reg: int = 100,
    seed: int = 42,
    sibling_cache_dir: Path | None = None,
    model=None,
    tokenizer=None,
    device: torch.device | None = None,
) -> tuple[list[FactExample], list[FactExample]]:
    """Load disjoint regression facts and unseen CounterFact edit pool.

    Reuses `splits.json` and `recipient_recall.json` from `sibling_cache_dir` (e.g.,
    `../platos-weight-space/cache/qwen7b_llama3b`) when available for exact comparability;
    otherwise scores CounterFact recall on the provided model.
    """
    if sibling_cache_dir is not None:
        splits_path = sibling_cache_dir / "splits.json"
        recall_path = sibling_cache_dir / "recipient_recall.json"
        if splits_path.exists() and recall_path.exists():
            splits_raw = json.loads(splits_path.read_text())
            reg_facts = [FactExample(**x) for x in splits_raw["regression"]][:n_reg]
            exclude_ids = {f.case_id for f in reg_facts}

            raw_recall = json.loads(recall_path.read_text())
            stats = {int(k): RecallStat(**v) for k, v in raw_recall.items()}
            pool = [
                f
                for f in all_cf
                if f.case_id not in exclude_ids
                and f.case_id in stats
                and not stats[f.case_id].recalled
                and len(f.paraphrase_prompts) >= 2
            ]
            random.Random(seed).shuffle(pool)
            return reg_facts, pool[:n_edits]

    if model is None or tokenizer is None or device is None:
        raise ValueError(
            "Sibling cache not found; provide (model, tokenizer, device) to score CounterFact recall."
        )

    rng = random.Random(seed)
    shuffled = list(all_cf)
    rng.shuffle(shuffled)
    # Score enough facts to gather n_reg known + n_edits unseen facts.
    subset = shuffled[: min(len(shuffled), max(n_edits * 3 + n_reg * 4, 4000))]
    stats = score_fact_recall(model, tokenizer, subset, device, batch_size=32, show_progress=True)
    known = [f for f in subset if stats[f.case_id].recalled]
    unseen = [f for f in subset if not stats[f.case_id].recalled and len(f.paraphrase_prompts) >= 2]
    reg_facts = known[:n_reg]
    exclude_ids = {f.case_id for f in reg_facts}
    pool = [f for f in unseen if f.case_id not in exclude_ids]
    return reg_facts, pool[:n_edits]


def load_wikitext_chunks(
    tokenizer,
    split: str = "train",
    n_chunks: int = 128,
    seq_len: int = 128,
    dataset_name: str = "Salesforce/wikitext",
    dataset_config: str = "wikitext-2-raw-v1",
) -> list[torch.Tensor]:
    """Load non-empty WikiText-2 text chunks tokenized to at most `seq_len` tokens."""
    ds = load_dataset(dataset_name, dataset_config, split=split)
    chunks: list[torch.Tensor] = []
    for row in ds:
        text = row["text"].strip()
        if len(text) < 80:
            continue
        ids = tokenizer(text, return_tensors="pt", truncation=True, max_length=seq_len)["input_ids"]
        if ids.shape[1] >= 16:
            chunks.append(ids)
            if len(chunks) >= n_chunks:
                break
    return chunks


def load_arc_easy(n_questions: int = 200, seed: int = 42) -> list[ArcQuestion]:
    """Load `n_questions` multiple-choice items from ARC-Easy test split."""
    ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
    items: list[ArcQuestion] = []
    for row in ds:
        labels = row["choices"]["label"]
        texts = row["choices"]["text"]
        ans_key = row["answerKey"]
        if ans_key not in labels:
            continue
        items.append(
            ArcQuestion(
                question=row["question"],
                choices=list(texts),
                answer_idx=labels.index(ans_key),
            )
        )
    random.Random(seed).shuffle(items)
    return items[:n_questions]


def build_belief_revision_stream(
    all_cf: Sequence[FactExample],
    exclude_ids: set[int] | None = None,
    n_chains: int = 50,
    n_background: int = 500,
    seed: int = 42,
    tokenizer=None,
) -> tuple[list[BeliefRevisionChain], list[FactExample], list[RevisionStreamItem]]:
    """Construct `n_chains` 3-hop revision chains (A -> B -> C) interleaved in `n_background` facts.

    Each chain picks a single CounterFact entity/prompt and assigns 3 distinct targets [A, B, C]
    drawn from other facts sharing the same `relation_id` (excluding the original target_true
    and ensuring distinct first tokens when `tokenizer` is provided).
    """
    rng = random.Random(seed)
    excluded = set(exclude_ids or ())

    eligible = [f for f in all_cf if f.case_id not in excluded and f.relation_id]
    rng.shuffle(eligible)

    targets_by_rel: dict[str, list[str]] = defaultdict(list)
    seen_by_rel: dict[str, set[str]] = defaultdict(set)
    for f in eligible:
        t = f.target_true.strip()
        if t and t not in seen_by_rel[f.relation_id]:
            seen_by_rel[f.relation_id].add(t)
            targets_by_rel[f.relation_id].append(t)

    chains: list[BeliefRevisionChain] = []
    used_subjects: set[str] = set()
    used_case_ids: set[int] = set()

    for f in eligible:
        if len(chains) >= n_chains:
            break
        if f.subject in used_subjects or f.case_id in used_case_ids:
            continue
        rel_targets = [t for t in targets_by_rel[f.relation_id] if t != f.target_true]
        if len(rel_targets) < 3:
            continue

        rng.shuffle(rel_targets)
        chosen: list[str] = []
        chosen_tids: set[int] = set()
        orig_tid = first_target_token_id(tokenizer, f.target_true) if tokenizer is not None else None
        for cand in rel_targets:
            if tokenizer is not None:
                tid = first_target_token_id(tokenizer, cand)
                if tid == orig_tid or tid in chosen_tids:
                    continue
                chosen_tids.add(tid)
            chosen.append(cand)
            if len(chosen) == 3:
                break

        if len(chosen) < 3:
            continue

        chains.append(
            BeliefRevisionChain(
                chain_id=len(chains),
                case_id=f.case_id,
                subject=f.subject,
                prompt=f.prompt,
                relation_id=f.relation_id,
                targets=chosen,
                paraphrase_prompts=list(f.paraphrase_prompts),
            )
        )
        used_subjects.add(f.subject)
        used_case_ids.add(f.case_id)

    if len(chains) < n_chains:
        raise ValueError(f"Only built {len(chains)} revision chains; requested {n_chains}.")

    background: list[FactExample] = []
    for f in eligible:
        if len(background) >= n_background:
            break
        if f.case_id in used_case_ids or f.subject in used_subjects:
            continue
        background.append(f)
        used_case_ids.add(f.case_id)
        used_subjects.add(f.subject)

    if len(background) < n_background:
        raise ValueError(f"Only found {len(background)} background facts; requested {n_background}.")

    # Build interleaved stream preserving strict A -> B -> C ordering within every chain.
    total_len = len(background) + 3 * len(chains)
    slots = list(range(total_len))
    rng.shuffle(slots)

    stream: list[RevisionStreamItem | None] = [None] * total_len
    cursor = 0
    for chain in chains:
        pos_triple = sorted(slots[cursor : cursor + 3])
        cursor += 3
        for stage, pos in enumerate(pos_triple):
            stage_fact = FactExample(
                case_id=chain.case_id * 10 + stage,
                subject=chain.subject,
                prompt=chain.prompt,
                target_true=chain.targets[stage],
                relation_id=chain.relation_id,
                paraphrase_prompts=chain.paraphrase_prompts,
                neighborhood_prompts=[],
            )
            stream[pos] = RevisionStreamItem(
                fact=stage_fact,
                is_revision=True,
                chain_id=chain.chain_id,
                stage=stage,
            )

    bg_positions = sorted(slots[cursor:])
    for fact, pos in zip(background, bg_positions):
        stream[pos] = RevisionStreamItem(fact=fact, is_revision=False)

    final_stream = [item for item in stream if item is not None]
    return chains, background, final_stream
