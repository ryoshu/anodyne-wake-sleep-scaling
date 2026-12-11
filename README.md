# Geometric Wake–Sleep Scaling

**Geometric Wake–Sleep: Subspace Separation Enables Continual Knowledge Editing in Dense Language Models**

- **Preprint PDF:** [paper/main.pdf](paper/main.pdf) | **LaTeX source:** [paper/main.tex](paper/main.tex)
- **Research brief:** [brief.md](brief.md)

## Headline Results (`Llama-3.2-3B` & `Gemma-2-2B`, Layers 6–10 `mlp.down_proj`)

1. **Multi-Cycle Recoverability (`B = 2,000`, 8 Sleep cycles, `2.6%` wall-clock overhead):**
   - **`Llama-3.2-3B`:** `wake_sleep_250` holds WikiText-2 PPL at **`14.92`** (**4.57× lower** than no-sleep `68.11`, **32× lower** than VR-WhitenLoRA `481.09`, **3,578× lower** than RLSEdit `53,379`; base `11.27`), retains **`80.0%` Old50** (`88.0%` Mid50, `98.0%` New50; no observed net Sleep loss), cuts regressions **32%** (`25 → 17/100`), and preserves **+13.0 pts** on ARC-Easy (`64.0%` vs `51.0%`).
   - **`Gemma-2-2B`:** `wake_sleep_250` holds WikiText-2 PPL at **`16.62`** (**8.28× lower** than no-sleep `137.63`; base `13.76`), preserves **+9.0 pts** on ARC-Easy (`68.0%` vs `59.0%`), and improves Mid50 (`92.0%` vs `90.0%`).
2. **Causal Spectral Compatibility & Distribution-General Functional Compensation (`B = 1,000`):**
   - By $\mathbb{E}_{k \sim \mathcal{D}}[\|\Delta W k\|_2^2] = \operatorname{tr}(\Delta W C \Delta W^\top)$, Sleep induces **1,205×** (Llama) and **2,383×** (Gemma) more clean-text output perturbation per unit weight energy than Wake.
   - Forking an identical damaged `B = 1,000` checkpoint into matched-dimension (`25%`), matched-norm subspaces confirms that **high-variance Sleep** drives recovery (`13.88` WT2 / `21.03` C4 / `68.0%` ARC / KL `0.329`, $|\cos| = 0.00004$ vs `0.000154` random rank-8 null), whereas **low-variance Sleep** fails to recover ARC-Easy (`62.5%`) and overlaps Wake **250×** more strongly (`0.00997`).
   - **Cross-corpus C4 Sleep** (with $C_0$ on WikiText-2) cuts clean-text KL vs. the base model by **80%** (`0.822 → 0.165`) and restores ARC-Easy to **`70.0%`** (base `71.0%`), establishing distribution-general functional compensation.
3. **5×2 Baseline × Sleep Factorial (`B = 500`):**
   - Adding 2 Sleep cycles (`10s`) erases **`-8.0 pts`** on sketched VR-WhitenLoRA (`87.2% → 79.2%`, 27 facts forgotten; $R_C = 1.181$) while incurring **`0.0 pts`** net loss on Online $C^{-1}$-LoRA (`87.4% → 87.4%`, 2 forgotten / 3 rescued; $R_C = 0.041$).
4. **Entry-Layer Coordinated Constraint Revision (`A → B → C`, 50 chains + 500 BG) & Unified System:**
   - Matching collisions on the invariant entry layer (`layer 6`, $\tau = 0.90$) with guarded `float64` Sherman–Morrison downdating achieves **`78.0%`** Latest `C` (`+10` pts over no-downdate, `+20` pts over RLSEdit), **`0.0%`** stale `A/B` reversion, **`96.0%`** `C > max(A,B)`, and **`19.27`** WT2 PPL (`0` guard skips across 505 downdates).
   - Combining coordinated downdating with periodic Sleep (`Unified`, 3 cycles) restores WT2 PPL to **`11.36`** (within `0.09` of base `11.27`) with `90.2%` background retention and `2.0%` stale reversion.

## Quickstart

```bash
uv sync --extra dev
uv run pytest -v

# Part 1 & 2: Multi-cycle Wake-Sleep (B = 2,000) + subspace diagnostics
uv run python scripts/run_wake_sleep.py

# Part 3: Belief revision (A -> B -> C)
uv run python scripts/run_belief_rev.py

# Experiment A: Causal spectral ablation & cross-corpus C4 recovery (B = 1,000)
uv run python scripts/run_causal_ablation.py

# Experiment B & C: 5x2 Baseline x Sleep factorial (B = 500) + Unified system
uv run python scripts/run_factorial_and_unified.py

# Regenerate all 5 publication figures & compile paper
uv run python scripts/make_figures.py
tectonic paper/main.tex
```
