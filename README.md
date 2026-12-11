# Geometric Wake–Sleep Scaling

**Geometric Wake–Sleep: Subspace Separation Enables Continual Knowledge Editing in Dense Language Models**

- **Preprint PDF:** [paper/main.pdf](paper/main.pdf) | **LaTeX source:** [paper/main.tex](paper/main.tex)
- **Research brief:** [brief.md](brief.md)

## Headline Results (`Llama-3.2-3B` & `Gemma-2-2B`, Layers 6–10 `mlp.down_proj`)

1. **Multi-Cycle Recoverability (`B = 2,000`, 8 Sleep cycles, `2.6%` wall-clock overhead):**
   - **`Llama-3.2-3B` (3 independent seeds `42, 123, 777`):** `wake_sleep_250` achieves **`14.76 ± 0.46`** WT2 PPL (**4.22× lower** than no-sleep `62.31 ± 6.46`), **`30.00 ± 1.63`** OOD C4 PPL (**5.33× lower** than `159.91 ± 65.53`, 40× lower variance), **`88.8 ± 1.3%`** full 2,000-edit canonical recall (vs `87.9 ± 1.3%`), **`79.5 ± 2.8%`** stratified 200-fact clean paraphrase recall (vs `79.3 ± 2.0%`), **`18.7 ± 2.5`** regressions (`-20%`), and **`60.0 ± 6.1%`** ARC-Easy (`+6.7` pts vs `53.3 ± 2.6%`).
   - **`Gemma-2-2B`:** `wake_sleep_250` holds WikiText-2 PPL at **`16.62`** (**8.28× lower** than no-sleep `137.63`; base `13.76`), preserves **+9.0 pts** on ARC-Easy (`68.0%` vs `59.0%`), and improves Mid50 (`92.0%` vs `90.0%`).
2. **Causal Spectral Compatibility, Matched-Recovery Pareto & Perpendicular Compensation (`B = 1,000`):**
   - By $\mathbb{E}_{k \sim \mathcal{D}}[\|\Delta W k\|_2^2] = \operatorname{tr}(\Delta W C \Delta W^\top)$, Sleep induces **1,205×** (Llama) and **2,383×** (Gemma) more squared clean-text output perturbation per unit squared weight energy than Wake.
   - **Matched-recovery Pareto frontier (`WT2 ≈ 11.1`):** Forcing low-variance Sleep to match high-variance recovery requires **7.6× larger parameter displacement** (`||ΔW|| = 8.65` vs `1.14`) and destroys **2.6×–3.7× more edited facts** (`81.6%` vs `87.7%–89.1%`).
   - **Parallel vs. perpendicular decomposition:** $\Delta W_s^\parallel$ produces **0% recovery** (`WT2 24.90 → 24.90`), whereas $\Delta W_s^\perp$ reproduces **~100% of full recovery** on both WikiText-2 (`15.37`) and cross-corpus C4 (`13.44` WT2 / `16.50` C4 / KL `0.165`, `-79.9%`).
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
