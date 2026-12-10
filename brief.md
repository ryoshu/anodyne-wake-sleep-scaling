# Research Brief: Geometric Wake–Sleep Continual Learning & Belief Revision

**Working Title:** *Geometric Wake–Sleep: Subspace-Separated Continual Editing, Unlabeled Fluency Healing, and Belief Revision in LLMs*  
**Date:** December 2026  
**Hardware:** Local Apple M5 Pro (48 GB unified memory, PyTorch MPS, `< 20 GB` peak RAM)  
**Motivation:** Follow-up to *Functional Path Dependence in Large Language Models: Geometrically Constrained Continual Knowledge Editing* (`platos-weight-space`), where 1,000 sequential Online $C^{-1}$-LoRA edits retained **82% / 78%** of edits 1–50 (`Llama-3.2-3B` / `Gemma-2-2B`) and suffered **0.0% retention decay** under 50 steps of unlabeled WikiText-2 SFT—which simultaneously healed perplexity (`19.25 → 13.83` Llama; `123.04 → 17.67` Gemma).

---

## 1. Prior Art & Differentiation

- **Biologically inspired LLM Sleep (*Language Models Need Sleep*, Behrouz, Mirrokni, et al., Google Research; WSCL):** Splits lifecycle into active context + offline consolidation/dreaming by distilling into newly allocated sparse parameters (MoE/low-rank experts) using synthetic curricula. *Difference:* Our **Geometric Wake–Sleep** requires **zero architectural changes, zero replay buffer, and zero synthetic dreaming**—it exploits the natural eigenspace separation of clean-text activation covariance $C$ inside fixed dense MLP weights.
- **Lifelong Editing & Continual LoRA (AlphaEdit, Fang et al., ICLR 2025; RLSEdit, Wang et al., IJCAI 2026; VR-WhitenLoRA, Wang & Ma, `arXiv:2612.12461`):** Show that soft recursive least-squares and right-whitening scale much farther than hard null-space projections. *Difference:* We (1) directly benchmark **full published RLSEdit** (including its explicit anchor-mapping penalty) and **VR-WhitenLoRA** against Online $P_\beta$-LoRA, (2) test whether alternating online low-variance edits (**Wake**) with periodic 50-step unlabeled general-text SFT (**Sleep**) repeatedly resets fluency drift out to $B = 2{,}000\text{--}3{,}000$, and (3) solve conflicting belief revision via guarded **float64 Sherman–Morrison downdating**.
- **Conflicting Edits & Belief Revision (*Fundamental Problems with Model Editing*, Belief-R, MQuAKE-CF):** Show sequential editors shatter when later edits supersede earlier ones (`A → B → C`). *Difference:* Because online $C^{-1}$ explicitly locks prior keys into the inverse covariance, we test whether cosine-matched rank-1 downdating unlocks clean belief revision without hurting unrelated background edits.

---

## 2. Core Thesis & Falsifiable Claims

1. **Geometric Subspace Separation Enables Replay-Free Wake–Sleep:**
   - **Wake:** Online float64 Sherman–Morrison $P_\beta$-LoRA ($\beta \in \{0.75, 1.0\}$, 3% Frobenius norm cap) writes new facts predominantly into the **low-variance eigenspace** of clean-text covariance $C$.
   - **Sleep:** Periodic 50-step unlabeled general-text SFT (rank-8 LoRA on WikiText-2, ~15s on Apple Silicon) concentrates gradient energy in the **high-variance eigenspace** of $C$, repeatedly healing perplexity and unrelated regressions **without overwriting Wake edits**.
2. **Guarded Float64 Downdating Enables Belief Revision:**
   - Maintaining a lightweight key index $\{k_i\}$ and applying a guarded float64 Sherman–Morrison downdate (negative weight $-w$, requiring $1 - w k^\top P k > \epsilon$) when a new edit collides with a prior key ($\cos(k_{\text{new}}, k_i) > \tau$) unlocks clean `A → B → C` belief revision without breaking positive-definiteness.

---

## 3. Three-Part Kill-Test (`unsloth/Llama-3.2-3B`, layers 6–10 `mlp.down_proj`)

### Part 1 — Multi-Cycle Wake–Sleep Scaling (`B = 2,000`)
Compare across $B = 2{,}000$ sequential unseen CounterFact edits (with checkpoints every 250 edits):
1. `online_c_inv` (no sleep, float64 Sherman–Morrison `P_inv`)
2. `online_c_inv + sleep_every_500` (50-step unlabeled WikiText-2 rank-8 LoRA every 500 edits)
3. `online_c_inv + sleep_every_250`
4. **Full Published RLSEdit** (Wang et al., IJCAI 2026 — exact float64 Woodbury recursion with both weight-deviation and anchor-mapping penalties)
5. **VR-WhitenLoRA** (Wang & Ma, `arXiv:2612.12461` — sketched variance-restored right-whitening baseline)

- **Metrics (logged every 250 edits):** `Old50` (edits 1–50), `Mid50` (edits 975–1025), `New50` (latest 50), `Reg / 100` (disjoint CounterFact), `ARC-Easy` (200 MC questions), and `WT-PPL` (WikiText-2 validation perplexity, base `10.18`).
- **Numerical & Engineering Decisions:**
  - **CPU float64 `P_inv` + MPS float32 view:** Because Apple MPS lacks `float64`, each layer's $P_{\text{inv}}$ ($8192 \times 8192$, ~536 MB/layer, ~2.7 GB total for layers 6–10) is maintained in `float64` on CPU for exact Sherman–Morrison updates/downdates, and refreshed as a trace-normalized `float32` view on MPS for LoRA hooks.
  - **Sleep pass & `P_inv` interaction:** During Wake–Sleep cycles, merging the 50-step WikiText-2 Sleep delta $\Delta W_{\text{sleep}}$ leaves `P_inv` untouched (since $C$ already models clean WikiText-2 covariance), while logging key-drift diagnostics across Sleep cycles.
  - **Exact stored-key downdating (Part 3):** When a new edit key $k_{\text{new}}$ matches an active stored key $k_{\text{old}}$ with $\cos(k_{\text{new}}, k_{\text{old}}) > \tau$, we downdate the **exact stored** $k_{\text{old}}$ (the algebraic inverse of what was added to `P_inv`) with denominator guard $1 - w k_{\text{old}}^\top P k_{\text{old}} > 10^{-3}$ and mark $k_{\text{old}}$ inactive so it is never double-downdated across multi-hop `A → B → C` chains.
  - **Faithful published baselines:**
    - **RLSEdit (Wang et al., IJCAI 2026):** Minimizes $\sum_{i=1}^t \|W k_i - v_i\|_2^2 + \lambda^2 \|W - W_0\|_F^2 + \mu^2 \|(W - W_0) K_0\|_F^2$ via exact float64 Woodbury recursion initialized at $P_0 = (\lambda^2 I + \mu^2 C)^{-1}$, using 5-step per-edit target-value optimization $\delta_v$ at the last subject token.
    - **VR-WhitenLoRA (Wang & Ma, `arXiv:2612.12461`):** Maintains a rank-$k$ Frequent-Directions sketch $B \in \mathbb{R}^{k \times d_{\text{in}}}$ plus exact diagonal residual variance restoration $D_{\text{res}} = \operatorname{diag}(\max(d_{\text{total}} - \operatorname{diag}(B^\top B), 0) + \lambda)$, folding the associative right-whitener $\hat{\Sigma}^{-1/2}$ into LoRA $A$ in $\mathcal{O}(rkd_{\text{in}})$ FLOPs without materializing dense $d_{\text{in}} \times d_{\text{in}}$ matrices.
- **Kill-test gate:** At `B = 2,000`, Wake–Sleep keeps `WT-PPL < 15.0` and `Old50 ≥ 80%`, strictly improving fluency and regressions over no-sleep with `< 2%` retention decay across 4–8 Sleep cycles.

### Part 2 — Mechanistic Verification: Why Does Sleep Heal Without Erasing Wake?
- Directly measure the cosine/spectral overlap between:
  - Accumulated Wake weight deltas $\Delta W_{\text{wake}}$, and
  - Sleep SFT weight deltas $\Delta W_{\text{sleep}}$,
  projected onto the top vs. bottom eigenspaces of $C$.
- **Gate:** Sleep updates concentrate energy in the top eigenspace of $C$ while Wake updates concentrate in the bottom eigenspace, yielding near-orthogonal subspaces (`|<ΔW_wake, ΔW_sleep>|` small) and explaining the `~0%` decay mechanically.

### Part 3 — Belief Revision via Guarded Float64 Sherman–Morrison Downdating
- Construct **50 multi-hop revision chains** (`Entity → A → B → C`, 3 sequential conflicting targets per entity) interleaved randomly among **500 non-conflicting background edits**.
- Compare:
  1. `online_c_inv` (standard, no downdating)
  2. `online_c_inv + downdate` (cosine-matched key lookup $\tau \in \{0.85, 0.90\}$ + float64 rank-1 downdate with denominator guard $1 - w k^\top P k > 10^{-3}$)
  3. `RLSEdit` (full anchor-penalized baseline)
- **Kill-test gate:** `online_c_inv + downdate` achieves `≥ 90%` accuracy on latest revised beliefs (`C`), `< 5%` reversion to stale beliefs (`A`/`B`), and `≥ 80%` retention on non-conflicting background edits.

---

## 4. Follow-Up (If Kill-Test Passes)

1. **Cross-architecture replication:** Replicate Wake–Sleep (`B = 2,000`) and Belief Revision on `unsloth/gemma-2-2b`.
2. **Scale to `B = 3,000–5,000`** and test **ZsRE + ARC-Easy** shared-template continual QA under Wake–Sleep.
3. **Package `CovLoRALinear`** (~60-line clean PyTorch/HF drop-in supporting `beta`, float64 updates, `.downdate(k)`, and a one-command Wake–Sleep CLI).

---

## 5. Planned Repository Structure

```
wake-sleep-scaling/
├── brief.md                 # This research brief
├── pyproject.toml           # uv environment & dependencies
├── src/
│   ├── __init__.py
│   ├── data.py              # CounterFact, WikiText-2, ARC-Easy loading & A->B->C belief-revision chains
│   ├── covariance.py        # WikiText-2 covariance C, CPU float64 P_inv, SM update/guarded downdate, eigenspace diagnostics
│   ├── editors.py           # Online P_beta-LoRA, Sleep SFT runner, full RLSEdit, VR-WhitenLoRA
│   └── eval.py              # CounterFact Old/Mid/New recall, Reg/100, WT-PPL, ARC-Easy, belief-revision & subspace eval
├── scripts/
│   ├── run_wake_sleep.py    # Part 1 & 2: Multi-cycle Wake–Sleep (B = 2,000) + subspace overlap diagnostics
│   └── run_belief_rev.py    # Part 3: Guarded float64 Sherman–Morrison downdating (A -> B -> C)
├── tests/
│   └── test_core.py         # Synthetic math unit tests (float64 SM update/downdate, RLSEdit, VR-WhitenLoRA, subspace split)
├── results/                 # JSON logs
└── figures/                 # Sawtooth PPL healing curves & belief-revision plots
```
