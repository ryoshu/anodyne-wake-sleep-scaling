# Geometric Wake–Sleep Scaling

Investigating replay-free **Wake–Sleep continual learning** and **belief revision** via subspace separation in LLMs:

1. **Multi-Cycle Wake–Sleep (`B = 2,000`):** Alternating online float64 Sherman–Morrison $P_\beta$-LoRA edits (**Wake**) with periodic 50-step unlabeled WikiText-2 SFT (**Sleep**), benchmarked directly against full published **RLSEdit** (IJCAI 2026) and **VR-WhitenLoRA** (`arXiv:2612.12461`).
2. **Mechanistic Subspace Separation:** Measuring top- vs. bottom-eigenspace overlap between Wake and Sleep updates to explain zero-decay fluency healing.
3. **Belief Revision (`A → B → C`):** Guarded float64 Sherman–Morrison downdating for conflicting sequential edits.

See [brief.md](brief.md) for prior-art positioning, hypotheses, and kill-test gates.
