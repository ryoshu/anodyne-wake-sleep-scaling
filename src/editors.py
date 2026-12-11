"""Continual editors: Online P_beta-LoRA (Wake), WikiText-2 SFT (Sleep), RLSEdit, VR-WhitenLoRA."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn.functional as F

from src.covariance import DowndateResult, Float64CovarianceState
from src.data import FactExample, find_last_subject_token_idx, first_target_token_id


@torch.no_grad()
def apply_weight_deltas(
    model,
    deltas: dict[int, torch.Tensor],
    max_norm_ratio: float | None = 0.03,
) -> dict[int, torch.Tensor]:
    """Add per-layer delta matrices in-place to `mlp.down_proj.weight` with optional Frobenius cap."""
    applied: dict[int, torch.Tensor] = {}
    for l, dw in deltas.items():
        w = model.model.layers[l].mlp.down_proj.weight
        dw_cast = dw.to(device=w.device, dtype=torch.float32)
        if max_norm_ratio is not None:
            w_norm = float(w.float().norm().item())
            dw_norm = float(dw_cast.norm().item())
            cap = max_norm_ratio * w_norm
            if dw_norm > cap and dw_norm > 0:
                dw_cast = dw_cast * (cap / dw_norm)
        dw_final = dw_cast.to(dtype=w.dtype)
        w.add_(dw_final)
        applied[l] = dw_final.detach().cpu()
    return applied


@torch.no_grad()
def revert_weight_deltas(model, deltas: dict[int, torch.Tensor]) -> None:
    """Subtract per-layer delta matrices in-place to restore previous weights."""
    for l, dw in deltas.items():
        w = model.model.layers[l].mlp.down_proj.weight
        w.sub_(dw.to(device=w.device, dtype=w.dtype))


@torch.no_grad()
def extract_fact_keys(
    model,
    tokenizer,
    fact: FactExample,
    layers: Sequence[int],
    device: torch.device,
) -> dict[int, torch.Tensor]:
    """Extract `mlp.down_proj` input activation at the last subject token for `fact`."""
    pos = find_last_subject_token_idx(tokenizer, fact.prompt, fact.subject)
    keys: dict[int, torch.Tensor] = {}
    handles = []

    for l in layers:
        def make_h(layer_idx: int):
            def h(_m, inp, _o):
                x = inp[0]
                idx = min(pos, x.shape[1] - 1)
                keys[layer_idx] = x[0, idx, :].detach().float().cpu()
            return h

        handles.append(model.model.layers[l].mlp.down_proj.register_forward_hook(make_h(l)))

    try:
        enc = tokenizer(fact.prompt, return_tensors="pt", add_special_tokens=True).to(device)
        model(**enc, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return keys


@dataclass
class WakeStepInfo:
    deltas: dict[int, torch.Tensor]
    keys: dict[int, torch.Tensor]
    downdate_results: dict[int, DowndateResult]
    edit_id: int | None = None


def train_wake_lora_step(
    model,
    tokenizer,
    fact: FactExample,
    layers: Sequence[int],
    device: torch.device,
    cov_states: dict[int, Float64CovarianceState] | None,
    steps: int = 5,
    lr: float = 5e-3,
    sm_weight: float = 0.05,
    max_norm_ratio: float | None = 0.03,
    online_update: bool = True,
    downdate_cos_threshold: float | None = None,
    downdate_guard_eps: float = 1e-6,
    coordinated_entry_layer: bool = False,
    collision_steps: int | None = None,
    rank1_bank: dict[int, dict[int, tuple[torch.Tensor, torch.Tensor]]] | None = None,
    edit_id: int | None = None,
    fact_seed: int | None = None,
) -> WakeStepInfo:
    """Run one Wake edit using Online P_beta-LoRA with optional guarded SM downdating.

    When `downdate_cos_threshold` is set:
      - If `coordinated_entry_layer=True`, detects collisions on `layers[0]` (whose input key is
        invariant to edits in `layers[0:]`) and downdates the matched `edit_id`s across *all* layers.
      - If `rank1_bank` is also provided, subtracts the stored compact rank-1 weight factors
        `b_old @ a_eff_old` for every downdated `edit_id` prior to writing the new belief.
    """
    if fact_seed is not None:
        torch.manual_seed(fact_seed)

    downdate_results: dict[int, DowndateResult] = {}
    captured_k: dict[int, torch.Tensor] = {}

    if cov_states is not None and downdate_cos_threshold is not None:
        captured_k = extract_fact_keys(model, tokenizer, fact, layers, device)
        if coordinated_entry_layer:
            entry_l = layers[0]
            matched_ids, max_cos = cov_states[entry_l].find_matching_key_ids(
                captured_k[entry_l], cos_threshold=downdate_cos_threshold
            )
            for l in layers:
                if matched_ids:
                    downdate_results[l] = cov_states[l].downdate_by_ids(
                        matched_ids, guard_eps=downdate_guard_eps, max_cos=max_cos
                    )
                else:
                    downdate_results[l] = DowndateResult([], [], [], max_cos, None)

            # Optional exact rank-1 weight unwrite for downdated stale edits
            if rank1_bank is not None and matched_ids:
                with torch.no_grad():
                    for kid in matched_ids:
                        factors = rank1_bank.pop(kid, None)
                        if factors is None:
                            continue
                        for l, (b_fp16, a_fp16) in factors.items():
                            w = model.model.layers[l].mlp.down_proj.weight
                            dw_old = (b_fp16.float() @ a_fp16.float()).to(device=w.device, dtype=w.dtype)
                            w.sub_(dw_old)
                # Re-extract clean keys after unwriting stale deltas so the new key reflects clean weights
                captured_k = extract_fact_keys(model, tokenizer, fact, layers, device)
        else:
            for l in layers:
                downdate_results[l] = cov_states[l].downdate_matching(
                    captured_k[l],
                    cos_threshold=downdate_cos_threshold,
                    guard_eps=downdate_guard_eps,
                )

    tid = first_target_token_id(tokenizer, fact.target_true)
    pos = find_last_subject_token_idx(tokenizer, fact.prompt, fact.subject)
    lora_a: dict[int, torch.nn.Parameter] = {}
    lora_b: dict[int, torch.nn.Parameter] = {}
    op_mats: dict[int, torch.Tensor] | None = (
        {l: cov_states[l].device_op(device) for l in layers} if cov_states is not None else None
    )
    handles = []

    for l in layers:
        w = model.model.layers[l].mlp.down_proj.weight
        d_out, d_in = w.shape
        a = torch.nn.Parameter(torch.randn(1, d_in, device=device, dtype=torch.float32) * 0.01)
        b = torch.nn.Parameter(torch.zeros(d_out, 1, device=device, dtype=torch.float32))
        lora_a[l], lora_b[l] = a, b
        mat = op_mats[l] if op_mats is not None else None

        def make_hook(layer_idx: int, pa, pb, pm):
            def h(_m, inp, out):
                x = inp[0].float()
                if layer_idx not in captured_k and x.shape[1] > pos:
                    captured_k[layer_idx] = x[0, pos, :].detach().cpu()
                a_eff = (pa @ pm) if pm is not None else pa
                delta = (x @ a_eff.T) @ pb.T
                return out + delta.to(out.dtype)
            return h

        handles.append(model.model.layers[l].mlp.down_proj.register_forward_hook(make_hook(l, a, b, mat)))

    opt = torch.optim.Adam(list(lora_a.values()) + list(lora_b.values()), lr=lr)
    target = torch.tensor([tid], device=device, dtype=torch.long)
    enc = tokenizer(fact.prompt, return_tensors="pt", add_special_tokens=True).to(device)

    has_collision = any(len(dr.downdated_ids) > 0 for dr in downdate_results.values())
    n_steps = collision_steps if (collision_steps is not None and has_collision) else steps

    try:
        for _ in range(n_steps):
            opt.zero_grad(set_to_none=True)
            logits = model(**enc, use_cache=False).logits[:, -1, :].float()
            F.cross_entropy(logits, target).backward()
            opt.step()
    finally:
        for h in handles:
            h.remove()

    raw_deltas: dict[int, torch.Tensor] = {}
    rank1_factors: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    with torch.no_grad():
        for l in layers:
            a_eff = (lora_a[l].detach() @ op_mats[l]) if op_mats is not None else lora_a[l].detach()
            b_vec = lora_b[l].detach()
            dw = (b_vec @ a_eff).cpu()
            # Apply norm cap consistently to stored rank-1 factors as well
            scale = 1.0
            if max_norm_ratio is not None:
                w_norm = float(model.model.layers[l].mlp.down_proj.weight.float().norm().item())
                dw_norm = float(dw.norm().item())
                cap = max_norm_ratio * w_norm
                if dw_norm > cap and dw_norm > 0:
                    scale = cap / dw_norm
            raw_deltas[l] = dw * scale
            if rank1_bank is not None:
                rank1_factors[l] = (
                    (b_vec.cpu() * scale).to(torch.float16),
                    a_eff.cpu().to(torch.float16),
                )

    applied = apply_weight_deltas(model, raw_deltas, max_norm_ratio=None)

    if cov_states is not None and online_update:
        for l in layers:
            if l in captured_k:
                cov_states[l].update(
                    captured_k[l], weight=sm_weight, key_id=edit_id, meta=f"case:{fact.case_id}"
                )
    if rank1_bank is not None and edit_id is not None:
        rank1_bank[edit_id] = rank1_factors

    return WakeStepInfo(deltas=applied, keys=captured_k, downdate_results=downdate_results, edit_id=edit_id)


def run_sleep_sft(
    model,
    sft_chunks: Sequence[torch.Tensor],
    layers: Sequence[int],
    device: torch.device,
    steps: int = 50,
    rank: int = 8,
    lr: float = 2e-4,
    chunk_offset: int = 0,
    seed: int | None = None,
) -> dict[int, torch.Tensor]:
    """Run unlabeled WikiText-2 rank-8 LoRA Sleep consolidation on `mlp.down_proj`.

    Merges the Sleep LoRA update directly into `mlp.down_proj.weight` (leaving `P_inv` untouched)
    and returns the exact per-layer applied delta for mechanistic subspace diagnostics.
    """
    if seed is not None:
        torch.manual_seed(seed)

    lora_a: dict[int, torch.nn.Parameter] = {}
    lora_b: dict[int, torch.nn.Parameter] = {}
    handles = []

    for l in layers:
        w = model.model.layers[l].mlp.down_proj.weight
        d_out, d_in = w.shape
        a = torch.nn.Parameter(torch.randn(rank, d_in, device=device, dtype=torch.float32) * 0.01)
        b = torch.nn.Parameter(torch.zeros(d_out, rank, device=device, dtype=torch.float32))
        lora_a[l], lora_b[l] = a, b

        def make_hook(pa, pb):
            def h(_m, inp, out):
                x = inp[0].float()
                delta = (x @ pa.T) @ pb.T
                return out + delta.to(out.dtype)
            return h

        handles.append(model.model.layers[l].mlp.down_proj.register_forward_hook(make_hook(a, b)))

    opt = torch.optim.AdamW(list(lora_a.values()) + list(lora_b.values()), lr=lr)
    try:
        n_chunks = len(sft_chunks)
        for s in range(steps):
            opt.zero_grad()
            inp = sft_chunks[(chunk_offset + s) % n_chunks].to(device)
            loss = model(input_ids=inp, labels=inp, use_cache=False).loss
            loss.backward()
            opt.step()
    finally:
        for h in handles:
            h.remove()

    raw_deltas: dict[int, torch.Tensor] = {}
    with torch.no_grad():
        for l in layers:
            raw_deltas[l] = (lora_b[l].detach() @ lora_a[l].detach()).cpu()

    return apply_weight_deltas(model, raw_deltas, max_norm_ratio=None)


# ---------------------------------------------------------------------------
# Baseline 1: Full Published RLSEdit (Wang et al., IJCAI 2026)
# ---------------------------------------------------------------------------


class RLSEditLayerState:
    """Exact CPU float64 Woodbury recursion for RLSEdit (Wang et al., IJCAI 2026).

    Minimizes:
        sum_{i=1}^t ||W k_i - v_i||_2^2 + lambda^2 ||W - W_0||_F^2 + mu^2 ||(W - W_0) K_0||_F^2
    where K_0 K_0^T = C (WikiText-2 empirical key covariance).

    Normal matrix: S_t = lambda^2 I + mu^2 C + sum_{i=1}^t k_i k_i^T,  P_t = S_t^{-1}.
    Update given (k_t, delta_v_t = v_t - W_{t-1} k_t):
        u_t = P_{t-1} k_t
        g_t = u_t / (1 + k_t^T u_t)
        P_t = P_{t-1} - g_t u_t^T
        Delta W_t = delta_v_t g_t^T
    """

    def __init__(
        self,
        cov: torch.Tensor,
        weight_lambda: float = 1.0,
        anchor_mu: float = 10.0,
    ) -> None:
        self.d_in = int(cov.shape[0])
        self.weight_lambda = float(weight_lambda)
        self.anchor_mu = float(anchor_mu)

        c64 = cov.detach().cpu().to(torch.float64)
        c64 = 0.5 * (c64 + c64.T)
        mean_diag = max(float(torch.diag(c64).mean().item()), 1e-6)
        # Scale lambda^2 relative to mean_diag so regularization is well-conditioned across architectures.
        lam_sq = (self.weight_lambda ** 2) * mean_diag
        mu_sq = self.anchor_mu ** 2
        s0 = lam_sq * torch.eye(self.d_in, dtype=torch.float64) + mu_sq * c64
        p0 = torch.linalg.inv(s0)
        self.p_inv = 0.5 * (p0 + p0.T)
        self.n_updates = 0

    def release(self) -> None:
        self.p_inv = torch.empty(0, dtype=torch.float64)

    @torch.no_grad()
    def compute_update(self, k: torch.Tensor, delta_v: torch.Tensor) -> torch.Tensor:
        """Apply exact float64 Woodbury step and return Delta W_t = delta_v @ g_t^T (float32 CPU)."""
        k64 = k.detach().cpu().to(torch.float64).reshape(-1)
        dv64 = delta_v.detach().cpu().to(torch.float64).reshape(-1)

        u = self.p_inv @ k64
        denom = 1.0 + float(torch.dot(k64, u).item())
        g = u / max(denom, 1e-12)
        self.p_inv.addr_(g, u, alpha=-1.0)
        self.n_updates += 1
        return torch.outer(dv64, g).to(torch.float32)


def apply_rls_edit_step(
    model,
    tokenizer,
    fact: FactExample,
    layers: Sequence[int],
    device: torch.device,
    rls_states: dict[int, RLSEditLayerState],
    steps: int = 5,
    lr: float = 5e-2,
    max_norm_ratio: float | None = 0.03,
) -> dict[int, torch.Tensor]:
    """Run one published RLSEdit step: 5-step target-value optimization + exact float64 Woodbury write."""
    tid = first_target_token_id(tokenizer, fact.target_true)
    pos = find_last_subject_token_idx(tokenizer, fact.prompt, fact.subject)

    delta_vs: dict[int, torch.nn.Parameter] = {}
    captured_k: dict[int, torch.Tensor] = {}
    handles = []

    for l in layers:
        d_out = model.model.layers[l].mlp.down_proj.out_features
        dv = torch.nn.Parameter(torch.zeros(d_out, device=device, dtype=torch.float32))
        delta_vs[l] = dv

        def make_hook(layer_idx: int, param_dv):
            def h(_m, inp, out):
                x = inp[0]
                idx = min(pos, x.shape[1] - 1)
                if layer_idx not in captured_k:
                    captured_k[layer_idx] = x[0, idx, :].detach().float().cpu()
                out_mod = out.clone()
                out_mod[0, idx, :] = out_mod[0, idx, :] + param_dv.to(out.dtype)
                return out_mod
            return h

        handles.append(model.model.layers[l].mlp.down_proj.register_forward_hook(make_hook(l, dv)))

    opt = torch.optim.Adam(list(delta_vs.values()), lr=lr)
    target = torch.tensor([tid], device=device, dtype=torch.long)
    enc = tokenizer(fact.prompt, return_tensors="pt", add_special_tokens=True).to(device)

    try:
        for _ in range(steps):
            opt.zero_grad()
            logits = model(**enc, use_cache=False).logits[:, -1, :].float()
            F.cross_entropy(logits, target).backward()
            opt.step()
    finally:
        for h in handles:
            h.remove()

    raw_deltas: dict[int, torch.Tensor] = {}
    with torch.no_grad():
        for l in layers:
            # Note: target_v - W_{t-1} k_t = delta_vs[l]; RLS normal equations use exact g_t = P_t k_t.
            raw_deltas[l] = rls_states[l].compute_update(captured_k[l], delta_vs[l].detach())

    return apply_weight_deltas(model, raw_deltas, max_norm_ratio=max_norm_ratio)


# ---------------------------------------------------------------------------
# Baseline 2: VR-WhitenLoRA (Wang & Ma, arXiv:2612.12461)
# ---------------------------------------------------------------------------


class VRWhitenLayerState:
    """Sketched Variance-Restored Associative Right-Whitening (Wang & Ma, arXiv:2612.12461).

    Maintains:
      - A rank-k Frequent-Directions sketch B in R^{k x d_in} (float32 CPU)
      - Exact cumulative coordinate second-moment diagonal d_total in R^{d_in}
    Restores uncaptured outlier coordinate variance:
        d_res = max(d_total - diag(B^T B), 0) + lambda
        Sigma_hat = diag(d_res) + B^T B
    and applies Sigma_hat^{-1/2} associatively to LoRA A in O(r k d_in) FLOPs via thin SVD of
    M = B diag(d_res)^{-1/2} = U diag(s) V^T:
        A Sigma_hat^{-1/2} = A_d - (A_d V) diag(1 - (1 + s^2)^{-1/2}) V^T,  A_d = A diag(d_res)^{-1/2}.
    """

    def __init__(
        self,
        cov: torch.Tensor,
        sketch_rank: int = 64,
        ridge_lambda: float = 1e-1,
        precomputed_eigh: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> None:
        self.d_in = int(cov.shape[0])
        self.sketch_rank = min(int(sketch_rank), self.d_in)
        c32 = 0.5 * (cov.float().cpu() + cov.float().cpu().T)
        self.d_total = torch.diag(c32).clamp_min(0.0).clone()
        mean_diag = max(float(self.d_total.mean().item()), 1e-6)
        self.reg = float(ridge_lambda) * mean_diag

        # Initialize FD sketch from top-k eigenspace of C.
        if precomputed_eigh is not None:
            evals, evecs = precomputed_eigh
        else:
            evals, evecs = torch.linalg.eigh(c32)
        top_vals = evals[-self.sketch_rank :].clamp_min(0.0)
        top_vecs = evecs[:, -self.sketch_rank :]  # (d_in, k)
        self.sketch_b = (top_vals.sqrt().unsqueeze(1) * top_vecs.T).contiguous()  # (k, d_in)

        self._dirty = True
        self._cached_device: torch.device | None = None
        self._inv_sqrt_d: torch.Tensor | None = None
        self._v_mat: torch.Tensor | None = None
        self._coeff: torch.Tensor | None = None
        self._scale: float = 1.0

    def release(self) -> None:
        self._inv_sqrt_d = None
        self._v_mat = None
        self._coeff = None
        self.sketch_b = torch.empty(0, dtype=torch.float32)

    @torch.no_grad()
    def update(self, k: torch.Tensor, weight: float = 0.05) -> None:
        """Frequent-Directions rank-1 sketch update + exact diagonal variance accumulation."""
        kv = k.detach().float().cpu().reshape(-1)
        scaled = kv * (weight ** 0.5)
        self.d_total.add_(scaled * scaled)

        # Append row and shrink via Frequent Directions (Ghashami et al.).
        aug = torch.cat([self.sketch_b, scaled.unsqueeze(0)], dim=0)  # (k+1, d_in)
        _, s, vh = torch.linalg.svd(aug, full_matrices=False)
        delta = float((s[-1] ** 2).item()) if s.numel() > self.sketch_rank else 0.0
        s_shrunk = (s[: self.sketch_rank] ** 2 - delta).clamp_min(0.0).sqrt()
        self.sketch_b = (s_shrunk.unsqueeze(1) * vh[: self.sketch_rank, :]).contiguous()
        self._dirty = True

    @torch.no_grad()
    def _ensure_factors(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        if self._dirty or self._cached_device != device or self._inv_sqrt_d is None:
            sketch_diag = (self.sketch_b * self.sketch_b).sum(dim=0)
            d_res = (self.d_total - sketch_diag).clamp_min(0.0) + self.reg
            inv_sqrt_d = d_res.rsqrt()  # (d_in,)

            # M = B D_res^{-1/2} in R^{k x d_in}
            m_mat = self.sketch_b * inv_sqrt_d.unsqueeze(0)
            _, s, vh = torch.linalg.svd(m_mat, full_matrices=False)  # vh: (k, d_in)
            v_mat = vh.T.contiguous()  # (d_in, k)
            coeff = 1.0 - (1.0 + s * s).rsqrt()  # (k,)

            # Normalize by RMS column norm of W_R = (I + M^T M)^{-1/2} D_res^{-1/2}
            # so Adam step sizes stay matched to dense P_beta operators:
            # tr(W_R^T W_R) = sum_i d_res_i^{-1} (1 - sum_j (s_j^2 / (1 + s_j^2)) V_{ij}^2)
            inv_d = inv_sqrt_d * inv_sqrt_d
            inv_corr = (s * s) / (1.0 + s * s)
            tr_wr = float((inv_d * (1.0 - (v_mat * v_mat) @ inv_corr)).sum().item())
            rms_scale = max((tr_wr / self.d_in) ** 0.5, 1e-8)

            self._inv_sqrt_d = inv_sqrt_d.to(device)
            self._v_mat = v_mat.to(device)
            self._coeff = coeff.to(device)
            self._scale = 1.0 / rms_scale
            self._cached_device = device
            self._dirty = False

        assert self._inv_sqrt_d is not None and self._v_mat is not None and self._coeff is not None
        return self._inv_sqrt_d, self._v_mat, self._coeff, self._scale

    def apply_right_whitening(self, a: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        """Compute A @ W_R in O(r k d_in) where W_R = (I + M^T M)^{-1/2} D_res^{-1/2} satisfies W_R Sigma_hat W_R^T = I."""
        inv_sqrt_d, v_mat, coeff, scale = self._ensure_factors(a.device)
        proj = (a @ v_mat) * coeff.unsqueeze(0)              # (r, k)
        a_rot = a - proj @ v_mat.T                           # (r, d_in) = A (I + M^T M)^{-1/2}
        out = a_rot * inv_sqrt_d.unsqueeze(0)                # (r, d_in) = A W_R
        return out * scale if normalize else out


def train_vr_whiten_lora_step(
    model,
    tokenizer,
    fact: FactExample,
    layers: Sequence[int],
    device: torch.device,
    vr_states: dict[int, VRWhitenLayerState],
    steps: int = 5,
    lr: float = 5e-3,
    sm_weight: float = 0.05,
    max_norm_ratio: float | None = 0.03,
    fact_seed: int | None = None,
) -> dict[int, torch.Tensor]:
    """Run one continual edit using VR-WhitenLoRA (associative sketched variance-restored whitening)."""
    if fact_seed is not None:
        torch.manual_seed(fact_seed)

    tid = first_target_token_id(tokenizer, fact.target_true)
    pos = find_last_subject_token_idx(tokenizer, fact.prompt, fact.subject)
    lora_a: dict[int, torch.nn.Parameter] = {}
    lora_b: dict[int, torch.nn.Parameter] = {}
    captured_k: dict[int, torch.Tensor] = {}
    handles = []

    for l in layers:
        w = model.model.layers[l].mlp.down_proj.weight
        d_out, d_in = w.shape
        a = torch.nn.Parameter(torch.randn(1, d_in, device=device, dtype=torch.float32) * 0.01)
        b = torch.nn.Parameter(torch.zeros(d_out, 1, device=device, dtype=torch.float32))
        lora_a[l], lora_b[l] = a, b
        vr = vr_states[l]

        def make_hook(layer_idx: int, pa, pb, vr_state: VRWhitenLayerState):
            def h(_m, inp, out):
                x = inp[0].float()
                if layer_idx not in captured_k and x.shape[1] > pos:
                    captured_k[layer_idx] = x[0, pos, :].detach().cpu()
                a_eff = vr_state.apply_right_whitening(pa)
                delta = (x @ a_eff.T) @ pb.T
                return out + delta.to(out.dtype)
            return h

        handles.append(model.model.layers[l].mlp.down_proj.register_forward_hook(make_hook(l, a, b, vr)))

    opt = torch.optim.Adam(list(lora_a.values()) + list(lora_b.values()), lr=lr)
    target = torch.tensor([tid], device=device, dtype=torch.long)
    enc = tokenizer(fact.prompt, return_tensors="pt", add_special_tokens=True).to(device)

    has_collision = any(len(dr.downdated_ids) > 0 for dr in downdate_results.values())
    n_steps = collision_steps if (collision_steps is not None and has_collision) else steps

    try:
        for _ in range(n_steps):
            opt.zero_grad(set_to_none=True)
            logits = model(**enc, use_cache=False).logits[:, -1, :].float()
            F.cross_entropy(logits, target).backward()
            opt.step()
    finally:
        for h in handles:
            h.remove()

    raw_deltas: dict[int, torch.Tensor] = {}
    with torch.no_grad():
        for l in layers:
            a_eff = vr_states[l].apply_right_whitening(lora_a[l].detach())
            raw_deltas[l] = (lora_b[l].detach() @ a_eff).cpu()

    applied = apply_weight_deltas(model, raw_deltas, max_norm_ratio=max_norm_ratio)

    for l in layers:
        if l in captured_k:
            vr_states[l].update(captured_k[l], weight=sm_weight)

    return applied
