"""WikiText-2 key covariance, CPU float64 P_inv, guarded SM downdating, and eigenspace diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch
from datasets import load_dataset
from tqdm import tqdm

# Single shared CPU float32 staging buffer (reused in-place across layers to avoid
# allocating 536 MB float64 + 268 MB float32 temporaries on every Sherman-Morrison step).
_CPU_STAGING_F32: dict[tuple[int, int], torch.Tensor] = {}


@torch.no_grad()
def compute_or_load_key_covariance(
    model,
    tokenizer,
    layers: Sequence[int],
    device: torch.device,
    cache_dir: Path,
    fallback_cache_dir: Path | None = None,
    n_tokens: int = 10_000,
    seq_len: int = 256,
    dataset_name: str = "Salesforce/wikitext",
    dataset_config: str = "wikitext-2-raw-v1",
) -> dict[int, torch.Tensor]:
    """Compute or load empirical uncentered covariance C = E[k k^T] of MLP down_proj inputs."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached_paths = {l: cache_dir / f"cov_layer_{l}.pt" for l in layers}

    if all(p.exists() for p in cached_paths.values()):
        return {l: torch.load(p, map_location="cpu", weights_only=True) for l, p in cached_paths.items()}

    if fallback_cache_dir is not None:
        fb_paths = {l: fallback_cache_dir / f"cov_layer_{l}.pt" for l in layers}
        if all(p.exists() for p in fb_paths.values()):
            return {l: torch.load(p, map_location="cpu", weights_only=True) for l, p in fb_paths.items()}

    ds = load_dataset(dataset_name, dataset_config, split="train")
    texts = [row["text"] for row in ds if row["text"].strip()]

    d_ff = model.model.layers[layers[0]].mlp.down_proj.in_features
    acc: dict[int, torch.Tensor] = {l: torch.zeros((d_ff, d_ff), dtype=torch.float64) for l in layers}
    total_tokens = 0
    handles = []

    def make_cov_hook(layer_idx: int):
        def hook(_module, inp, _output):
            k = inp[0].detach().float().reshape(-1, d_ff).cpu().to(torch.float64)
            acc[layer_idx].addmm_(k.T, k)

        return hook

    for l in layers:
        handles.append(model.model.layers[l].mlp.down_proj.register_forward_hook(make_cov_hook(l)))

    try:
        pbar = tqdm(total=n_tokens, desc="Computing MLP key covariance")
        for text in texts:
            if total_tokens >= n_tokens:
                break
            enc = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=seq_len,
                add_special_tokens=True,
            ).to(device)
            n_tok = int(enc["input_ids"].shape[1])
            if n_tok < 8:
                continue
            model(**enc, use_cache=False)
            total_tokens += n_tok
            pbar.update(n_tok)
        pbar.close()
    finally:
        for h in handles:
            h.remove()

    covs: dict[int, torch.Tensor] = {}
    for l in layers:
        cov = (acc[l] / max(total_tokens, 1)).to(torch.float32)
        torch.save(cov, cached_paths[l])
        covs[l] = cov
    return covs


@dataclass
class ActiveKey:
    """Stored key record for exact guarded Sherman-Morrison downdating."""

    key_id: int
    vector: torch.Tensor       # (d_in,) float64 CPU — exact vector added to P_inv
    unit_vector: torch.Tensor  # (d_in,) float64 CPU — L2-normalized for cosine matching
    weight: float
    active: bool = True
    meta: str = ""


@dataclass
class DowndateResult:
    matched_ids: list[int]
    downdated_ids: list[int]
    skipped_guard_ids: list[int]
    max_cos: float
    min_denom: float | None


class Float64CovarianceState:
    """CPU float64 inverse-covariance operator P_beta with exact SM updates & guarded downdates.

    Maintains `p_inv` in float64 on CPU (avoiding MPS float64 absence and float32 cancellation
    drift on 8192x8192 matrices) and lazily serves a trace-normalized float32 view on `device`.
    """

    def __init__(
        self,
        cov: torch.Tensor,
        ridge_lambda: float = 1e-1,
        beta: float = 1.0,
        track_keys: bool = False,
        p_inv_init: torch.Tensor | None = None,
    ) -> None:
        self.d_in = int(cov.shape[0])
        self.ridge_lambda = float(ridge_lambda)
        self.beta = float(beta)
        self.track_keys = bool(track_keys)

        c64 = cov.detach().cpu().to(torch.float64)
        c64 = 0.5 * (c64 + c64.T)
        mean_diag = float(torch.diag(c64).mean().item())
        self.reg = self.ridge_lambda * max(mean_diag, 1e-6)

        if p_inv_init is not None:
            self.p_inv = p_inv_init.detach().cpu().to(torch.float64).clone()
        else:
            mat = c64 + self.reg * torch.eye(self.d_in, dtype=torch.float64)
            if abs(self.beta - 1.0) < 1e-9:
                self.p_inv = torch.linalg.inv(mat)
            else:
                evals, evecs = torch.linalg.eigh(mat)
                self.p_inv = (evecs * evals.clamp_min(1e-12).pow(-self.beta).unsqueeze(0)) @ evecs.T
            # Symmetrize initial operator.
            self.p_inv = 0.5 * (self.p_inv + self.p_inv.T)

        self.active_keys: list[ActiveKey] = []
        self._next_key_id = 0
        self._cached_device: torch.device | None = None
        self._cached_op: torch.Tensor | None = None
        self._dirty = True
        self.n_updates = 0
        self.n_downdates = 0
        self.n_guard_skips = 0

    @torch.no_grad()
    def device_op(self, device: torch.device) -> torch.Tensor:
        """Return trace-normalized float32 operator on `device` using zero-churn in-place copies."""
        if self._dirty or self._cached_op is None or self._cached_device != device:
            scale = max(float(torch.diag(self.p_inv).mean().item()), 1e-12)
            shape = (self.d_in, self.d_in)
            staging = _CPU_STAGING_F32.get(shape)
            if staging is None:
                staging = torch.empty(shape, dtype=torch.float32, device="cpu")
                _CPU_STAGING_F32[shape] = staging
            # Copy float64 -> float32 in-place on CPU and normalize in-place (zero new allocations)
            staging.copy_(self.p_inv)
            staging.mul_(1.0 / scale)

            if self._cached_op is None or self._cached_device != device:
                self._cached_op = torch.empty(shape, dtype=torch.float32, device=device)
                self._cached_device = device
            self._cached_op.copy_(staging)
            self._dirty = False
        return self._cached_op

    def release(self) -> None:
        """Explicitly drop large CPU/MPS buffers to prevent peak memory overlap between methods."""
        self._cached_op = None
        self._cached_device = None
        self.active_keys.clear()
        self.p_inv = torch.empty(0, dtype=torch.float64)

    @torch.no_grad()
    def update(
        self,
        k: torch.Tensor,
        weight: float = 0.05,
        key_id: int | None = None,
        meta: str = "",
    ) -> float:
        """Apply exact float64 Sherman-Morrison rank-1 update: (P^{-1} + w k k^T)^{-1}."""
        k64 = k.detach().cpu().to(torch.float64).reshape(-1)
        u = self.p_inv @ k64
        denom = 1.0 + weight * float(torch.dot(k64, u).item())
        if denom > 1e-12:
            self.p_inv.addr_(u, u, alpha=-(weight / denom))
            self._dirty = True
            self.n_updates += 1
            if self.track_keys:
                kid = self._next_key_id if key_id is None else key_id
                self._next_key_id = max(self._next_key_id, kid + 1)
                norm = float(k64.norm().item())
                unit = k64 / max(norm, 1e-12)
                self.active_keys.append(
                    ActiveKey(key_id=kid, vector=k64.clone(), unit_vector=unit, weight=float(weight), active=True, meta=meta)
                )
        return denom

    @torch.no_grad()
    def find_matching_key_ids(
        self,
        k_new: torch.Tensor,
        cos_threshold: float = 0.90,
    ) -> tuple[list[int], float]:
        """Return active `key_id`s whose cosine similarity to `k_new` exceeds `cos_threshold`."""
        active = [ak for ak in self.active_keys if ak.active]
        if not active:
            return [], 0.0

        k64 = k_new.detach().cpu().to(torch.float64).reshape(-1)
        k_unit = k64 / max(float(k64.norm().item()), 1e-12)
        bank = torch.stack([ak.unit_vector for ak in active], dim=0)
        cosines = bank @ k_unit
        max_cos = float(cosines.max().item())

        matched = [
            (float(cosines[i].item()), active[i].key_id)
            for i in range(len(active))
            if float(cosines[i].item()) > cos_threshold
        ]
        matched.sort(key=lambda pair: pair[0], reverse=True)
        return [kid for _, kid in matched], max_cos

    @torch.no_grad()
    def downdate_by_ids(
        self,
        key_ids: Sequence[int],
        guard_eps: float = 1e-6,
        max_cos: float = 1.0,
        damping_alpha: float = 1.0,
    ) -> DowndateResult:
        """Apply guarded float64 SM downdates for explicit active `key_id`s (coordinated across layers).

        When `damping_alpha < 1.0`, removes `alpha * w` and retains residual `(1 - alpha) * w` in
        the active key registry so repeated revisions remain algebraically exact.
        """
        id_set = set(key_ids)
        by_id = {ak.key_id: ak for ak in self.active_keys if ak.active and ak.key_id in id_set}

        matched_ids: list[int] = []
        downdated_ids: list[int] = []
        skipped_guard_ids: list[int] = []
        min_denom: float | None = None
        alpha = float(damping_alpha)

        for kid in key_ids:
            ak = by_id.get(kid)
            if ak is None:
                continue
            matched_ids.append(ak.key_id)
            dw = alpha * ak.weight
            u = self.p_inv @ ak.vector
            denom = 1.0 - dw * float(torch.dot(ak.vector, u).item())
            min_denom = denom if min_denom is None else min(min_denom, denom)
            if denom > guard_eps:
                self.p_inv.addr_(u, u, alpha=(dw / denom))
                rem = ak.weight - dw
                if rem <= 1e-9 or alpha >= 1.0 - 1e-9:
                    ak.weight = 0.0
                    ak.active = False
                else:
                    ak.weight = rem
                self._dirty = True
                self.n_downdates += 1
                downdated_ids.append(ak.key_id)
            else:
                self.n_guard_skips += 1
                skipped_guard_ids.append(ak.key_id)

        return DowndateResult(
            matched_ids=matched_ids,
            downdated_ids=downdated_ids,
            skipped_guard_ids=skipped_guard_ids,
            max_cos=max_cos,
            min_denom=min_denom,
        )

    @torch.no_grad()
    def downdate_matching(
        self,
        k_new: torch.Tensor,
        cos_threshold: float = 0.85,
        guard_eps: float = 1e-6,
    ) -> DowndateResult:
        """Find active keys with cos(k_new, k_old) > cos_threshold and apply guarded SM downdates.

        Downdates the exact stored `k_old` vector (algebraic inverse of the prior update) and
        marks it inactive so multi-hop A -> B -> C chains never double-downdate a key.
        """
        matched_ids, max_cos = self.find_matching_key_ids(k_new, cos_threshold=cos_threshold)
        if not matched_ids:
            return DowndateResult([], [], [], max_cos, None)
        return self.downdate_by_ids(matched_ids, guard_eps=guard_eps, max_cos=max_cos)


class EigenspaceDiagnostics:
    """Projects Wake and Sleep weight deltas onto top vs. bottom eigenspaces of covariance C."""

    def __init__(self, cov: torch.Tensor, top_frac: float = 0.10, bottom_frac: float = 0.50) -> None:
        c32 = 0.5 * (cov.float().cpu() + cov.float().cpu().T)
        evals, evecs = torch.linalg.eigh(c32)  # ascending order
        self.d_in = int(c32.shape[0])
        self.evals = evals
        self.evecs = evecs  # columns are eigenvectors

        self.k_top = max(1, int(round(self.d_in * top_frac)))
        self.k_bottom = max(1, int(round(self.d_in * bottom_frac)))
        self.k_half = self.d_in // 2

        self.u_top = evecs[:, -self.k_top :]          # (d_in, k_top)
        self.u_bottom = evecs[:, : self.k_bottom]     # (d_in, k_bottom)
        self.u_top50 = evecs[:, -self.k_half :]       # (d_in, d_in // 2)
        self.u_bot50 = evecs[:, : self.k_half]        # (d_in, d_in // 2)

    @torch.no_grad()
    def energy_profile(self, dw: torch.Tensor) -> dict[str, float]:
        """Compute fraction of ||dw||_F^2 lying in top/bottom eigenspaces of C."""
        w = dw.detach().float().cpu()
        total_sq = float((w * w).sum().item())
        if total_sq <= 1e-18:
            return {
                "frob_norm": 0.0,
                "top10_energy": 0.0,
                "bottom50_energy": 0.0,
                "top50_energy": 0.0,
                "c_weighted_ratio": 0.0,
            }
        top10_sq = float(((w @ self.u_top) ** 2).sum().item())
        bot50_sq = float(((w @ self.u_bot50) ** 2).sum().item())
        top50_sq = float(((w @ self.u_top50) ** 2).sum().item())

        # Rayleigh-like C-weighted energy ratio: tr(dw C dw^T) / (||dw||_F^2 * mean(evals))
        proj_all = w @ self.evecs  # (d_out, d_in)
        c_energy = float(((proj_all ** 2) * self.evals.clamp_min(0.0).unsqueeze(0)).sum().item())
        mean_eval = max(float(self.evals.clamp_min(0.0).mean().item()), 1e-12)

        return {
            "frob_norm": total_sq ** 0.5,
            "top10_energy": top10_sq / total_sq,
            "bottom50_energy": bot50_sq / total_sq,
            "top50_energy": top50_sq / total_sq,
            "c_weighted_ratio": c_energy / (total_sq * mean_eval),
        }

    @torch.no_grad()
    def compare_wake_sleep(self, dw_wake: torch.Tensor, dw_sleep: torch.Tensor) -> dict[str, float]:
        """Measure Frobenius cosine overlap and spectral energy separation between Wake and Sleep."""
        ww = dw_wake.detach().float().cpu()
        ws = dw_sleep.detach().float().cpu()
        nw = float(ww.norm().item())
        ns = float(ws.norm().item())
        cos_full = float((ww * ws).sum().item()) / max(nw * ns, 1e-12)

        # Row-space / subspace cosine in top-10% and bottom-50% eigenspaces
        ww_top, ws_top = ww @ self.u_top, ws @ self.u_top
        cos_top10 = float((ww_top * ws_top).sum().item()) / max(float(ww_top.norm().item() * ws_top.norm().item()), 1e-12)
        ww_bot, ws_bot = ww @ self.u_bot50, ws @ self.u_bot50
        cos_bot50 = float((ww_bot * ws_bot).sum().item()) / max(float(ww_bot.norm().item() * ws_bot.norm().item()), 1e-12)

        wake_prof = self.energy_profile(ww)
        sleep_prof = self.energy_profile(ws)
        return {
            "abs_cosine_full": abs(cos_full),
            "cosine_full": cos_full,
            "abs_cosine_top10": abs(cos_top10),
            "abs_cosine_bottom50": abs(cos_bot50),
            "wake_top10_energy": wake_prof["top10_energy"],
            "wake_bottom50_energy": wake_prof["bottom50_energy"],
            "wake_c_weighted_ratio": wake_prof["c_weighted_ratio"],
            "sleep_top10_energy": sleep_prof["top10_energy"],
            "sleep_bottom50_energy": sleep_prof["bottom50_energy"],
            "sleep_c_weighted_ratio": sleep_prof["c_weighted_ratio"],
        }
