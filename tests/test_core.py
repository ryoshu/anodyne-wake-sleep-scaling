"""Synthetic math unit tests for float64 SM update/downdate, RLSEdit, VR-WhitenLoRA, and subspaces."""

from __future__ import annotations

import torch

from src.covariance import EigenspaceDiagnostics, Float64CovarianceState
from src.data import FactExample, build_belief_revision_stream
from src.editors import RLSEditLayerState, VRWhitenLayerState


def _make_spd_cov(d: int = 32, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(d * 4, d, generator=g, dtype=torch.float64)
    # Give steep spectrum mimicking LLM MLP activations
    scales = torch.logspace(1.5, -1.5, d, dtype=torch.float64)
    x = x * scales.unsqueeze(0)
    return ((x.T @ x) / (d * 4)).to(torch.float32)


def test_float64_sherman_morrison_update_and_exact_downdate():
    d = 48
    cov = _make_spd_cov(d, seed=1)
    state = Float64CovarianceState(cov, ridge_lambda=0.1, beta=1.0, track_keys=True)
    p0 = state.p_inv.clone()

    g = torch.Generator().manual_seed(2)
    keys = [torch.randn(d, generator=g, dtype=torch.float64) for _ in range(15)]
    w = 0.05

    for i, k in enumerate(keys):
        state.update(k, weight=w, key_id=i)

    # Check exactness against direct matrix inversion of (C + reg I + w sum k_i k_i^T)
    c64 = 0.5 * (cov.double() + cov.double().T)
    s_exact = c64 + state.reg * torch.eye(d, dtype=torch.float64)
    for k in keys:
        s_exact = s_exact + w * torch.outer(k, k)
    p_exact = torch.linalg.inv(s_exact)
    rel_err = float((state.p_inv - p_exact).norm().item() / p_exact.norm().item())
    assert rel_err < 1e-12

    # Downdate all keys via cosine matching (perturbed slightly to test cosine lookup)
    for k in keys:
        k_probe = k + 0.01 * torch.randn(d, generator=g, dtype=torch.float64)
        res = state.downdate_matching(k_probe, cos_threshold=0.85, guard_eps=1e-3)
        assert len(res.downdated_ids) >= 1
        assert len(res.skipped_guard_ids) == 0

    # After downdating every inserted key, P_inv must recover P_0 to machine precision
    recover_err = float((state.p_inv - p0).norm().item() / p0.norm().item())
    assert recover_err < 1e-11
    # All keys are now inactive, so a repeat downdate does nothing (no double-downdate!)
    repeat = state.downdate_matching(keys[0], cos_threshold=0.85, guard_eps=1e-3)
    assert repeat.downdated_ids == []


def test_downdate_denominator_guard_preserves_psd():
    d = 16
    cov = _make_spd_cov(d, seed=3)
    state = Float64CovarianceState(cov, ridge_lambda=0.1, beta=1.0, track_keys=True)
    k = torch.randn(d, dtype=torch.float64)
    state.update(k, weight=0.05)

    # Artificially inflate stored weight so 1 - w k^T P k <= 0 (would break PSD without guard)
    state.active_keys[0].weight = 1e6
    p_before = state.p_inv.clone()
    res = state.downdate_matching(k, cos_threshold=0.85, guard_eps=1e-3)
    assert len(res.skipped_guard_ids) == 1
    assert len(res.downdated_ids) == 0
    assert torch.allclose(state.p_inv, p_before)
    eigvals = torch.linalg.eigvalsh(state.p_inv)
    assert float(eigvals.min().item()) > 0.0


def test_rls_edit_matches_closed_form_normal_equations():
    d_in, d_out = 32, 24
    cov = _make_spd_cov(d_in, seed=4)
    rls = RLSEditLayerState(cov, weight_lambda=1.0, anchor_mu=5.0)

    g = torch.Generator().manual_seed(5)
    w0 = torch.randn(d_out, d_in, generator=g, dtype=torch.float64)
    w_curr = w0.clone()

    ks = [torch.randn(d_in, generator=g, dtype=torch.float64) for _ in range(10)]
    vs = [torch.randn(d_out, generator=g, dtype=torch.float64) for _ in range(10)]

    for k, v in zip(ks, vs):
        dv = v - (w_curr @ k)
        dw = rls.compute_update(k, dv).double()
        w_curr = w_curr + dw

    # Verify against global closed-form solution W* = T_t S_t^{-1}
    c64 = 0.5 * (cov.double() + cov.double().T)
    lam_sq = (1.0 ** 2) * float(torch.diag(c64).mean().item())
    mu_sq = 5.0 ** 2
    s_t = lam_sq * torch.eye(d_in, dtype=torch.float64) + mu_sq * c64
    t_t = w0 @ s_t
    for k, v in zip(ks, vs):
        s_t = s_t + torch.outer(k, k)
        t_t = t_t + torch.outer(v, k)
    w_star = t_t @ torch.linalg.inv(s_t)

    rel_err = float((w_curr - w_star).norm().item() / w_star.norm().item())
    assert rel_err < 1e-6  # float32 cast of dw limits to ~1e-7


def test_vr_whiten_associative_is_exact_right_whitener():
    d = 32
    cov = _make_spd_cov(d, seed=6)
    vr = VRWhitenLayerState(cov, sketch_rank=8, ridge_lambda=0.1)

    g = torch.Generator().manual_seed(7)
    for _ in range(5):
        vr.update(torch.randn(d, generator=g), weight=0.05)

    # Explicit Sigma_hat = diag(d_res) + B^T B
    sketch_diag = (vr.sketch_b * vr.sketch_b).sum(dim=0)
    d_res = (vr.d_total - sketch_diag).clamp_min(0.0) + vr.reg
    sigma_hat = torch.diag(d_res) + vr.sketch_b.T @ vr.sketch_b

    # Materialize W_R via associative operator on I and verify exact whitening: W_R Sigma_hat W_R^T == I
    w_r = vr.apply_right_whitening(torch.eye(d), normalize=False)
    gram = w_r @ sigma_hat @ w_r.T
    err = float((gram - torch.eye(d)).norm().item() / (d ** 0.5))
    assert err < 1e-5


def test_eigenspace_diagnostics_orthogonality():
    d = 40
    cov = _make_spd_cov(d, seed=8)
    diag = EigenspaceDiagnostics(cov, top_frac=0.10, bottom_frac=0.50)

    # Construct Wake delta purely in bottom eigenspace and Sleep delta purely in top eigenspace
    dw_wake = torch.randn(16, diag.k_bottom) @ diag.u_bottom.T
    dw_sleep = torch.randn(16, diag.k_top) @ diag.u_top.T
    cmp = diag.compare_wake_sleep(dw_wake, dw_sleep)

    assert cmp["wake_bottom50_energy"] > 0.999
    assert cmp["sleep_top10_energy"] > 0.999
    assert cmp["abs_cosine_full"] < 1e-5


def test_belief_revision_stream_ordering_and_disjointness():
    facts = [
        FactExample(
            case_id=i,
            subject=f"Entity_{i}",
            prompt=f"Entity_{i} is located in",
            target_true=f"City_{i}",
            relation_id=f"P{i % 3}",
            paraphrase_prompts=[f"Where is Entity_{i}?"],
            neighborhood_prompts=[],
        )
        for i in range(120)
    ]
    chains, bg, stream = build_belief_revision_stream(
        all_cf=facts, exclude_ids={0, 1}, n_chains=10, n_background=40, seed=42
    )
    assert len(chains) == 10
    assert len(bg) == 40
    assert len(stream) == 40 + 30

    # Verify strict A -> B -> C order for every chain and disjoint subjects from background
    chain_subjects = {c.subject for c in chains}
    bg_subjects = {b.subject for b in bg}
    assert chain_subjects.isdisjoint(bg_subjects)

    seen_stages: dict[int, list[int]] = {c.chain_id: [] for c in chains}
    for item in stream:
        if item.is_revision:
            assert item.chain_id is not None and item.stage is not None
            seen_stages[item.chain_id].append(item.stage)
    for stages in seen_stages.values():
        assert stages == [0, 1, 2]
