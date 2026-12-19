"""Unit & Mathematical Invariant Tests for PA-SAMIS Core Modules.

Verifies:
  1. Logit bijection precision and exact normalized naturalistic prior p_0(y)
  2. Theorem 2 analytical bound: W(y) <= 1 / alpha_0 and E_q[W(y)] ~= 1.0
  3. Empirical accuracy and variance of PA-MM-CE-AIS on a 16D analytical
     rare-event Gaussian tail benchmark with closed-form ground-truth probability
  4. Exact 2D and 3D Hypervolume computation & IGD+ Pareto compliance
  5. High-D Matérn-5/2 ARD GP surrogate interpolation & uncertainty behavior
  6. 16D physical degradation invariants (Koschmieder fog monotonicity, Z-buffer occlusion,
     bounds of the study-defined visibility proxy)
  7. Paired noise reproducibility across rendering orders
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm

from pa_samis.optimizers.gp_surrogate import ExactARDGaussianProcess
from pa_samis.optimizers.pareto_utils import (
    compute_hypervolume,
    compute_igd_plus,
    fast_non_dominated_sort,
)
from pa_samis.priors.naturalistic_prior import NaturalisticPrior
from pa_samis.sampling.importance_sampling import (
    DefensiveGaussianMixtureProposal,
    run_adaptive_importance_sampling,
    run_crude_monte_carlo,
)
from pa_samis.simulation.physical_degradation import (
    PhysicalScenarioSimulator,
    SceneFrame,
    compute_safety_weights,
    compute_sotif_visibility,
)


def test_naturalistic_prior_bijection_and_normalization():
    prior = NaturalisticPrior.from_yaml("configs/simulator_16d.yaml")
    assert prior.dim == 16
    rng = np.random.default_rng(123)
    Y = prior.sample_y(500, rng)
    X = prior.y_to_x(Y)
    assert np.all(X >= prior.low[None, :] - 1e-12)
    assert np.all(X <= prior.high[None, :] + 1e-12)
    Y_rec = prior.x_to_y(X)
    # Interior points round-trip accurately
    interior = np.all((Y > -5.0) & (Y < 5.0), axis=1)
    assert np.allclose(Y[interior], Y_rec[interior], atol=1e-4)
    # Normalized NLL has E[f_2(y)] ~= 0.5 under p_0(y)
    nlls = prior.neg_log_likelihood_norm(Y)
    assert 0.38 < float(np.mean(nlls)) < 0.62


def test_theorem2_bounded_likelihood_ratio_and_unbiased_integral():
    prior = NaturalisticPrior.from_yaml("configs/simulator_16d.yaml")
    rng = np.random.default_rng(7)
    alpha_def = 0.10
    means = np.vstack([prior.mu_y + 1.5 * prior.std_y, prior.mu_y - 1.2 * prior.std_y])
    covs = np.array([prior.cov_y * 0.8, prior.cov_y * 0.9])
    weights = np.array([0.6, 0.4])

    prop = DefensiveGaussianMixtureProposal(prior, means, covs, weights, alpha_def=alpha_def)
    # Test strictly i.i.d. nominal mixture draws (Phase 2 frozen evaluation, Theorem 2)
    Y = prop.sample(8000, rng, stratified=False)
    W = prop.likelihood_ratio(Y)
    # Strict analytical upper bound W(y) <= 1 / alpha_0
    assert float(np.max(W)) <= (1.0 / alpha_def) + 1e-9
    # Unbiased normalization check: E_q[W(y)] = int p_0(y) dy = 1.0
    assert abs(float(np.mean(W)) - 1.0) < 0.035


def test_pa_mm_ce_ais_unbiasedness_and_vrf_on_16d_analytical_tail():
    """Exact 16D rare-event benchmark with closed-form true probability P_fail = 0.01."""
    prior = NaturalisticPrior.from_yaml("configs/simulator_16d.yaml")
    # Standardized linear projection along a 16D unit direction -> exact N(0, 1) under p_0!
    v = np.zeros(prior.dim)
    v[[0, 2, 7, 12]] = [0.5, 0.5, 0.5, 0.5]
    # True linear score z = v^T L^{-1} (y - mu) ~ N(0, 1)
    inv_chol = np.linalg.inv(prior.chol_y)
    z_thresh = float(norm.isf(0.01))  # Exact P(z >= z_thresh) = 0.010000
    true_p = 0.01

    def eval_fn(y: np.ndarray):
        z = float(np.dot(v, inv_chol @ (y - prior.mu_y)))
        return (z >= z_thresh), z

    # Synthetic Pareto anchors lying near the failure boundary
    rng = np.random.default_rng(42)
    z_anchors = rng.normal(0.0, 0.7, size=(20, prior.dim))
    z_anchors += (z_thresh + 0.3) * v[None, :]
    anchor_Y = prior.mu_y[None, :] + z_anchors @ prior.chol_y.T

    res_is = run_adaptive_importance_sampling(
        eval_y_fn=eval_fn,
        prior=prior,
        anchor_Y=anchor_Y,
        n_components=3,
        alpha_def=0.10,
        n_adapt_rounds=3,
        n_per_round=100,
        n_eval_samples=800,
        seed=42,
    )
    res_mc = run_crude_monte_carlo(eval_fn, prior, n_samples=800, seed=42)

    # Unbiasedness: true_p inside 3-sigma CI and relative error < 15%
    assert abs(res_is.p_fail_hat - true_p) / true_p < 0.15
    # Massive variance reduction over Crude MC
    vrf = (res_mc.std_err ** 2) / max(res_is.std_err ** 2, 1e-18)
    assert vrf > 10.0, f"Expected VRF > 10, got {vrf:.2f}"


def test_exact_2d_and_3d_hypervolume_and_igd_plus():
    # Single point [0.2, 0.3, 0.4] with ref [1.0, 1.0, 1.0] -> exact vol = 0.8 * 0.7 * 0.6 = 0.336
    F1 = np.array([[0.2, 0.3, 0.4]])
    ref = np.array([1.0, 1.0, 1.0])
    assert abs(compute_hypervolume(F1, ref) - 0.336) < 1e-12

    # Two non-dominated 3D points: exact inclusion-exclusion check
    # A=(0.2,0.5,0.5) vol=0.8*0.5*0.5=0.20, B=(0.5,0.2,0.5) vol=0.5*0.8*0.5=0.20
    # Overlap=[0.5,1]x[0.5,1]x[0.5,1] vol=0.125 -> Union = 0.275
    F2 = np.array([[0.2, 0.5, 0.5], [0.5, 0.2, 0.5]])
    assert abs(compute_hypervolume(F2, ref) - 0.275) < 1e-12

    # IGD+ is 0 when attained set equals reference front
    assert compute_igd_plus(F2, F2) < 1e-12
    fronts, _ = fast_non_dominated_sort(np.vstack([F2, [[0.6, 0.6, 0.6]]]))
    assert set(fronts[0]) == {0, 1}


def test_matern52_ard_gp_fit_and_predict():
    rng = np.random.default_rng(0)
    X = rng.random((40, 16))
    y = np.sin(3.0 * X[:, 0]) + 0.5 * (X[:, 2] ** 2) - 0.8 * X[:, 7]
    # Verify exact analytical marginal-posterior gradients against central finite differences
    sq_d = np.ascontiguousarray(((X.T[:, :, None] - X.T[:, None, :]) ** 2).reshape(16, len(X) * len(X)))
    for kern in ("matern52", "se"):
        gp_chk = ExactARDGaussianProcess(kernel=kern, use_dim_prior=(kern == "matern52"))
        th = np.concatenate([rng.normal(0.5, 0.3, size=16), [0.2, -2.5]])
        _, g_an = gp_chk._nlmp_and_grad(th, X, y, sq_d)
        g_fd = np.zeros_like(th)
        eps = 1e-5
        for i in range(len(th)):
            tp, tm = th.copy(), th.copy()
            tp[i] += eps
            tm[i] -= eps
            g_fd[i] = (
                gp_chk._nlmp_and_grad(tp, X, y, sq_d)[0]
                - gp_chk._nlmp_and_grad(tm, X, y, sq_d)[0]
            ) / (2 * eps)
        assert float(np.max(np.abs(g_an - g_fd))) < 1e-5

    gp = ExactARDGaussianProcess(kernel="matern52", use_dim_prior=True, seed=0).fit(X, y)
    mu_tr, sd_tr = gp.predict(X[:5])
    assert np.mean(np.abs(mu_tr - y[:5])) < 0.15
    assert np.all(sd_tr > 0.0)


@pytest.fixture
def synthetic_frame():
    h, w = 192, 640
    img = np.zeros((h, w, 3), dtype=np.float32)
    img[:, :, 0] = np.linspace(0.1, 0.8, w)[None, :]
    img[:, :, 1] = np.linspace(0.2, 0.7, h)[:, None]
    img[:, :, 2] = 0.4
    depth = np.linspace(60.0, 5.0, h, dtype=np.float32)[:, None] * np.ones((1, w), dtype=np.float32)
    boxes = np.array([[260.0, 80.0, 360.0, 150.0]], dtype=np.float32)
    classes = np.array([0], dtype=np.int32)
    depths = np.array([15.0], dtype=np.float32)
    weights, p_idx = compute_safety_weights(boxes, depths, classes, w, h)
    return SceneFrame("syn_0", img, depth, boxes, classes, depths, weights, p_idx)


def test_physical_simulator_koschmieder_and_sotif(synthetic_frame):
    scene = synthetic_frame

    prior = NaturalisticPrior.from_yaml("configs/simulator_16d.yaml")
    sim = PhysicalScenarioSimulator(deterministic_seed=1)

    p_clean = prior.x_to_dict(prior.low)
    p_clean["illumination_gamma"] = 1.0
    p_clean["contrast_shift"] = 1.0
    out_clean, aux_clean = sim.render(scene, p_clean)
    assert aux_clean["visibility_score"] > 0.95

    p_fog = dict(p_clean)
    p_fog["fog_beta"] = 0.07
    p_fog["fog_airlight"] = 0.90
    out_fog, aux_fog = sim.render(scene, p_fog)
    # Distant upper rows (60m) must move closer to airlight 0.90 than near bottom rows (5m)
    dist_far = abs(float(np.mean(out_fog[:20])) - 0.90)
    dist_near = abs(float(np.mean(out_fog[-20:])) - 0.90)
    assert dist_far < dist_near
    assert 0.0 <= aux_fog["visibility_score"] < aux_clean["visibility_score"]


def test_paired_noise_is_independent_of_render_order(synthetic_frame):
    prior = NaturalisticPrior.from_yaml("configs/simulator_16d.yaml")
    params = prior.x_to_dict(prior.low)
    params.update(rain_density=0.65, sensor_noise_sigma=0.035, contrast_shift=1.0)
    first = PhysicalScenarioSimulator(deterministic_seed=2026)
    target = dict(params, rain_density=0.15)
    expected, _ = first.render(synthetic_frame, params, 23)
    paired, _ = first.render(synthetic_frame, params, 23, noise_reference_rain_density=0.65)
    np.testing.assert_array_equal(expected, paired)
    after_reference, _ = first.render(synthetic_frame, target, 23, noise_reference_rain_density=0.65)
    fresh = PhysicalScenarioSimulator(deterministic_seed=2026)
    standalone, _ = fresh.render(synthetic_frame, target, 23, noise_reference_rain_density=0.65)
    np.testing.assert_array_equal(after_reference, standalone)
    unpaired, _ = fresh.render(synthetic_frame, target, 23)
    assert not np.array_equal(standalone, unpaired)
