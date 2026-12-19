"""Stage 2. Cluster-anchored defensive importance sampling.

The mixture can start from the Stage 1 failure-cluster bank or from the prior.
Adaptation uses a damped, projected version of weighted EM (Theorem 3). The
frozen estimator uses fresh independent mixture draws. With alpha_0 > 0 the
weights satisfy p_0(y) / q_def(y) <= 1 / alpha_0 (Theorem 2). Experiment 4
also evaluates the mixture without this defensive component.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.special import logsumexp
from sklearn.cluster import KMeans

from pa_samis.priors.naturalistic_prior import NaturalisticPrior


@dataclass
class RiskEstimationResult:
    method: str
    seed: int
    p_fail_hat: float              # Unbiased point estimate of P_fail
    std_err: float                 # Standard error sqrt(Var_hat(P_fail_hat))
    ci_low: float                  # 95% asymptotic normal CI lower bound
    ci_high: float                 # 95% asymptotic normal CI upper bound
    rhw: float                     # Relative Half-Width: 1.96 * std_err / p_fail_hat
    ess_all: float                 # Kish ESS across all evaluation samples
    ess_fail: float                # Kish ESS among failure samples
    max_weight: float              # Largest observed weight, bounded by 1/alpha_0 when alpha_0 > 0
    raw_failure_rate: float        # Empirical failure hit rate under proposal q
    n_adapt_evals: int             # Samples used in adaptation phase
    n_eval_samples: int            # Independent samples in frozen evaluation phase
    total_evals: int               # Total black-box evaluations
    running_n: List[int] = field(default_factory=list)
    running_est: List[float] = field(default_factory=list)
    running_se: List[float] = field(default_factory=list)
    running_rhw: List[float] = field(default_factory=list)
    eval_y: Optional[np.ndarray] = None
    eval_indicators: Optional[np.ndarray] = None
    eval_weights: Optional[np.ndarray] = None


class DefensiveGaussianMixtureProposal:
    """Exact normalized defensive Gaussian mixture in unconstrained logit space R^d:

        q_def(y) = alpha_0 * p_0(y) + (1 - alpha_0) * sum_{m=1}^M w_m N(y | mu_m, Sigma_m)
    """

    def __init__(
        self,
        prior: NaturalisticPrior,
        means: np.ndarray,
        covs: np.ndarray,
        weights: np.ndarray,
        alpha_def: float = 0.10,
    ) -> None:
        self.prior = prior
        self.dim = prior.dim
        self.alpha_def = float(np.clip(alpha_def, 0.0, 0.99))
        self.means = np.atleast_2d(np.asarray(means, dtype=np.float64))
        self.n_comp = len(self.means)
        self.covs = np.asarray(covs, dtype=np.float64)
        w = np.maximum(np.asarray(weights, dtype=np.float64), 1e-6)
        self.weights = w / np.sum(w)

        # Precompute Cholesky factors & inverses for exact fast sampling & log-PDF
        self.chols: List[np.ndarray] = []
        self.inv_covs: List[np.ndarray] = []
        self.logdets: List[float] = []
        for m in range(self.n_comp):
            c = 0.5 * (self.covs[m] + self.covs[m].T)
            eig_min = float(np.min(np.linalg.eigvalsh(c)))
            if eig_min < 1e-4:
                c = c + np.eye(self.dim) * (1e-4 - eig_min)
            self.covs[m] = c
            self.chols.append(np.linalg.cholesky(c))
            self.inv_covs.append(np.linalg.inv(c))
            _, ld = np.linalg.slogdet(c)
            self.logdets.append(float(ld))

    def sample(self, n: int, rng: np.random.Generator, stratified: bool = True) -> np.ndarray:
        """Use rounded strata for adaptation or independent mixture draws for evaluation.

        With rounded counts, the effective mixture can differ from its nominal
        weights. Use stratified=False for the ordinary frozen IS average and SE.
        """
        out = np.empty((n, self.dim), dtype=np.float64)
        if not stratified:
            u = rng.random(n)
            from_prior = u < self.alpha_def
            n_prior = int(np.sum(from_prior))
            if n_prior > 0:
                out[from_prior] = self.prior.sample_y(n_prior, rng)
            n_mix = n - n_prior
            if n_mix > 0:
                comp_ids = rng.choice(self.n_comp, size=n_mix, p=self.weights)
                mix_samples = np.empty((n_mix, self.dim), dtype=np.float64)
                for m in range(self.n_comp):
                    mask = comp_ids == m
                    cnt = int(np.sum(mask))
                    if cnt > 0:
                        eps = rng.standard_normal((cnt, self.dim))
                        mix_samples[mask] = self.means[m][None, :] + eps @ self.chols[m].T
                out[~from_prior] = mix_samples
            return out

        # Deterministic stratified counts summing exactly to n
        probs = np.concatenate([[self.alpha_def], (1.0 - self.alpha_def) * self.weights])
        probs = probs / np.sum(probs)
        raw = probs * n
        counts = np.floor(raw).astype(int)
        rem = n - int(np.sum(counts))
        if rem > 0:
            order = np.argsort(-(raw - counts))
            for idx in order[:rem]:
                counts[idx] += 1

        ptr = 0
        if counts[0] > 0:
            out[ptr : ptr + counts[0]] = self.prior.sample_y(counts[0], rng)
            ptr += counts[0]
        for m in range(self.n_comp):
            cnt = int(counts[m + 1])
            if cnt > 0:
                eps = rng.standard_normal((cnt, self.dim))
                out[ptr : ptr + cnt] = self.means[m][None, :] + eps @ self.chols[m].T
                ptr += cnt
        # Shuffle the rows. This does not make a fixed allocation i.i.d.
        perm = rng.permutation(n)
        return out[perm]

    def component_log_pdfs(self, Y: np.ndarray) -> np.ndarray:
        """Return (N, M) matrix of log N(y_i | mu_m, Sigma_m)."""
        Y_arr = np.atleast_2d(np.asarray(Y, dtype=np.float64))
        n = len(Y_arr)
        out = np.empty((n, self.n_comp), dtype=np.float64)
        const = -0.5 * self.dim * np.log(2.0 * np.pi)
        for m in range(self.n_comp):
            diff = Y_arr - self.means[m][None, :]
            maha = np.einsum("ni,ij,nj->n", diff, self.inv_covs[m], diff)
            out[:, m] = const - 0.5 * self.logdets[m] - 0.5 * maha
        return out

    def log_pdf(self, Y: np.ndarray) -> np.ndarray:
        """Exact normalized log q_def(y) via numerically stable log-sum-exp."""
        Y_arr = np.atleast_2d(np.asarray(Y, dtype=np.float64))
        comp_lpdf = self.component_log_pdfs(Y_arr)  # (N, M)
        mix_terms = comp_lpdf + np.log(self.weights)[None, :]
        log_gmm = logsumexp(mix_terms, axis=1)

        if self.alpha_def <= 0.0:
            return log_gmm
        log_p0 = np.atleast_1d(self.prior.log_pdf_y(Y_arr))
        stack = np.vstack(
            [np.log(self.alpha_def) + log_p0, np.log(1.0 - self.alpha_def) + log_gmm]
        )
        return logsumexp(stack, axis=0)

    def likelihood_ratio(self, Y: np.ndarray) -> np.ndarray:
        """Compute p_0(y) / q_def(y), bounded by 1/alpha_0 for positive alpha_0."""
        log_p0 = np.atleast_1d(self.prior.log_pdf_y(Y))
        log_q = self.log_pdf(Y)
        log_w = log_p0 - log_q
        if self.alpha_def > 0.0:
            # Limit roundoff at the analytical bound in Theorem 2.
            log_w = np.minimum(log_w, -np.log(self.alpha_def) + 1e-12)
        return np.exp(log_w)


def _summarize_frozen_is(
    method: str,
    seed: int,
    Y: np.ndarray,
    indicators: np.ndarray,
    weights: np.ndarray,
    n_adapt: int,
    stride: int = 20,
) -> RiskEstimationResult:
    """Compute the frozen-sample estimate, uncertainty and running trajectories."""
    n = len(indicators)
    ind = np.asarray(indicators, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    z = ind * w

    est = float(np.mean(z))
    var_hat = float(np.var(z, ddof=1) / max(n, 1)) if n > 1 else 0.0
    se = float(np.sqrt(max(var_hat, 0.0)))
    ci_low = max(0.0, est - 1.96 * se)
    ci_high = min(1.0, est + 1.96 * se)
    rhw = float(1.96 * se / est) if est > 1e-12 else float("inf")

    ess_all = float((np.sum(w) ** 2) / max(np.sum(w ** 2), 1e-12))
    fail_w = w[ind > 0.5]
    ess_fail = (
        float((np.sum(fail_w) ** 2) / max(np.sum(fail_w ** 2), 1e-12))
        if len(fail_w) > 0
        else 0.0
    )

    checkpoints = sorted(set(list(range(max(stride, 10), n + 1, stride)) + [n]))
    run_n, run_est, run_se, run_rhw = [], [], [], []
    for k in checkpoints:
        zk = z[:k]
        ek = float(np.mean(zk))
        sek = float(np.sqrt(np.var(zk, ddof=1) / k)) if k > 1 else 0.0
        rk = float(1.96 * sek / ek) if ek > 1e-12 else float("inf")
        run_n.append(k + n_adapt)
        run_est.append(ek)
        run_se.append(sek)
        run_rhw.append(rk)

    return RiskEstimationResult(
        method=method,
        seed=seed,
        p_fail_hat=est,
        std_err=se,
        ci_low=ci_low,
        ci_high=ci_high,
        rhw=rhw,
        ess_all=ess_all,
        ess_fail=ess_fail,
        max_weight=float(np.max(w)) if len(w) > 0 else 0.0,
        raw_failure_rate=float(np.mean(ind)),
        n_adapt_evals=n_adapt,
        n_eval_samples=n,
        total_evals=n + n_adapt,
        running_n=run_n,
        running_est=run_est,
        running_se=run_se,
        running_rhw=run_rhw,
        eval_y=Y,
        eval_indicators=ind,
        eval_weights=w,
    )


def run_crude_monte_carlo(
    eval_y_fn: Callable[[np.ndarray], Tuple[bool, float]],
    prior: NaturalisticPrior,
    n_samples: int,
    seed: int = 0,
    stride: int = 25,
) -> RiskEstimationResult:
    """Estimate the event probability by direct sampling from the assumed prior."""
    rng = np.random.default_rng(seed)
    Y = prior.sample_y(n_samples, rng)
    indicators = np.zeros(n_samples, dtype=np.float64)
    for i in range(n_samples):
        is_fail, _ = eval_y_fn(Y[i])
        indicators[i] = 1.0 if is_fail else 0.0
    weights = np.ones(n_samples, dtype=np.float64)
    return _summarize_frozen_is("Crude MC", seed, Y, indicators, weights, n_adapt=0, stride=stride)


def _detect_active_subspace(
    prior: NaturalisticPrior,
    anchor_Y: Optional[np.ndarray],
    top_k: int = 5,
) -> np.ndarray:
    """Rank whitened coordinates by the magnitude of their mean shift.

    Inactive whitened coordinates keep mean zero and variance one in every
    component, so their density factors cancel in the weight (Theorem 2, iii).
    """
    d = prior.dim
    if anchor_Y is None or len(anchor_Y) < 4 or top_k >= d:
        return np.ones(d, dtype=bool)
    A = np.atleast_2d(np.asarray(anchor_Y, dtype=np.float64))
    inv_chol = np.linalg.inv(prior.chol_y)
    Z_A = (A - prior.mu_y[None, :]) @ inv_chol.T
    # Prefer high-prior-density centers, retaining a minimum subset for small banks.
    norms = np.linalg.norm(Z_A, axis=1)
    keep = max(min(len(Z_A), 20), int(round(0.40 * len(Z_A))))
    Z_top = Z_A[np.argsort(norms)[:keep]]
    # Score the absolute value of the mean shift in each whitened coordinate.
    imp = np.abs(np.mean(Z_top, axis=0))
    top_idx = np.argsort(-imp)[: min(top_k, d)]
    mask = np.zeros(d, dtype=bool)
    mask[top_idx] = True
    return mask


def _init_proposal_from_anchors(
    prior: NaturalisticPrior,
    anchor_Y: Optional[np.ndarray],
    n_components: int,
    alpha_def: float,
    rng: np.random.Generator,
    cov_inflation: float = 1.10,
    active_mask: Optional[np.ndarray] = None,
) -> DefensiveGaussianMixtureProposal:
    """Initialize Gaussian components from high-prior-density cluster centers."""
    d = prior.dim
    if active_mask is None:
        active_mask = np.ones(d, dtype=bool)
    # Retain unit variance on inactive whitened coordinates.
    var_diag = np.where(active_mask, float(cov_inflation), 1.0)
    guard_cov = prior.chol_y @ np.diag(var_diag) @ prior.chol_y.T

    if anchor_Y is None or len(anchor_Y) == 0:
        shift = rng.normal(0.0, 0.30, size=(n_components, d)) * active_mask[None, :]
        means = prior.mu_y[None, :] + shift @ prior.chol_y.T
        covs = np.array([guard_cov.copy() for _ in range(n_components)])
        weights = np.ones(n_components, dtype=np.float64) / n_components
        return DefensiveGaussianMixtureProposal(prior, means, covs, weights, alpha_def=alpha_def)

    A = np.atleast_2d(np.asarray(anchor_Y, dtype=np.float64))
    inv_chol = np.linalg.inv(prior.chol_y)
    Z_A = (A - prior.mu_y[None, :]) @ inv_chol.T

    # For the 200-center bank retain the 80 centers with smallest whitened norm.
    norms_all = np.linalg.norm(Z_A, axis=1)
    keep_n = max(min(len(Z_A), n_components * 4), int(round(0.40 * len(Z_A))))
    Z_top = Z_A[np.argsort(norms_all)[:keep_n]]
    # Restrict shifts to the selected coordinates.
    Z_act = Z_top * active_mask[None, :]

    m_eff = min(n_components, len(Z_act))
    if m_eff == 1:
        z_mean = np.mean(Z_act, axis=0, keepdims=True)
        z_norm = np.linalg.norm(z_mean, axis=1, keepdims=True)
        z_mean = np.where(z_norm > 2.4, z_mean * (2.4 / np.maximum(z_norm, 1e-8)), z_mean)
        means = prior.mu_y[None, :] + z_mean @ prior.chol_y.T
        covs = np.array([guard_cov.copy()])
        weights = np.array([1.0])
    else:
        km = KMeans(n_clusters=m_eff, n_init=10, random_state=int(rng.integers(0, 1_000_000)))
        labels = km.fit_predict(Z_act)
        means_list, covs_list, w_list = [], [], []
        for k in range(m_eff):
            pts_z = Z_act[labels == k]
            w_list.append(max(len(pts_z), 1) / len(Z_act))
            norms = np.linalg.norm(pts_z, axis=1)
            mpfp_z = pts_z[int(np.argmin(norms))]
            cen_z = np.mean(pts_z, axis=0)
            z_k = (0.55 * mpfp_z + 0.45 * cen_z) * active_mask
            zn = float(np.linalg.norm(z_k))
            if zn > 2.4:
                z_k = z_k * (2.4 / zn)
            means_list.append(prior.mu_y + prior.chol_y @ z_k)
            covs_list.append(guard_cov.copy())
        means = np.asarray(means_list, dtype=np.float64)
        covs = np.asarray(covs_list, dtype=np.float64)
        weights = np.asarray(w_list, dtype=np.float64)
        weights /= np.sum(weights)
    return DefensiveGaussianMixtureProposal(prior, means, covs, weights, alpha_def=alpha_def)


def _weighted_em_ce_update(
    proposal: DefensiveGaussianMixtureProposal,
    Y_elite: np.ndarray,
    W_elite: np.ndarray,
    smooth_lambda: float = 0.55,
    cov_floor: float = 1.05,
    active_mask: Optional[np.ndarray] = None,
) -> DefensiveGaussianMixtureProposal:
    """Apply a damped weighted EM update with projection and variance clipping."""
    n_e, d = Y_elite.shape
    m_comp = proposal.n_comp
    prior = proposal.prior
    if active_mask is None:
        active_mask = np.ones(d, dtype=bool)

    if n_e < 2:
        return proposal

    comp_lpdf = proposal.component_log_pdfs(Y_elite) + np.log(proposal.weights)[None, :]
    log_resp = comp_lpdf - logsumexp(comp_lpdf, axis=1, keepdims=True)
    resp = np.exp(log_resp)

    w_norm = np.maximum(W_elite, 1e-12)
    w_norm = w_norm / np.sum(w_norm)
    r_mat = resp * w_norm[:, None]

    inv_chol = np.linalg.inv(prior.chol_y)
    Z_elite = (Y_elite - prior.mu_y[None, :]) @ inv_chol.T

    new_means = proposal.means.copy()
    new_covs = proposal.covs.copy()
    new_weights = proposal.weights.copy()

    n_k = np.sum(r_mat, axis=0)
    total_nk = float(np.sum(n_k))
    if total_nk <= 1e-12:
        return proposal

    for k in range(m_comp):
        if n_k[k] < 1e-4:
            continue
        rk = r_mat[:, k] / n_k[k]
        z_hat = np.sum(rk[:, None] * Z_elite, axis=0) * active_mask
        zn = float(np.linalg.norm(z_hat))
        if zn > 2.5:
            z_hat = z_hat * (2.5 / zn)
        mu_hat = prior.mu_y + prior.chol_y @ z_hat

        # Clip active variances and preserve the whitened prior on other coordinates.
        diff_z = Z_elite - z_hat[None, :]
        var_z = np.sum(rk[:, None] * (diff_z ** 2), axis=0)
        var_z_guarded = np.where(
            active_mask,
            np.clip(np.maximum(var_z, cov_floor), cov_floor, 1.50),
            1.0,
        )
        cov_hat = prior.chol_y @ np.diag(var_z_guarded) @ prior.chol_y.T

        new_means[k] = smooth_lambda * mu_hat + (1.0 - smooth_lambda) * proposal.means[k]
        new_covs[k] = smooth_lambda * cov_hat + (1.0 - smooth_lambda) * proposal.covs[k]
        new_weights[k] = smooth_lambda * (n_k[k] / total_nk) + (1.0 - smooth_lambda) * proposal.weights[k]

    new_weights = np.maximum(new_weights, 0.06 / m_comp)
    new_weights /= np.sum(new_weights)
    return DefensiveGaussianMixtureProposal(
        prior=prior,
        means=new_means,
        covs=new_covs,
        weights=new_weights,
        alpha_def=proposal.alpha_def,
    )


def run_adaptive_importance_sampling(
    eval_y_fn: Callable[[np.ndarray], Tuple[bool, float]],
    prior: NaturalisticPrior,
    method_name: str = "PA-MM-CE-AIS (Ours)",
    anchor_Y: Optional[np.ndarray] = None,
    n_components: int = 4,
    alpha_def: float = 0.10,
    n_adapt_rounds: int = 3,
    n_per_round: int = 60,
    n_eval_samples: int = 320,
    elite_quantile: float = 0.25,
    smooth_lambda: float = 0.55,
    active_subspace_k: Optional[int] = 6,
    seed: int = 0,
    stride: int = 20,
) -> RiskEstimationResult:
    """Two-Phase Adapt-Then-Freeze Cross-Entropy Adaptive Importance Sampling.

    When `anchor_Y` is supplied (PA-MM-CE-AIS), projects shifts onto the Stage-1 Top-K
    active failure subspace so orthogonal nuisance coordinates cancel identically in W(y).
    """
    rng = np.random.default_rng(seed)
    active_mask = (
        _detect_active_subspace(prior, anchor_Y, top_k=active_subspace_k)
        if (anchor_Y is not None and active_subspace_k is not None)
        else np.ones(prior.dim, dtype=bool)
    )
    proposal = _init_proposal_from_anchors(
        prior=prior,
        anchor_Y=anchor_Y,
        n_components=n_components,
        alpha_def=alpha_def,
        rng=rng,
        active_mask=active_mask,
    )

    n_adapt_total = 0
    for _ in range(n_adapt_rounds):
        Y_r = proposal.sample(n_per_round, rng, stratified=True)
        ind_r = np.zeros(n_per_round, dtype=np.float64)
        sev_r = np.zeros(n_per_round, dtype=np.float64)
        for i in range(n_per_round):
            is_f, sev = eval_y_fn(Y_r[i])
            ind_r[i] = 1.0 if is_f else 0.0
            sev_r[i] = float(sev)
        n_adapt_total += n_per_round

        W_r = proposal.likelihood_ratio(Y_r)
        n_fail = int(np.sum(ind_r > 0.5))
        min_elites = max(6, int(round(elite_quantile * n_per_round)))

        if n_fail >= min_elites:
            elite_mask = ind_r > 0.5
        else:
            order = np.argsort(-sev_r)
            elite_idx = order[:min_elites]
            elite_mask = np.zeros(n_per_round, dtype=bool)
            elite_mask[elite_idx] = True
            elite_mask |= ind_r > 0.5

        proposal = _weighted_em_ce_update(
            proposal=proposal,
            Y_elite=Y_r[elite_mask],
            W_elite=W_r[elite_mask],
            smooth_lambda=smooth_lambda,
            active_mask=active_mask,
        )

    # Phase 2: freeze the proposal and draw i.i.d. from its nominal mixture.
    Y_eval = proposal.sample(n_eval_samples, rng, stratified=False)
    W_eval = proposal.likelihood_ratio(Y_eval)
    ind_eval = np.zeros(n_eval_samples, dtype=np.float64)
    for i in range(n_eval_samples):
        is_f, _ = eval_y_fn(Y_eval[i])
        ind_eval[i] = 1.0 if is_f else 0.0

    return _summarize_frozen_is(
        method=method_name,
        seed=seed,
        Y=Y_eval,
        indicators=ind_eval,
        weights=W_eval,
        n_adapt=n_adapt_total,
        stride=stride,
    )
