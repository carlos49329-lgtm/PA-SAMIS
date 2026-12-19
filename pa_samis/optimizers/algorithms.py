"""Stage 1 Multi-Objective Scenario Optimizers (PA-SAMIS HD-SA-MOEA + 5 Benchmarks).

The six optimizers share the same budget of black-box evaluations in Experiment 1.
  1. Sobol-RS     : Quasi-Monte Carlo Sobol low-discrepancy sequence
  2. NSGA-II      : Classic Deb et al. (2002) with SBX, polynomial mutation, and CDP
  3. MOEA/D       : Decomposition-based MOEA/D (Zhang & Li, TEVC) with Tchebycheff scalarization
  4. RF-BO-DE     : Multi-objective adaptation of Huang, Sun & Tian (IEEE T-ITS 2025)
                    with tree dispersion and differential evolution
  5. SE-GP-MOEA   : Surrogate-Assisted MOEA with traditional SE/RBF kernel (no dim prior)
  6. PA-SAMIS (HD-SA-MOEA): Proposed High-Dimensional Anisotropic Matérn-5/2 ARD GP with sqrt(d)
                    log-normal prior + GP Constraint PoF + hybrid NSGA-II / c-EHVI infill
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats.qmc import Sobol
from sklearn.ensemble import RandomForestRegressor

from pa_samis.optimizers.gp_surrogate import (
    ExactARDGaussianProcess,
    compute_constrained_ehvi_scores,
)
from pa_samis.optimizers.pareto_utils import (
    cdp_dominates,
    compute_hypervolume,
    crowding_distance,
    extract_feasible_pareto,
    fast_non_dominated_sort,
)


@dataclass
class EvaluationRecord:
    """Single black-box scenario evaluation output returned by the simulator+detector."""

    u: np.ndarray            # Normalized optimizer coordinates in [0, 1]^d
    y: np.ndarray            # Unconstrained logit coordinates in R^d
    objectives: np.ndarray   # (M,) minimization vector: [-SWPF, f_nll, -PICR]
    cv: float                # Total SOTIF constraint violation (>= 0)
    feasible: bool
    is_failure: bool
    swpf: float
    picr: float
    visibility: float
    realized_occ: float
    meta: Dict[str, float] = field(default_factory=dict)


@dataclass
class OptimizationResult:
    algorithm: str
    seed: int
    records: List[EvaluationRecord]
    hv_history: List[float]
    eval_steps: List[int]
    ref_point: np.ndarray

    def arrays(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        U = np.array([r.u for r in self.records], dtype=np.float64)
        Y = np.array([r.y for r in self.records], dtype=np.float64)
        F = np.array([r.objectives for r in self.records], dtype=np.float64)
        CV = np.array([r.cv for r in self.records], dtype=np.float64)
        return U, Y, F, CV


def _sobol_unit_samples(n: int, dim: int, seed: int) -> np.ndarray:
    sampler = Sobol(d=dim, scramble=True, seed=seed)
    m_pow = int(np.ceil(np.log2(max(n, 2))))
    pts = sampler.random_base2(m=m_pow)[:n]
    return np.clip(pts, 1e-4, 1.0 - 1e-4)


def _sbx_and_poly_mutation(
    parents: np.ndarray,
    n_offspring: int,
    rng: np.random.Generator,
    eta_c: float = 15.0,
    eta_m: float = 20.0,
    p_cross: float = 0.9,
) -> np.ndarray:
    """Simulated Binary Crossover (SBX) + Polynomial Mutation in [0, 1]^d."""
    n_par, d = parents.shape
    p_mut = 1.0 / max(d, 1)
    children = []
    while len(children) < n_offspring:
        i1, i2 = rng.integers(0, n_par, size=2)
        p1, p2 = parents[i1].copy(), parents[i2].copy()
        if rng.random() < p_cross:
            u = rng.random(d)
            beta = np.where(
                u <= 0.5,
                np.power(2.0 * u, 1.0 / (eta_c + 1.0)),
                np.power(1.0 / (2.0 * (1.0 - u)), 1.0 / (eta_c + 1.0)),
            )
            c1 = 0.5 * ((1.0 + beta) * p1 + (1.0 - beta) * p2)
            c2 = 0.5 * ((1.0 - beta) * p1 + (1.0 + beta) * p2)
        else:
            c1, c2 = p1, p2

        for c in (c1, c2):
            mut_mask = rng.random(d) < p_mut
            if np.any(mut_mask):
                r = rng.random(d)
                delta = np.where(
                    r < 0.5,
                    np.power(2.0 * r, 1.0 / (eta_m + 1.0)) - 1.0,
                    1.0 - np.power(2.0 * (1.0 - r), 1.0 / (eta_m + 1.0)),
                )
                c = np.where(mut_mask, c + delta * 0.50, c)
            children.append(np.clip(c, 0.0, 1.0))
            if len(children) >= n_offspring:
                break
    return np.asarray(children[:n_offspring], dtype=np.float64)


def _nsga2_environmental_selection(
    U: np.ndarray, F: np.ndarray, CV: np.ndarray, pop_size: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    fronts, _ = fast_non_dominated_sort(F, CV)
    selected: List[int] = []
    for front in fronts:
        if len(selected) + len(front) <= pop_size:
            selected.extend(front)
        else:
            cd = crowding_distance(F, front)
            need = pop_size - len(selected)
            order = np.argsort(-cd)[:need]
            selected.extend([front[i] for i in order])
            break
    idx = np.array(selected, dtype=np.int32)
    return U[idx], F[idx], CV[idx]


def _record_hv_curve(
    records: List[EvaluationRecord], ref_point: np.ndarray, step_stride: int = 10
) -> Tuple[List[int], List[float]]:
    steps, hvs = [], []
    n = len(records)
    checkpoints = sorted(set(list(range(step_stride, n + 1, step_stride)) + [n]))
    F_all = np.array([r.objectives for r in records], dtype=np.float64)
    CV_all = np.array([r.cv for r in records], dtype=np.float64)
    for cp in checkpoints:
        pf, _ = extract_feasible_pareto(F_all[:cp], CV_all[:cp])
        steps.append(cp)
        hvs.append(compute_hypervolume(pf, ref_point))
    return steps, hvs


class BaseOptimizer:
    name: str

    def optimize(
        self,
        eval_fn: Callable[[np.ndarray], EvaluationRecord],
        dim: int,
        budget: int,
        ref_point: np.ndarray,
        seed: int = 0,
    ) -> OptimizationResult:
        raise NotImplementedError


class SobolRandomSearch(BaseOptimizer):
    """Baseline 1: Quasi-Monte Carlo Sobol low-discrepancy search."""

    def __init__(self) -> None:
        self.name = "Sobol-RS"

    def optimize(self, eval_fn, dim, budget, ref_point, seed=0) -> OptimizationResult:
        U = _sobol_unit_samples(budget, dim, seed)
        records = [eval_fn(U[i]) for i in range(budget)]
        steps, hvs = _record_hv_curve(records, ref_point)
        return OptimizationResult(self.name, seed, records, hvs, steps, ref_point)


class NSGA2Optimizer(BaseOptimizer):
    """Baseline 2: Classic NSGA-II with Deb's Constraint Dominance Principle."""

    def __init__(self, pop_size: int = 24) -> None:
        self.name = "NSGA-II"
        self.pop_size = int(pop_size)

    def optimize(self, eval_fn, dim, budget, ref_point, seed=0) -> OptimizationResult:
        rng = np.random.default_rng(seed)
        n_init = min(self.pop_size, budget)
        U_pop = _sobol_unit_samples(n_init, dim, seed)
        records = [eval_fn(U_pop[i]) for i in range(n_init)]
        F_pop = np.array([r.objectives for r in records], dtype=np.float64)
        CV_pop = np.array([r.cv for r in records], dtype=np.float64)

        while len(records) < budget:
            rem = min(self.pop_size, budget - len(records))
            # Binary tournament selection using CDP + crowding
            fronts, ranks = fast_non_dominated_sort(F_pop, CV_pop)
            cd_all = np.zeros(len(U_pop), dtype=np.float64)
            for fr in fronts:
                cd_all[fr] = crowding_distance(F_pop, fr)
            parents = []
            for _ in range(len(U_pop)):
                a, b = rng.integers(0, len(U_pop), size=2)
                if ranks[a] < ranks[b] or (ranks[a] == ranks[b] and cd_all[a] >= cd_all[b]):
                    parents.append(U_pop[a])
                else:
                    parents.append(U_pop[b])
            U_off = _sbx_and_poly_mutation(np.asarray(parents), rem, rng)
            new_recs = [eval_fn(U_off[i]) for i in range(rem)]
            records.extend(new_recs)

            U_comb = np.vstack([U_pop, U_off])
            F_comb = np.vstack([F_pop, np.array([r.objectives for r in new_recs])])
            CV_comb = np.concatenate([CV_pop, np.array([r.cv for r in new_recs])])
            U_pop, F_pop, CV_pop = _nsga2_environmental_selection(
                U_comb, F_comb, CV_comb, self.pop_size
            )

        steps, hvs = _record_hv_curve(records, ref_point)
        return OptimizationResult(self.name, seed, records, hvs, steps, ref_point)


class MOEADOptimizer(BaseOptimizer):
    """Baseline 3: MOEA/D with Tchebycheff decomposition and constraint penalty."""

    def __init__(self, pop_size: int = 24, n_neighbors: int = 6) -> None:
        self.name = "MOEA/D"
        self.pop_size = int(pop_size)
        self.n_neighbors = int(n_neighbors)

    def _generate_weights(self, n: int, m: int, rng: np.random.Generator) -> np.ndarray:
        # Uniform simplex direction vectors (Dirichlet + corners)
        W = rng.dirichlet(np.ones(m), size=max(n - m, 1))
        corners = np.eye(m) * 0.94 + 0.06 / m
        W = np.vstack([corners, W])[:n]
        return W / np.sum(W, axis=1, keepdims=True)

    @staticmethod
    def _tchebycheff(f: np.ndarray, cv: float, w: np.ndarray, z_star: np.ndarray) -> float:
        return float(np.max(w * np.abs(f - z_star))) + 10.0 * max(0.0, cv)

    def optimize(self, eval_fn, dim, budget, ref_point, seed=0) -> OptimizationResult:
        rng = np.random.default_rng(seed)
        m = len(ref_point)
        n_pop = min(self.pop_size, budget)
        W = self._generate_weights(n_pop, m, rng)
        # Precompute neighborhood B(i)
        dmat = np.linalg.norm(W[:, None, :] - W[None, :, :], axis=2)
        B = np.argsort(dmat, axis=1)[:, : min(self.n_neighbors, n_pop)]

        U_pop = _sobol_unit_samples(n_pop, dim, seed)
        records = [eval_fn(U_pop[i]) for i in range(n_pop)]
        F_pop = np.array([r.objectives for r in records], dtype=np.float64)
        CV_pop = np.array([r.cv for r in records], dtype=np.float64)
        z_star = np.min(F_pop, axis=0)

        idx_ptr = 0
        while len(records) < budget:
            i = idx_ptr % n_pop
            idx_ptr += 1
            neigh = B[i]
            p_idx = rng.choice(neigh, size=2, replace=len(neigh) < 2)
            u_child = _sbx_and_poly_mutation(U_pop[p_idx], 1, rng)[0]
            rec = eval_fn(u_child)
            records.append(rec)
            z_star = np.minimum(z_star, rec.objectives)
            for j in neigh:
                if self._tchebycheff(rec.objectives, rec.cv, W[j], z_star) < self._tchebycheff(
                    F_pop[j], CV_pop[j], W[j], z_star
                ):
                    U_pop[j] = u_child
                    F_pop[j] = rec.objectives
                    CV_pop[j] = rec.cv

        steps, hvs = _record_hv_curve(records, ref_point)
        return OptimizationResult(self.name, seed, records, hvs, steps, ref_point)


class RFBODEOptimizer(BaseOptimizer):
    """Multi-objective RF-BO-DE adaptation of Huang, Sun & Tian (2025).

    Use the standard deviation across trees as an uncertainty proxy. Differential
    evolution minimizes a randomly weighted, augmented Tchebycheff scalarization
    of the lower confidence bounds with a constraint violation penalty.
    """

    def __init__(self, n_init: int = 32, batch_size: int = 4, n_trees: int = 64) -> None:
        self.name = "RF-BO-DE (T-ITS'25)"
        self.n_init = int(n_init)
        self.batch_size = int(batch_size)
        self.n_trees = int(n_trees)

    @staticmethod
    def _rf_predict_mean_std(rf: RandomForestRegressor, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        preds = np.array([est.predict(X) for est in rf.estimators_], dtype=np.float64)
        return np.mean(preds, axis=0), np.std(preds, axis=0)

    def _de_optimize_lcb(
        self,
        rf: RandomForestRegressor,
        dim: int,
        rng: np.random.Generator,
        pop_size: int = 40,
        n_gen: int = 20,
        kappa: float = 1.6,
    ) -> np.ndarray:
        pop = rng.random((pop_size, dim))
        mu, sd = self._rf_predict_mean_std(rf, pop)
        fit = mu - kappa * sd
        for _ in range(n_gen):
            trials = np.empty_like(pop)
            for i in range(pop_size):
                idxs = rng.choice([j for j in range(pop_size) if j != i], size=3, replace=False)
                mutant = np.clip(pop[idxs[0]] + 0.65 * (pop[idxs[1]] - pop[idxs[2]]), 0.0, 1.0)
                cr_mask = rng.random(dim) < 0.8
                cr_mask[rng.integers(0, dim)] = True
                trials[i] = np.where(cr_mask, mutant, pop[i])
            t_mu, t_sd = self._rf_predict_mean_std(rf, trials)
            t_fit = t_mu - kappa * t_sd
            better = t_fit < fit
            pop[better] = trials[better]
            fit[better] = t_fit[better]
        return pop[int(np.argmin(fit))]

    def optimize(self, eval_fn, dim, budget, ref_point, seed=0) -> OptimizationResult:
        rng = np.random.default_rng(seed)
        n0 = min(self.n_init, budget)
        U_init = _sobol_unit_samples(n0, dim, seed)
        records = [eval_fn(U_init[i]) for i in range(n0)]
        m = len(ref_point)

        while len(records) < budget:
            U_all = np.array([r.u for r in records], dtype=np.float64)
            F_all = np.array([r.objectives for r in records], dtype=np.float64)
            CV_all = np.array([r.cv for r in records], dtype=np.float64)

            # Standardize objectives for balanced ParEGO/Tchebycheff scalarization
            f_min = np.min(F_all, axis=0)
            f_span = np.maximum(np.max(F_all, axis=0) - f_min, 1e-6)
            F_norm = (F_all - f_min) / f_span

            rem = min(self.batch_size, budget - len(records))
            # Fit a forest per objective and one for aggregate constraint violation.
            obj_rfs = []
            for j in range(m):
                rf_j = RandomForestRegressor(
                    n_estimators=self.n_trees,
                    min_samples_leaf=2,
                    random_state=int(rng.integers(0, 1_000_000)),
                    n_jobs=1,
                )
                rf_j.fit(U_all, F_norm[:, j])
                obj_rfs.append(rf_j)
            rf_cv = RandomForestRegressor(
                n_estimators=max(16, self.n_trees // 2),
                min_samples_leaf=2,
                random_state=int(rng.integers(0, 1_000_000)),
                n_jobs=1,
            )
            rf_cv.fit(U_all, CV_all)

            candidates = []
            for _ in range(rem):
                w = rng.dirichlet(np.ones(m))
                # DE over multi-objective scalarized LCB using tree-ensemble std
                pop = rng.random((28, dim))
                def _eval_pop(P):
                    mus, sds = [], []
                    for rf_j in obj_rfs:
                        mu_j, sd_j = self._rf_predict_mean_std(rf_j, P)
                        mus.append(mu_j)
                        sds.append(sd_j)
                    M_arr = np.column_stack(mus)
                    S_arr = np.column_stack(sds)
                    lcb_mat = M_arr - 1.5 * S_arr
                    cv_p = rf_cv.predict(P)
                    return np.max(w[None, :] * lcb_mat, axis=1) + 0.05 * (lcb_mat @ w) + 4.0 * np.maximum(cv_p, 0.0)

                fit = _eval_pop(pop)
                for _g in range(10):
                    trials = np.empty_like(pop)
                    for i in range(len(pop)):
                        idxs = rng.choice([j for j in range(len(pop)) if j != i], size=3, replace=False)
                        mutant = np.clip(pop[idxs[0]] + 0.65 * (pop[idxs[1]] - pop[idxs[2]]), 0.0, 1.0)
                        cr_mask = rng.random(dim) < 0.8
                        cr_mask[rng.integers(0, dim)] = True
                        trials[i] = np.where(cr_mask, mutant, pop[i])
                    t_fit = _eval_pop(trials)
                    better = t_fit < fit
                    pop[better] = trials[better]
                    fit[better] = t_fit[better]
                u_next = pop[int(np.argmin(fit))]
                if np.min(np.linalg.norm(U_all - u_next[None, :], axis=1)) < 1e-3:
                    u_next = np.clip(u_next + rng.normal(0.0, 0.04, size=dim), 0.0, 1.0)
                candidates.append(u_next)

            for u_c in candidates:
                records.append(eval_fn(u_c))

        steps, hvs = _record_hv_curve(records, ref_point)
        return OptimizationResult(self.name, seed, records, hvs, steps, ref_point)


class SurrogateAssistedMOEA(BaseOptimizer):
    """PA-SAMIS Stage 1 (HD-SA-MOEA) & Ablation / SE-GP-MOEA Configurable Engine.

    Key ingredients of proposed PA-SAMIS Stage 1:
      1. Sobol low-discrepancy initialization
      2. Per-objective Anisotropic Matérn-5/2 ARD GP with sqrt(d) log-normal lengthscale prior
      3. Dedicated SOTIF constraint violation GP surrogate (Probability of Feasibility)
      4. Evolutionary offspring, local perturbations, center-biased and uniform candidates
      5. Per-candidate constrained EHVI followed by greedy selection with spatial repulsion
    """

    def __init__(
        self,
        name: str = "PA-SAMIS (HD-SA-MOEA)",
        kernel: str = "matern52",
        use_dim_prior: bool = True,
        use_uncertainty: bool = True,
        use_sotif_surrogate: bool = True,
        exact_nll_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        n_init: int = 32,
        batch_size: int = 4,
        pool_size: int = 260,
    ) -> None:
        self.name = name
        self.kernel = kernel
        self.use_dim_prior = bool(use_dim_prior)
        self.use_uncertainty = bool(use_uncertainty)
        self.use_sotif_surrogate = bool(use_sotif_surrogate)
        self.exact_nll_fn = exact_nll_fn
        self.n_init = int(n_init)
        self.batch_size = int(batch_size)
        self.pool_size = int(pool_size)

    def _build_candidate_pool(
        self,
        U_all: np.ndarray,
        F_all: np.ndarray,
        CV_all: np.ndarray,
        dim: int,
        rng: np.random.Generator,
        progress: float,
    ) -> np.ndarray:
        """Hybrid evolutionary + trust-region + naturalistic-manifold candidate generator."""
        fronts, _ = fast_non_dominated_sort(F_all, CV_all)
        elite_idx: List[int] = []
        for fr in fronts:
            elite_idx.extend(fr)
            if len(elite_idx) >= min(24, len(U_all)):
                break
        elites = U_all[elite_idx]

        # 40% SBX + polynomial mutation from current non-dominated elites
        n_evo = int(self.pool_size * 0.40)
        cand_evo = _sbx_and_poly_mutation(elites, n_evo, rng, eta_c=12.0, eta_m=16.0)

        # 30% Local trust-region Gaussian perturbations around Pareto anchors
        n_tr = int(self.pool_size * 0.30)
        tr_sigma = 0.14 * (1.0 - 0.55 * progress)
        anchor_idx = rng.integers(0, len(elites), size=n_tr)
        cand_tr = np.clip(elites[anchor_idx] + rng.normal(0.0, tr_sigma, size=(n_tr, dim)), 0.0, 1.0)

        # 18% of proposals are biased toward the center of the search cube.
        n_nat = int(self.pool_size * 0.18)
        cand_nat = np.clip(0.5 + rng.normal(0.0, 0.18, size=(n_nat, dim)), 0.0, 1.0)

        # 12% Global exploration points to discover unseen distant failure modes
        n_glob = self.pool_size - n_evo - n_tr - n_nat
        cand_glob = rng.random((n_glob, dim))

        return np.vstack([cand_evo, cand_tr, cand_nat, cand_glob])

    def optimize(self, eval_fn, dim, budget, ref_point, seed=0) -> OptimizationResult:
        rng = np.random.default_rng(seed)
        m = len(ref_point)
        n0 = min(self.n_init, budget)
        U_init = _sobol_unit_samples(n0, dim, seed)
        records = [eval_fn(U_init[i]) for i in range(n0)]

        obj_gps: List[Optional[ExactARDGaussianProcess]] = [None] * m
        cv_gp: Optional[ExactARDGaussianProcess] = None
        last_obj_thetas: List[Optional[np.ndarray]] = [None] * m
        last_cv_theta: Optional[np.ndarray] = None
        iter_idx = 0

        while len(records) < budget:
            U_all = np.array([r.u for r in records], dtype=np.float64)
            F_all = np.array([r.objectives for r in records], dtype=np.float64)
            CV_all = np.array([r.cv for r in records], dtype=np.float64)
            progress = len(records) / max(budget, 1)
            do_refit = (iter_idx % 3 == 0) or (iter_idx < 2)
            iter_idx += 1

            # Refit at batches 0, 1, 3, 6, ... and update the posterior at every batch.
            for j in range(m):
                if j == 1 and self.exact_nll_fn is not None:
                    obj_gps[j] = None
                    continue
                if obj_gps[j] is None or do_refit:
                    gp = ExactARDGaussianProcess(
                        kernel=self.kernel,
                        use_dim_prior=self.use_dim_prior,
                        n_restarts=1 if last_obj_thetas[j] is not None else 2,
                        seed=int(rng.integers(0, 1_000_000)),
                    )
                    gp.fit(U_all, F_all[:, j], init_theta=last_obj_thetas[j])
                    last_obj_thetas[j] = gp.last_theta
                    obj_gps[j] = gp
                else:
                    obj_gps[j].update_data(U_all, F_all[:, j])

            if self.use_sotif_surrogate and np.std(CV_all) > 1e-6:
                if cv_gp is None or do_refit:
                    cv_gp = ExactARDGaussianProcess(
                        kernel=self.kernel,
                        use_dim_prior=self.use_dim_prior,
                        n_restarts=1,
                        seed=int(rng.integers(0, 1_000_000)),
                    )
                    cv_gp.fit(U_all, CV_all, init_theta=last_cv_theta)
                    last_cv_theta = cv_gp.last_theta
                else:
                    cv_gp.update_data(U_all, CV_all)
            else:
                cv_gp = None

            pool = self._build_candidate_pool(U_all, F_all, CV_all, dim, rng, progress)

            means = np.zeros((len(pool), m), dtype=np.float64)
            stds = np.zeros((len(pool), m), dtype=np.float64)
            for j, gp in enumerate(obj_gps):
                if gp is None and self.exact_nll_fn is not None:
                    means[:, j] = self.exact_nll_fn(pool)
                    stds[:, j] = 0.0
                else:
                    assert gp is not None
                    means[:, j], stds[:, j] = gp.predict(pool)

            if cv_gp is not None:
                cv_mean, cv_std = cv_gp.predict(pool)
            else:
                cv_mean, cv_std = None, None

            pf_F, _ = extract_feasible_pareto(F_all, CV_all if self.use_sotif_surrogate else None)
            acq = compute_constrained_ehvi_scores(
                means=means,
                stds=stds,
                cv_mean=cv_mean,
                cv_std=cv_std,
                current_pareto_F=pf_F,
                ref_point=ref_point,
                n_mc=16,
                use_uncertainty=self.use_uncertainty,
                rng=rng,
            )

            # Greedy batch selection with spatial repulsion diversity (kriging-believer style)
            rem = min(self.batch_size, budget - len(records))
            selected_u: List[np.ndarray] = []
            acq_work = acq.copy()
            for _ in range(rem):
                best_i = int(np.argmax(acq_work))
                u_pick = pool[best_i]
                selected_u.append(u_pick)
                # Penalize immediate spatial neighbors in batch to promote multi-modal spread
                dists = np.linalg.norm(pool - u_pick[None, :], axis=1)
                acq_work *= 1.0 - np.exp(-((dists / 0.18) ** 2))
                acq_work[best_i] = -np.inf

            for u_c in selected_u:
                records.append(eval_fn(u_c))

        steps, hvs = _record_hv_curve(records, ref_point)
        return OptimizationResult(self.name, seed, records, hvs, steps, ref_point)
