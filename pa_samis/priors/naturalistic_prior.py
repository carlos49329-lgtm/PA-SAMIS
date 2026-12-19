"""Naturalistic Driving Joint Prior Distribution p_0(y) with Exact Logit Bijection.

Maps unconstrained latent variables y in R^d to bounded physical scenario parameters
x in prod_k [l_k, u_k] via x = l + (u - l) * sigmoid(y).

Working in unconstrained logit coordinates y ensures:
1. Exact analytical normalization of both p_0(y) and full-covariance Gaussian mixture
   proposals q_def(y) without intractable high-dimensional hyperrectangle integrals.
2. Exact bounded likelihood ratios W(y) = p_0(y) / q_def(y) <= 1 / alpha_0.
3. Realistic skewed marginal distributions (e.g., clear-weather mode with heavy
   adverse-weather tails) plus physical cross-dimensional correlations.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import yaml
from scipy.special import expit, logit
from scipy.stats import multivariate_normal


@dataclass(frozen=True)
class DimensionSpec:
    name: str
    group: str
    unit: str
    low: float
    high: float
    prior_mu_y: float
    prior_std_y: float
    description: str


class NaturalisticPrior:
    """Exact multivariate Gaussian prior in logit space with physical bijection."""

    def __init__(
        self,
        specs: Sequence[DimensionSpec],
        correlations: Sequence[Tuple[str, str, float]] = (),
        y_clip: float = 6.0,
    ) -> None:
        self.specs: List[DimensionSpec] = list(specs)
        self.dim: int = len(self.specs)
        self.names: List[str] = [s.name for s in self.specs]
        self.groups: List[str] = [s.group for s in self.specs]
        self.name_to_idx: Dict[str, int] = {s.name: i for i, s in enumerate(self.specs)}
        self.low = np.array([s.low for s in self.specs], dtype=np.float64)
        self.high = np.array([s.high for s in self.specs], dtype=np.float64)
        self.span = self.high - self.low
        self.y_clip = float(y_clip)

        self.mu_y = np.array([s.prior_mu_y for s in self.specs], dtype=np.float64)
        self.std_y = np.array([s.prior_std_y for s in self.specs], dtype=np.float64)

        corr_mat = np.eye(self.dim, dtype=np.float64)
        for n1, n2, rho in correlations:
            if n1 in self.name_to_idx and n2 in self.name_to_idx:
                i, j = self.name_to_idx[n1], self.name_to_idx[n2]
                corr_mat[i, j] = float(rho)
                corr_mat[j, i] = float(rho)

        # Ensure positive definiteness of covariance matrix
        cov = np.outer(self.std_y, self.std_y) * corr_mat
        eigvals = np.linalg.eigvalsh(cov)
        if np.min(eigvals) <= 1e-8:
            cov += np.eye(self.dim) * (1e-6 - np.min(eigvals))
        self.cov_y = cov
        self.chol_y = np.linalg.cholesky(self.cov_y)
        self.inv_cov_y = np.linalg.inv(self.cov_y)
        sign, logdet = np.linalg.slogdet(self.cov_y)
        assert sign > 0, "Prior covariance must be strictly positive definite."
        self.logdet_cov_y = float(logdet)
        self._mvn = multivariate_normal(mean=self.mu_y, cov=self.cov_y)

        # Standardized optimization box in y-space: [mu - 3.5*std, mu + 3.5*std] clipped
        self.y_low = np.maximum(-self.y_clip, self.mu_y - 3.5 * self.std_y)
        self.y_high = np.minimum(self.y_clip, self.mu_y + 3.5 * self.std_y)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "NaturalisticPrior":
        with open(path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        specs = [
            DimensionSpec(
                name=d["name"],
                group=d["group"],
                unit=d["unit"],
                low=float(d["low"]),
                high=float(d["high"]),
                prior_mu_y=float(d["prior_mu_y"]),
                prior_std_y=float(d["prior_std_y"]),
                description=d.get("description", ""),
            )
            for d in cfg["dimensions"]
        ]
        corrs = [tuple(c) for c in cfg.get("prior_correlations", [])]
        return cls(specs=specs, correlations=corrs)

    def y_to_x(self, y: np.ndarray) -> np.ndarray:
        """Biject unconstrained y in R^d to physical parameters x in [low, high]."""
        y_arr = np.asarray(y, dtype=np.float64)
        z = expit(np.clip(y_arr, -20.0, 20.0))
        return self.low + self.span * z

    def x_to_y(self, x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        """Inverse bijection from physical parameters x to unconstrained y."""
        x_arr = np.asarray(x, dtype=np.float64)
        z = np.clip((x_arr - self.low) / self.span, eps, 1.0 - eps)
        return logit(z)

    def u_to_y(self, u: np.ndarray) -> np.ndarray:
        """Map unit hypercube optimization vector u in [0, 1]^d to y in [y_low, y_high]."""
        u_arr = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
        return self.y_low + u_arr * (self.y_high - self.y_low)

    def y_to_u(self, y: np.ndarray) -> np.ndarray:
        """Map y to unit hypercube optimization vector u in [0, 1]^d."""
        y_arr = np.asarray(y, dtype=np.float64)
        return np.clip((y_arr - self.y_low) / (self.y_high - self.y_low), 0.0, 1.0)

    def u_to_x(self, u: np.ndarray) -> np.ndarray:
        """Direct mapping from optimizer unit hypercube u in [0, 1]^d to physical x."""
        return self.y_to_x(self.u_to_y(u))

    def x_to_dict(self, x: np.ndarray) -> Dict[str, float]:
        x_flat = np.asarray(x, dtype=np.float64).reshape(-1)
        return {name: float(x_flat[i]) for i, name in enumerate(self.names)}

    def sample_y(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Draw n i.i.d. samples from exact naturalistic prior p_0(y)."""
        eps = rng.standard_normal(size=(n, self.dim))
        return self.mu_y[None, :] + eps @ self.chol_y.T

    def log_pdf_y(self, y: np.ndarray) -> np.ndarray:
        """Exact normalized log probability density log p_0(y)."""
        y_arr = np.atleast_2d(np.asarray(y, dtype=np.float64))
        diff = y_arr - self.mu_y[None, :]
        maha = np.einsum("ni,ij,nj->n", diff, self.inv_cov_y, diff)
        log_norm = -0.5 * (self.dim * np.log(2.0 * np.pi) + self.logdet_cov_y)
        res = log_norm - 0.5 * maha
        return res[0] if np.ndim(y) == 1 else res

    def neg_log_likelihood_norm(self, y: np.ndarray) -> np.ndarray:
        """Normalized naturalistic implausibility f_2(y) in [0, +inf).

        Defined as 0.5 * Mahalanobis^2 / dim, equal to 0 at the prior mode mu_y
        and ~0.5 in expectation under p_0(y). Strictly monotone with -log p_0(y).
        """
        y_arr = np.atleast_2d(np.asarray(y, dtype=np.float64))
        diff = y_arr - self.mu_y[None, :]
        maha = np.einsum("ni,ij,nj->n", diff, self.inv_cov_y, diff)
        res = 0.5 * maha / self.dim
        return float(res[0]) if np.ndim(y) == 1 else res

    def group_indices(self) -> Dict[str, List[int]]:
        groups: Dict[str, List[int]] = {}
        for idx, g in enumerate(self.groups):
            groups.setdefault(g, []).append(idx)
        return groups
