# PA-SAMIS model and proofs

These notes give the optimization domain, the assumed prior and the proofs used in Sections III–IV and Appendix A of the [course paper](../paper/main.pdf). The paper describes the image transformations and the rules for scoring detections.

---

## 1. Scenario variables and objectives

### 1.1 Mapping to the physical parameter ranges
Let $\mathcal{X} = \prod_{k=1}^{d} [l_k, u_k] \subset \mathbb{R}^{d}$ ($d=16$) denote the bounded physical Operational Design Domain (ODD) spanning atmospheric scattering, optical sensor degradation, depth-ordered geometric occlusion, and ego-target longitudinal kinematics. Define the smooth diffeomorphism $\psi: \mathbb{R}^d \to \text{int}(\mathcal{X})$:
$$x_k = \psi_k(y_k) = l_k + (u_k - l_k)\,\sigma(y_k), \qquad \sigma(y_k) = \frac{1}{1 + e^{-y_k}}.$$
We assume a correlated Gaussian prior in latent space.
$$p_0(\mathbf{y}) = \mathcal{N}(\mathbf{y} \mid \boldsymbol{\mu}_0, \boldsymbol{\Sigma}_0) = (2\pi)^{-d/2} |\boldsymbol{\Sigma}_0|^{-1/2} \exp\!\left(-\tfrac{1}{2}(\mathbf{y}-\boldsymbol{\mu}_0)^\top \boldsymbol{\Sigma}_0^{-1}(\mathbf{y}-\boldsymbol{\mu}_0)\right),$$
The model has three useful properties.
1. Closed-form normalization $\int_{\mathbb{R}^d} p_0(\mathbf{y})\,d\mathbf{y} = 1$ with no intractable $d$-dimensional hyperrectangle truncation constants;
2. Skewed physical marginal distributions on $\mathcal{X}$ (moderate nominal conditions with long adverse tails);
3. Explicit cross-factor co-occurrence modeling via off-diagonal correlation terms in $\boldsymbol{\Sigma}_0$: $\rho(\beta, c_s)=-0.35$, $\rho(R_d, k_b)=+0.25$, and $\rho(\gamma, \sigma_n)=+0.30$.

### 1.2 Constrained Multi-Objective Formulation (CMOP)
Over compact optimization domain $\mathcal{Y} = \prod_{k=1}^d [y_{k,\min}, y_{k,\max}]$ with $y_{k,\min} = \max(-6, \mu_{0,k} - 3.5\sigma_{0,k})$ and $y_{k,\max} = \min(6, \mu_{0,k} + 3.5\sigma_{0,k})$, averaging SWPF, PICR, visibility, and realized occlusion across the fixed three-frame representative ensemble yields $s(\mathbf{y})$, $r(\mathbf{y})$, $\bar{v}(\mathbf{y})$, and $\bar{\rho}(\mathbf{y})$:
$$\min_{\mathbf{y} \in \mathcal{Y}} \mathbf{F}(\mathbf{y}) = \begin{bmatrix} f_1(\mathbf{y}) \\ f_2(\mathbf{y}) \\ f_3(\mathbf{y}) \end{bmatrix} = \begin{bmatrix} -s(\mathbf{y}) \\ \frac{1}{2d}(\mathbf{y}-\boldsymbol{\mu}_0)^\top \boldsymbol{\Sigma}_0^{-1}(\mathbf{y}-\boldsymbol{\mu}_0) \\ -r(\mathbf{y}) \end{bmatrix}$$
subject to study-defined visibility and occlusion constraints motivated by ISO 21448 (SOTIF):
$$g_1(\mathbf{y}) = \tau_{\text{vis}} - \bar{v}(\mathbf{y}) \le 0 \quad (\tau_{\text{vis}} = 0.45), \qquad g_2(\mathbf{y}) = \bar{\rho}(\mathbf{y}) - \rho_{\max} \le 0 \quad (\rho_{\max} = 0.50).$$
Here $\text{Vis}(I_0, I_{\text{deg}}) = 0.60\,\text{SSIM}(I_0, I_{\text{deg}}) + 0.40\,\text{EdgeRet}(I_0, I_{\text{deg}})$, where the weights `0.60`/`0.40` and thresholds `0.45`/`0.50` are modeling choices specific to this simulator rather than fixed numerical requirements of ISO 21448.

---

## 2. Formal Proofs of Theorems 1–3 and Proposition 1

### Theorem 1 (Conditional Pareto Existence)
**Statement.** Consider a surrogate problem with nonempty compact feasible set $\Omega$ and continuous objectives $\widetilde{\mathbf{F}}: \Omega \to \mathbb{R}^3$. For every strictly positive weight vector $\mathbf{w} \in \mathbb{R}_{++}^3$, the weighted sum $\mathbf{w}^\top \widetilde{\mathbf{F}}$ attains its minimum on $\Omega$, and every minimizer is Pareto optimal for this surrogate.

**Proof.**
Let $\Omega$ be nonempty and compact and let all three surrogate objectives be continuous. For any $\mathbf{w} \in \mathbb{R}_{++}^3$, the continuous scalarization $\mathbf{w}^\top \widetilde{\mathbf{F}}$ attains a minimum at some $\mathbf{y}^* \in \Omega$ by the Weierstrass Extreme Value Theorem. If any point $\mathbf{y}' \in \Omega$ dominated $\mathbf{y}^*$, it would be at least as good in every objective and strictly better in at least one. Since each weight is strictly positive, $\mathbf{w}^\top \widetilde{\mathbf{F}}(\mathbf{y}') < \mathbf{w}^\top \widetilde{\mathbf{F}}(\mathbf{y}^*)$, a contradiction. $\square$

*Scope Remark:* This existence result applies strictly to the idealized continuous surrogate. The implemented renderer rounds pixel locations and applies masks, while operational detection thresholds, non-maximum suppression (NMS), and bipartite matching add further discontinuities. Smoothing the matching operator alone does not make the complete end-to-end simulation pipeline continuous.

---

### Proposition 1 (High-Dimensional Matérn-5/2 ARD Kernel Scaling)
**Statement.** For two independent uniform designs $\mathbf{u}, \mathbf{u}' \in [0, 1]^d$, $\mathbb{E}\|\mathbf{u}-\mathbf{u}'\|^2 = d/6$. For lengthscales bounded above and away from zero ($0 < a \le \ell_k \le b$), the Squared-Exponential (SE) covariance between these two points and its derivative with respect to a fixed log-lengthscale decrease exponentially with high probability. With independent lengthscales $\log \ell_k \sim \mathcal{N}(\mu_\ell + \frac{1}{2}\log d, \sigma_\ell^2)$ independent of the designs, the scaled distance $r$ is $\Theta_p(1)$, and for a fixed coordinate the Matérn-5/2 kernel derivative is $\Theta_p(1/d)$.

**Proof.**
For independent uniform coordinates $u_k, u_k' \sim \text{Uniform}(0,1)$, $\mathbb{E}[(u_k-u_k')^2] = 1/6$ and $\mathrm{Var}((u_k-u_k')^2) = 7/180$, giving $\mathbb{E}[\|\mathbf{u}-\mathbf{u}'\|_2^2] = d/6$. If $0 < a \le \ell_k \le b$, the law of large numbers yields $r^2 = \sum_{k=1}^d (u_k-u_k')^2/\ell_k^2 \ge d/(12 b^2)$ with probability tending to one, while $r_k^2 = (u_k-u_k')^2/\ell_k^2 \le 1/a^2$. Hence both $k_{\text{SE}}(r) = \exp(-r^2/2)$ and $\partial k_{\text{SE}}/\partial \log\ell_k = r_k^2 \exp(-r^2/2)$ vanish exponentially with high probability.

Now write $\ell_k = \sqrt{d}\,\tilde{\ell}_k$ for i.i.d. log-normal factors independent of the designs. By the law of large numbers,
$$r^2 = \frac{1}{d}\sum_{k=1}^{d} \frac{(u_k-u_k')^2}{\tilde{\ell}_k^2} \xrightarrow{p} \frac{1}{6}\,\mathbb{E}[\tilde{\ell}_1^{-2}] \in (0, \infty).$$
Differentiating $k_{5/2}(r) = (1 + \sqrt{5}r + \frac{5}{3}r^2)e^{-\sqrt{5}r}$ gives
$$\frac{\partial k_{5/2}(r)}{\partial \log \ell_k} = \frac{5}{3}(1 + \sqrt{5}r)e^{-\sqrt{5}r} \cdot \frac{(u_k - u_k')^2}{\ell_k^2} = \Theta_p\!\left(\frac{1}{d}\right)$$
for a fixed coordinate, since the prefactor converges in probability to a positive constant and $(u_k-u_k')^2/\tilde{\ell}_k^2$ has a dimension-independent distribution that is positive and finite almost surely. This comparison characterizes a kernel derivative under the prior; it does not imply a bound on the fitted marginal-likelihood gradient. $\square$

---

### Theorem 2 (Uniform Weight Bound, Strict Unbiasedness, and Orthogonal Variance Cancellation)
**Statement.** Let $q_{\text{def}}(\mathbf{y}; \boldsymbol{\theta}^*) = \alpha_0\, p_0(\mathbf{y}) + (1-\alpha_0)\sum_{m=1}^M w_m^* \mathcal{N}(\mathbf{y} \mid \boldsymbol{\mu}_m^*, \boldsymbol{\Sigma}_m^*)$ with $\alpha_0 \in (0, 1)$, frozen independently of the evaluation batch $\{\mathbf{y}_i\}_{i=1}^{N_{\text{eval}}} \stackrel{\text{i.i.d.}}{\sim} q_{\text{def}}(\cdot;\boldsymbol{\theta}^*)$. Define $W(\mathbf{y}) = p_0(\mathbf{y}) / q_{\text{def}}(\mathbf{y})$ and $\hat{P}_{\text{fail}}^{\text{IS}} = \frac{1}{N_{\text{eval}}} \sum_{i=1}^{N_{\text{eval}}} \mathbb{I}_{\mathcal{F}}(\mathbf{y}_i) W(\mathbf{y}_i)$. Then:
1. *(Deterministic Weight Bound)* $0 < W(\mathbf{y}) \le \alpha_0^{-1}$ for every $\mathbf{y} \in \mathbb{R}^d$;
2. *(Exact Unbiasedness & Finite Variance)* $\mathbb{E}[\hat{P}_{\text{fail}}^{\text{IS}}] = P_{\text{fail}}$ and
   $$\mathrm{Var}\!\left(\hat{P}_{\text{fail}}^{\text{IS}}\right) \le \frac{1}{N_{\text{eval}}}\left(\frac{P_{\text{fail}}}{\alpha_0} - P_{\text{fail}}^2\right) < \infty,$$
   with a consistent sample-variance estimator;
3. *(Orthogonal Variance Cancellation)* In whitened coordinates $\mathbf{z} = \mathbf{L}_0^{-1}(\mathbf{y}-\boldsymbol{\mu}_0)$ where $p_0(\mathbf{z}) = \mathcal{N}(\mathbf{0}, \mathbf{I}_d)$, if every component satisfies the whitened prior-covariance floor $\tilde{\boldsymbol{\Sigma}}_m = \mathbf{L}_0^{-1}\boldsymbol{\Sigma}_m^* \mathbf{L}_0^{-\top} \succeq \mathbf{I}_d$, then the quadratic term $-\frac{1}{2}\mathbf{z}^\top(\mathbf{I}_d - \tilde{\boldsymbol{\Sigma}}_m^{-1})\mathbf{z}$ in $\ln(p_0(\mathbf{z})/\mathcal{N}(\mathbf{z}\mid \tilde{\boldsymbol{\mu}}_m, \tilde{\boldsymbol{\Sigma}}_m))$ is non-positive everywhere, and fixing $\tilde{\mu}_{m,j} = 0$, $\tilde{\sigma}_{m,j}^2 = 1$ on orthogonal inactive coordinates eliminates their per-axis weight inflation identically.

**Proof.**
1. Since $w_m^* \ge 0$ and $\mathcal{N}(\cdot) > 0$, $q_{\text{def}}(\mathbf{y};\boldsymbol{\theta}^*) > \alpha_0 p_0(\mathbf{y}) > 0$ on $\mathbb{R}^d$, immediately giving $0 < W(\mathbf{y}) < \alpha_0^{-1}$.
2. Because $\boldsymbol{\theta}^*$ is frozen prior to evaluation and $\{\mathbf{y}_i\}_{i=1}^{N_{\text{eval}}}$ are drawn strictly i.i.d. from $q_{\text{def}}(\cdot;\boldsymbol{\theta}^*)$ with $\mathrm{supp}(q_{\text{def}}) = \mathrm{supp}(p_0) = \mathbb{R}^d$,
   $$\mathbb{E}_{q_{\text{def}}}\big[\hat{P}_{\text{fail}}^{\text{IS}}\big] = \int_{\mathbb{R}^d} \mathbb{I}_{\mathcal{F}}(\mathbf{y})\frac{p_0(\mathbf{y})}{q_{\text{def}}(\mathbf{y})} q_{\text{def}}(\mathbf{y})\,d\mathbf{y} = P_{\text{fail}}.$$
   Using $\mathbb{I}_{\mathcal{F}}^2 = \mathbb{I}_{\mathcal{F}}$ and $W(\mathbf{y}) \le \alpha_0^{-1}$,
   $$\mathrm{Var}_{q_{\text{def}}}\big(\mathbb{I}_{\mathcal{F}} W\big) = \mathbb{E}_{p_0}\big[\mathbb{I}_{\mathcal{F}} W\big] - P_{\text{fail}}^2 \le \frac{P_{\text{fail}}}{\alpha_0} - P_{\text{fail}}^2 < \infty.$$
   Dividing by $N_{\text{eval}}$ establishes the conditional variance bound. Since the conditional expectation equals $P_{\text{fail}}$ for every frozen proposal, the tower property gives unconditional unbiasedness, and bounded summands ensure consistency of the sample variance estimator.
3. Expanding the log-density ratio in whitened coordinates gives
   $$\ln\frac{p_0(\mathbf{z})}{\mathcal{N}(\mathbf{z}\mid \tilde{\boldsymbol{\mu}}_m, \tilde{\boldsymbol{\Sigma}}_m)} = \tfrac{1}{2}\ln|\tilde{\boldsymbol{\Sigma}}_m| - \tfrac{1}{2}\mathbf{z}^\top\!\big(\mathbf{I}_d - \tilde{\boldsymbol{\Sigma}}_m^{-1}\big)\mathbf{z} - \tilde{\boldsymbol{\mu}}_m^\top \tilde{\boldsymbol{\Sigma}}_m^{-1}\mathbf{z} + \tfrac{1}{2}\tilde{\boldsymbol{\mu}}_m^\top \tilde{\boldsymbol{\Sigma}}_m^{-1}\tilde{\boldsymbol{\mu}}_m.$$
   Whenever $\tilde{\boldsymbol{\Sigma}}_m \succeq \mathbf{I}_d$, all eigenvalues of $\mathbf{I}_d - \tilde{\boldsymbol{\Sigma}}_m^{-1}$ are non-negative, ensuring $-\frac{1}{2}\mathbf{z}^\top(\mathbf{I}_d - \tilde{\boldsymbol{\Sigma}}_m^{-1})\mathbf{z} \le 0$ for all $\mathbf{z} \in \mathbb{R}^d$. Fixing $\tilde{\mu}_{m,j} = 0$ and $\tilde{\sigma}_{m,j}^2 = 1$ along inactive orthogonal coordinates makes their per-axis contribution identically zero. $\square$

---

### Theorem 3 (Weighted EM Objective and Variance Identity)
**Statement.** For $P_{\text{fail}} > 0$, minimizing $D_{\mathrm{KL}}(q^* \| q_{\text{gmm}}(\cdot;\boldsymbol{\theta}))$ toward the zero-variance ideal density $q^*(\mathbf{y}) = \mathbb{I}_{\mathcal{F}}(\mathbf{y}) p_0(\mathbf{y}) / P_{\text{fail}}$ is equivalent to maximizing $\mathbb{E}_{q_{\text{def}}^{(t-1)}}[\mathbb{I}_{\mathcal{F}}(\mathbf{y}) W(\mathbf{y}) \log q_{\text{gmm}}(\mathbf{y};\boldsymbol{\theta})]$, whose Jensen variational lower bound yields closed-form EM updates weighted by $r_{im} \propto W_i \gamma_{im}$. Conditional on the frozen proposal, the exact importance-sampling variance satisfies $\mathrm{Var}(\hat{P}_{\text{fail}}^{\text{IS}}) = \frac{P_{\text{fail}}^2}{N_{\text{eval}}} \chi^2(q^* \| q_{\text{def}})$ with $D_{\mathrm{KL}}(q^* \| q_{\text{def}}) \le \ln(1 + \chi^2(q^* \| q_{\text{def}}))$.

**Proof.**
Minimizing $D_{\mathrm{KL}}(q^* \| q_{\text{gmm}}(\cdot;\boldsymbol{\theta}))$ drops terms independent of $\boldsymbol{\theta}$ and yields
$$\arg\max_{\boldsymbol{\theta}} \mathbb{E}_{q_{\text{def}}^{(t-1)}}\!\Big[\mathbb{I}_{\mathcal{F}}(\mathbf{y}) W(\mathbf{y}) \log \sum_{m=1}^M w_m \mathcal{N}(\mathbf{y}\mid \boldsymbol{\mu}_m, \boldsymbol{\Sigma}_m)\Big].$$
Introducing normalized responsibilities $\gamma_{im} \propto w_m^{(t-1)}\mathcal{N}(\mathbf{y}_i\mid \boldsymbol{\mu}_m^{(t-1)}, \boldsymbol{\Sigma}_m^{(t-1)})$, Jensen's inequality gives a tight lower bound. Omitting the responsibility entropy, which is constant in the updated parameters, leaves
$$\mathcal{Q}(\boldsymbol{\theta} \mid \boldsymbol{\theta}^{(t-1)}) = \sum_{i \in \mathcal{E}} W_i \sum_{m=1}^{M} \gamma_{im} \Big[\log w_m + \log \mathcal{N}(\mathbf{y}_i \mid \boldsymbol{\mu}_m, \boldsymbol{\Sigma}_m)\Big].$$
For the weighted failure sample, setting $\nabla_{\boldsymbol{\mu}_m}\mathcal{Q} = \mathbf{0}$ and enforcing $\sum_m w_m = 1$ via a Lagrange multiplier yield the closed-form updates $\hat{\boldsymbol{\mu}}_m = \frac{\sum_{i\in\mathcal{E}} W_i \gamma_{im} \mathbf{y}_i}{\sum_{i\in\mathcal{E}} W_i \gamma_{im}}$ and $\hat{w}_m = \frac{\sum_{i\in\mathcal{E}} W_i \gamma_{im}}{\sum_{i\in\mathcal{E}} W_i}$ before projection and damping. Adding high-severity nonfailures in sparse adaptation batches defines a heuristic surrogate objective while leaving the frozen Phase-2 estimator unbiased. Finally, expanding $\mathbb{E}_{q_{\text{def}}}[(\mathbb{I}_{\mathcal{F}} W - P_{\text{fail}})^2]$ yields $\mathrm{Var}(\hat{P}_{\text{fail}}^{\text{IS}}) = \frac{P_{\text{fail}}^2}{N_{\text{eval}}} \int \frac{(q^*)^2}{q_{\text{def}}}\,d\mathbf{y} - \frac{P_{\text{fail}}^2}{N_{\text{eval}}} = \frac{P_{\text{fail}}^2}{N_{\text{eval}}} \chi^2(q^* \| q_{\text{def}})$, and Jensen's inequality implies $D_{\mathrm{KL}}(q^* \| q_{\text{def}}) \le \ln(1 + \chi^2(q^* \| q_{\text{def}}))$. $\square$
