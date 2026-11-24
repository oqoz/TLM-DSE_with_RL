# Formula documentation

## Time of this record

Commit hash of current implementation:

`b1f992669ed8d8156e86f4cdafa1ced712a740b5` (branch `self-normalized-split-batch-walk`, from `exact-objective-estimators-and-natural-direction` at `32b3a94`)

Brief summary and result explaination of this experiment (4-5 lines):

Variant A of the parent branch (exact objective, self-normalized estimate $\hat L_{\mathrm{SN}}$, Adam direction, $\delta_{\mathrm{sched}}$ from 0.1 up to 0.4, $K = 5$, no clip) with the new switch `alternating_half_batch_walk: true`: the batch is cut into two fixed halves $H_0$ (first $\lfloor B/2 \rfloor$ samples) and $H_1$ (the rest); inner step $k$ takes its gradient, and Adam's moment update, from $H_{k \bmod 2}$ only, and chooses $f^\star$ and decides to stop by $\hat L_{\mathrm{SN}}$ on the other half $H_{(k+1) \bmod 2}$. $\hat A_i$ and $D$ still use the whole batch.
Why: on the parent branch A kept the paper's speed on cases A and C (4,672 and 10,816 evaluations) but still walked to the radius end in updates 1–200 and still trapped seeds 4 and 5 on case B; with the same batch choosing and judging the step, the judged gain is highest at the radius end by construction (original MEMO §32: 99–100% of updates 1–50). Judging on the half that did not choose the direction should stop the walk when the step only fits a few samples of the other half, and the alternation keeps a sample that has just been fitted from choosing the next direction.
Result (lab2, case B, seeds 1–15, 400 updates, `configs/self_normalized_split_batch_walk_t2a_s1`; A alone in brackets): 1 trapped seed, 6 at 9,050 [2: seed 4 at 12,870, seed 5 at 11,380]; final best mean 7,647 [8,147], worst 9,050 [12,870]; 7/15 reached the +2% target 7,548 [7/15] at 11,776–16,064 evaluations [6,016–11,456], so the median over all seeds is still above 25,600, and five more seeds ended at 7,550–7,560. The split rescued seeds 4 and 5 (7,550 and 7,430) but trapped seed 6, which A alone solved (7,560). The held-out half did not shorten the step, it only skipped updates: updates 1–50 walked to the full $\delta_{\mathrm{sched}}$ in 81% and took no step in 19% [100% and 0%], none stopped partway; updates 51–200: 60% full, 2% partway, 38% no step [96%, 1%, 3%]. The skipped updates slowed the median best curve (update 40: 8,820, update 100: 7,870 [8,550, 7,650]).

## Variables

Write variables and their meaning/definitions here:

| Symbol | Meaning |
|---|---|
| $\theta$ | parameters of the policy network (trunk, mean head, log-std head), $n_\theta$ of them |
| $T$ | number of compute tiles placed, in the fixed step order (node type desc, depth asc, incoming bytes desc, outgoing bytes desc, node name desc) |
| $\mathcal{C}$ | the core routers; $x_r \in \mathbb{R}^2$ is router $r$'s grid position measured from the centre of the core block |
| $F$ | tile feature matrix (node size, node depth, local index, outgoing bytes, incoming bytes, out-degree, in-degree), each column divided by its maximum absolute value |
| $\mu_{t}(\theta), \sigma_{t}(\theta) \in \mathbb{R}^2$ | mean and standard deviation of step $t$'s Gaussian over the grid |
| $\phi_t(\theta) \in \mathbb{R}^4$ | $(\mu_{t,x}, \mu_{t,y}, \log\sigma_{t,x}, \log\sigma_{t,y})$, the distribution parameters of tile $t$; $\phi \in \mathbb{R}^{4T}$ stacks them |
| $M(\theta) = \partial\phi/\partial\theta$ | the $4T \times n_\theta$ Jacobian of the distribution parameters |
| $s_{t,r}(\theta)$ | score of router $r$ at step $t$ |
| $y = (a_1, \dots, a_T)$ | a placement: $a_t \in \mathcal{C}$ is the router chosen at step $t$ |
| $U_t = \{a_1, \dots, a_{t-1}\}$ | routers already used before step $t$ |
| $\pi_\theta(y)$ | probability of placement $y$ under the policy |
| $\pi_{\mathrm{old}}$ | the policy that sampled the current batch (parameters $\theta_{\mathrm{old}}$) |
| $R(y) = -\mathrm{latency}(y)$ | reward from the simulator (ns) |
| $B$ | batch size after dropping failed evaluations (64 when none fail) |
| $y_i, R_i$ | sample $i$ of the batch and its reward |
| $\mathcal{R}_{\mathrm{recent}}$ | the latest $\max(B, 64)$ rewards, this batch included |
| $\hat A_i$ | scaled advantage of sample $i$ |
| $\rho_i(\theta)$ | importance ratio of the whole placement $y_i$ |
| $L(\theta)$ | exact same-batch objective (importance-sampled estimate of the gain over $\pi_{\mathrm{old}}$, in reward-std units) |
| $\tilde w_i(\theta)$ | self-normalized weight $\rho_i / \sum_j \rho_j$ |
| $\hat L_{\mathrm{SN}}(\theta)$ | self-normalized estimate of the same gain (A) |
| $v_i(\theta) = \rho_i \hat A_i$ | sample $i$'s term of $L$; $\bar v = L$ is their mean and $S_v$ their sample standard deviation |
| $c$ | `confidence_bound_standard_errors` $= 1$ |
| $\hat L_{\mathrm{LCB}}(\theta)$ | lower confidence bound on the same gain (B) |
| $\hat L_\star(\theta)$ | the estimate chosen by `same_batch_estimator`: $L$ (`importance_sampled`, default and C), $\hat L_{\mathrm{SN}}$ or $\hat L_{\mathrm{LCB}}$; $\hat L_\star^{H}$ is the same estimate over the samples of $H$ only |
| $H_0, H_1$ | the two fixed halves of the batch, $H_0 = \{1, \dots, \lfloor B/2 \rfloor\}$, $H_1$ the rest (`alternating_half_batch_walk: true`); without the switch $H_0 = H_1 =$ the whole batch |
| $P_k, Q_k$ | the half that sets inner step $k$'s direction, $H_{k \bmod 2}$, and the half that judges it, $H_{(k+1) \bmod 2}$ |
| $\omega_i(\theta)$ | gradient weight of sample $i$ |
| $D(\theta)$ | chain-rule KL from $\pi_{\mathrm{old}}$ to $\pi_\theta$ on the batch |
| $\mathcal{I}_t(\theta) \in \mathbb{R}^{4\times4}$ | Fisher block of tile $t$ on the batch |
| $\delta_{\mathrm{sched}}$ | radius from the latency schedule, starts at `kl_delta` $= 0.1$ |
| $\delta_{\max}$ | `kl_delta_max` $= 0.4$ |
| $\delta$ | radius applied in this update, $\delta_{\mathrm{sched}}$ |
| $\delta_{\mathrm{floor}} = 10^{-6}$ | smallest radius |
| $K$ | `inner_steps` $= 5$ |
| $m, v^{\mathrm{Adam}}$ | Adam's first and second moments (float64), $n$ the number of accumulations so far |
| $\beta_1 = 0.9,\ \beta_2 = 0.999,\ \epsilon = 10^{-8}$ | Adam constants |
| $g_\star(\theta)$ | gradient that the walk feeds to the direction rule |

## Formula

### Objective function

Write the objective function of `reinforce`.

Policy (sequential masked softmax over Gaussian scores):

$$
h(\theta) = \tanh\!\big(\operatorname{LayerNorm}(W_h \operatorname{vec}(F) + b_h)\big),\qquad
\mu_t(\theta) = \tanh(W_\mu h + b_\mu)_t \odot r_{\max},\qquad
\log \sigma_t(\theta) = \operatorname{leakyclamp}_{[-5,\,2]}(W_\sigma h + b_\sigma)_t
$$

$$
s_{t,r}(\theta) = \sum_{k \in \{x, y\}} \log \mathcal{N}\!\big(x_{r,k};\ \mu_{t,k}(\theta),\ \sigma_{t,k}(\theta)\big),
\qquad
\pi_\theta(a_t = r \mid a_{<t}) = \frac{\mathbb{1}[r \notin U_t]\, e^{s_{t,r}(\theta)}}{\sum_{r' \in \mathcal{C} \setminus U_t} e^{s_{t,r'}(\theta)}}
$$

$$
\log \pi_\theta(y) = \sum_{t=1}^{T} \log \pi_\theta(a_t \mid a_{<t})
$$

where $r_{\max}$ is half the span of the core block plus half a cell on each axis, and $\operatorname{leakyclamp}_{[l,u]}(z) = \operatorname{clamp}(z, l, u) + 0.01\,(z - \operatorname{clamp}(z, l, u))$. Since $F$ is fixed, $\theta$ reaches the policy only through $\phi(\theta)$, and step $t$ only through $\phi_t$.

Goal and the exact identity the batch estimates:

$$
J(\theta) = \mathbb{E}_{y \sim \pi_\theta}[R(y)],
\qquad
J(\theta) - J(\theta_{\mathrm{old}}) = \mathbb{E}_{y \sim \pi_{\mathrm{old}}}\!\left[\frac{\pi_\theta(y)}{\pi_{\mathrm{old}}(y)}\big(R(y) - J(\theta_{\mathrm{old}})\big)\right]
$$

Batch estimates (in units of the recent reward spread):

$$
\hat A_i = \frac{R_i - \bar R}{s},\qquad \bar R = \frac{1}{B}\sum_{j=1}^{B} R_j,\qquad s = \operatorname{std}(\mathcal{R}_{\mathrm{recent}})\ \ (\text{population std; if } s = 0 \text{ then } \hat A_i = 0\text{, no step is taken and Adam absorbs a zero gradient})
$$

$$
\rho_i(\theta) = \exp\!\big(\log \pi_\theta(y_i) - \log \pi_{\mathrm{old}}(y_i)\big),
\qquad
L(\theta) = \frac{1}{B}\sum_{i=1}^{B} \rho_i(\theta)\, \hat A_i
$$

$L$ is the unbiased estimate of $\big(J(\theta) - J(\theta_{\mathrm{old}})\big)/s$ up to the batch baseline. The two other estimates of the same quantity:

$$
\hat L_{\mathrm{SN}}(\theta) = \sum_{i=1}^{B} \tilde w_i(\theta)\, \hat A_i,\qquad \tilde w_i(\theta) = \frac{\rho_i(\theta)}{\sum_{j=1}^{B}\rho_j(\theta)}
$$

(consistent, bias of order $1/B$; bounded by $\max_i \hat A_i$, while $L$ is unbounded), and

$$
\hat L_{\mathrm{LCB}}(\theta) = \bar v(\theta) - c\,\frac{S_v(\theta)}{\sqrt{B}},\qquad v_i = \rho_i \hat A_i,\qquad S_v^2 = \frac{1}{B-1}\sum_{i=1}^{B}\big(v_i - \bar v\big)^2
$$

(the estimate minus $c$ of its standard errors; when $S_v = 0$ it is $L$). At $\theta_{\mathrm{old}}$: $L = \hat L_{\mathrm{SN}} = \bar A = 0$ and $\hat L_{\mathrm{LCB}} = -c\,\operatorname{std}_{B-1}(\hat A)/\sqrt{B}$.

Constraint, the KL of the whole placement distribution by the chain rule, exact at every sampled prefix:

$$
D(\theta) = \frac{1}{B}\sum_{i=1}^{B}\sum_{t=1}^{T}\ \sum_{r \notin U_{i,t}} \pi_{\mathrm{old}}(r \mid a_{i,<t}) \log\frac{\pi_{\mathrm{old}}(r \mid a_{i,<t})}{\pi_\theta(r \mid a_{i,<t})}
$$

Each update solves, approximately,

$$
\boxed{\,\max_{\theta}\ \hat L_\star(\theta)\quad \text{subject to}\quad D(\theta) \le \delta\,}
$$

The logged `loss` is $-L(\theta_{\mathrm{new}})$ for every variant; `step_gain`, `step_gains` and `inner_gains` are $L$, and `step_estimator_gain`, `step_estimator_gains` and `inner_estimator_gains` are $\hat L_\star$.

### Optimizer

Write the optimizer function (parameter updating function) of `reinforce`.
Show every relationship between Objective function and Optimizer.

**1. Gradient of the objective.** With $\nabla_\theta \rho_i = \rho_i \nabla_\theta \log\pi_\theta(y_i)$ and every weight held constant (stop-gradient) at the parameters $\theta$:

$$
g_\star(\theta) = \sum_{i=1}^{B} \omega_i(\theta)\, \nabla_\theta \log \pi_\theta(y_i) = \frac{B}{B-1}\,\nabla_\theta \hat L_\star(\theta)
$$

$$
\omega_i^{\mathrm{IS}} = \frac{\rho_i \hat A_i}{B-1},\qquad
\omega_i^{\mathrm{SN}} = \frac{B}{B-1}\,\tilde w_i\,\big(\hat A_i - \hat L_{\mathrm{SN}}\big),\qquad
\omega_i^{\mathrm{LCB}} = \frac{B}{B-1}\, v_i\left(\frac{1}{B} - \frac{c}{\sqrt{B}}\,\frac{v_i - \bar v}{(B-1)\,S_v}\right)
$$

At $\theta_{\mathrm{old}}$, $\omega^{\mathrm{SN}} = \omega^{\mathrm{IS}} = \hat A_i/(B-1)$, the paper's leave-one-out gradient. Inside the walk $\omega_i^{\mathrm{IS}}$ grows with $\rho_i$ without limit, so a sample that has already risen gets more weight in the next inner step; $\omega_i^{\mathrm{SN}}$ shrinks to zero as $\hat L_{\mathrm{SN}}$ approaches $\hat A_i$, so the samples that are better than the current weighted mean and have not yet risen take over; $\omega_i^{\mathrm{LCB}}$ subtracts a term that grows with how far $v_i$ sits above the mean, so raising the samples that already dominate $L$ is penalised. The factor $\frac{B}{B-1}$ is the leave-one-out baseline form. The weights were checked against autograd (error $\le 3 \times 10^{-17}$).

With `alternating_half_batch_walk: true`, inner step $k$ uses only its direction half: $g_\star^{P_k} = \sum_{i \in P_k} \omega_i^{P_k} \nabla_\theta\log\pi_\theta(y_i)$, where $\omega^{P_k}$ is the same formula with $B$ replaced by $|P_k|$ and the sums (and $\hat L_\star$, $\tilde w$) taken over $P_k$; the samples of $Q_k$ get weight 0.

**2a. Adam direction (`direction_rule: adam`, A and B).** Every inner step folds $g_\star$ (with the switch, $g_\star^{P_k}$) into Adam's moments (float64) and steps along

$$
m \leftarrow \beta_1 m + (1-\beta_1)\, g_\star,\qquad
v^{\mathrm{Adam}} \leftarrow \beta_2 v^{\mathrm{Adam}} + (1-\beta_2)\, g_\star^{\odot 2},\qquad
d = \frac{m / (1-\beta_1^{\,n})}{\sqrt{v^{\mathrm{Adam}} / (1-\beta_2^{\,n})} + \epsilon}
$$

**2b. Exact natural-gradient direction (`direction_rule: exact_natural_gradient`, C).** At the current $\theta_k$, with $p_{i,t,r} = \pi_{\theta_k}(r \mid a_{i,<t})$ ($0$ on used routers) and the score derivatives

$$
\frac{\partial s_{t,r}}{\partial \mu_{t,k}} = \frac{x_{r,k} - \mu_{t,k}}{\sigma_{t,k}^2},\qquad
\frac{\partial s_{t,r}}{\partial \log\sigma_{t,k}} = \left(\frac{x_{r,k} - \mu_{t,k}}{\sigma_{t,k}}\right)^{2} - 1,
$$

the Fisher of $D$ in $\phi$ is block diagonal with one exact $4 \times 4$ block per tile,

$$
\mathcal{I}_t = \frac{1}{B}\sum_{i=1}^{B}\left[\sum_{r} p_{i,t,r}\, \nabla_{\phi_t} s_{t,r} \nabla_{\phi_t} s_{t,r}^{\top} - \Big(\sum_{r} p_{i,t,r}\nabla_{\phi_t} s_{t,r}\Big)\Big(\sum_{r} p_{i,t,r}\nabla_{\phi_t} s_{t,r}\Big)^{\!\top}\right]
$$

(equal to the Hessian of the chain-rule KL from $\pi_{\theta_k}$ in $\phi$ at $\phi(\theta_k)$; checked against autograd, error $10^{-15}$). With $g_{\phi} = \nabla_\phi \sum_i \omega_i \log\pi(y_i)$ (the same weights $\omega_i$),

$$
\delta\phi_t = \mathcal{I}_t^{+}\, g_{\phi,t},\qquad
d = M^{+}\,\delta\phi = M^{\top}\big(M M^{\top}\big)^{-1}\delta\phi
$$

with $^{+}$ the Moore–Penrose pseudo-inverse. For $M$ of full row rank this is $d = \mathcal{I}_\theta^{+} g_\theta$ with $\mathcal{I}_\theta = M^{\top}\mathcal{I}_\phi M$ and $g_\theta = M^{\top} g_\phi$: the minimum-norm steepest-ascent direction under the KL metric, computed exactly (no conjugate-gradient approximation, no Adam moments).

**3. Latency schedule $\delta_{\mathrm{sched}}$.** With $W = \operatorname{round}(640 / B)$ updates per window and $\bar\ell_k$ the mean latency of update $k$, after every $W$-th update (from update $2W$ on):

$$
q = \frac{\frac{1}{W}\sum_{k=u-W+1}^{u} \bar\ell_k}{\frac{1}{W}\sum_{k=u-2W+1}^{u-W} \bar\ell_k},\qquad
\delta_{\mathrm{sched}} \leftarrow
\begin{cases}
\min(1.5\,\delta_{\mathrm{sched}},\ \delta_{\max}) & q < 0.99\\
\max(0.5\,\delta_{\mathrm{sched}},\ \delta_{\mathrm{floor}}) & q \ge 1\\
\delta_{\mathrm{sched}} & \text{otherwise}
\end{cases}
\qquad
\boxed{\,\delta = \delta_{\mathrm{sched}}\,}
$$

**4. Inner walk on the same batch.** With $\Delta = \delta / K$, $\theta_0 = \theta_{\mathrm{old}}$, $D_0 = 0$, for $k = 0, \dots, K-1$ (without the switch $P_k = Q_k =$ the whole batch):

$$
d_k = \text{direction (2a or 2b) at } \theta_k \text{ from } g_\star^{P_k},\qquad
\alpha_f = \max\{\alpha \ge 0 : D(\theta_k + \alpha d_k) \le k\Delta + f\Delta\},\quad f \in \{\tfrac18, \tfrac14, \tfrac12, 1\}
$$

$$
\boxed{\,f^\star = \arg\max_f \hat L_\star^{Q_k}(\theta_k + \alpha_f d_k),\qquad
\theta_{k+1} = \theta_k + \alpha_{f^\star} d_k\quad \text{if } \hat L_\star^{Q_k}(\theta_k + \alpha_{f^\star} d_k) > \hat L_\star^{Q_k}(\theta_k),\ \text{otherwise stop}\,}
$$

and $D_{k+1} = D(\theta_{k+1})$; $\hat L_\star^{H}(\theta_0)$ is the estimate at $\rho = 1$ (for $\hat L_{\mathrm{SN}}$ the mean of $\hat A$ over $H$, not 0 for a half). With the switch the direction of step $k$ never comes from the samples that judged step $k-1$'s choice, and the samples that judge step $k$ did not shape its direction. Ties in $f^\star$ go to the smallest $f$. Each $\alpha_f$ is found by doubling or halving from a guess and then bisecting to a relative tolerance of $10^{-3}$, so $D$ meets its target exactly up to that tolerance; the guess for $f = 1$ comes from a probe step of norm $10^{-2}$ assuming $D$ grows with $\alpha^2$, and the guess for $f < 1$ is $\alpha_1\sqrt{f}$. The walk also stops when $d_k = 0$ or $d_k$ is not finite.

**5. Result.** $\theta_{\mathrm{new}}$ is the last accepted $\theta_k$. By construction $D(\theta_{\mathrm{new}}) \le \delta$, and every accepted step raised the estimate on the half that judged it:

- the objective $\hat L_\star$ chooses the direction (through $g_\star^{P_k} \propto \nabla_\theta \hat L_\star^{P_k}$ fed to Adam or to the exact natural gradient) and the length (through $f^\star = \arg\max_f \hat L_\star^{Q_k}$ and the stop rule), on different halves when the switch is on;
- the constraint $D \le \delta = \delta_{\mathrm{sched}}$ bounds the length, and the natural direction of C measures the direction in the same KL;
- with the defaults (`importance_sampled`, `adam`, no switch) the walk is the paper's REINFORCE (only the stop threshold of the first inner step is the computed $\hat L_\star(\theta_{\mathrm{old}}) = \bar A$ instead of the constant 0);
- the next batch is sampled from $\pi_{\theta_{\mathrm{new}}}$, which becomes the next $\pi_{\mathrm{old}}$.
