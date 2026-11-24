# Formula documentation

## Time of this record

Commit hash of current implementation:

`8aa6549c9430bb153440966e48585c2bb12ab36d` (branch `cycle-level-latency-critic`, from `exact-objective-fixed-radius` at `4369c9a`)

Brief summary and result explaination of this experiment (4-5 lines):

The exact-objective walk of `exact-objective-fixed-radius` ($L$, Adam, $K = 5$, fixed $\delta = 0.07$, no clip) and the fast_sim PPO (joint-ratio clip $\varepsilon_{\mathrm{clip}} = 0.6$) with the link-load critic (`optimizer: reinforce_link_load_critic` and `ppo_link_load_critic`; every rule takes a critic and `<algorithm>_link_load_critic` selects it for grpo, ppo, gspo, tapo, reinforce, prior_work and prior_work_sequential, the bare name keeps the batch mean and standard deviation): a critic $Q(y)$ predicts each placement's latency from its largest XY link load, the routing order and the multicast tree sharing being chosen by a posterior over the run's past evaluations, and the update uses the batch residuals $R_i - Q(y_i)$ plus $M = 1{,}024$ free samples from $\pi_{\mathrm{old}}$ scored only by the critic (a control variate: the expectation stays $J(\theta) - J(\theta_{\mathrm{old}})$, only the variance changes).
Why: on 576 fast_sim-scored placements resampled from the logged policies of seeds 1 and 4 (updates 1–300), the critic calibrated on earlier updates left 34–80% of the within-batch reward variance (within-batch $r$ 0.65–0.82; about 100% left at convergence), the same as an event-driven packet-level model at 24 ms per placement, while a cycle-level replica of the simulator left 0.2–13% but costs 277 ms per placement, about as much as fast_sim. The user chose to run the cheapest critic and to drop the critic idea if it does not help.
Result (case B, seeds 1–15, 400 updates, run at `7863474` with the former config key `latency_critic: link_load`; the same runs without the critic in brackets; the current code repeats the first 3 updates of seed 4 exactly for REINFORCE and to $10^{-7}$ in the loss for PPO, whose batch standard deviation is now taken in float32 like the critic-free PPO). REINFORCE (lab2, `configs/link_load_critic_reinforce_t2a_s1`): 0 trapped seeds [2: seed 4 at 9,540, seed 15 at 9,900; with the critic 7,490 and 7,490], final best mean 7,501 [7,820], worst 7,570 [9,900], 14/15 reached the +2% target 7,548 [8/15] at 10,240–18,816 evaluations, median over all seeds 13,504 [19,904]; median best at update 40 8,410 [9,600], at update 100 7,860 [7,920]; seed 12 found 7,340, below the known best 7,400. PPO (lab1, `configs/link_load_critic_ppo_t2a_s1`): 0 trapped [0], final best mean 7,535 [7,552], 9/15 reached [5/15] at 7,744–11,392 evaluations, median 10,496 [>25,600]; median best at update 40 8,200 [11,400]; seed 13 found 7,350. The critic's within-batch correlation with the simulator (median over updates and seeds, REINFORCE / PPO) was 0.81 / 0.80 in updates 2–50 (residual variance 36% / 37%), 0.65 / 0.24 in updates 51–150 and 0.19 / 0.16 in updates 151–300 (residual variance about 100%), so the gain comes from the early updates where the trapping fork lies. The posterior's top hypothesis was XY routing with shared tree links in 94% / 76% of the updates.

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
| $\delta_{\mathrm{sched}}$ | radius from the latency schedule, starts at `kl_delta`; switched off on this branch (`kl_delta_schedule: false`) |
| $\delta_{\max}$ | `kl_delta_max` $= 0.07$ on this branch |
| $\delta$ | radius applied in this update, fixed at `kl_delta` $= 0.07$ on this branch |
| $\delta_{\mathrm{floor}} = 10^{-6}$ | smallest radius |
| $K$ | `inner_steps` $= 5$ |
| $m, v^{\mathrm{Adam}}$ | Adam's first and second moments (float64), $n$ the number of accumulations so far |
| $\beta_1 = 0.9,\ \beta_2 = 0.999,\ \epsilon = 10^{-8}$ | Adam constants |
| $g_\star(\theta)$ | gradient that the walk feeds to the direction rule |
| $h = (h_{\mathrm{xy}}, h_{\mathrm{tree}})$ | critic hypothesis: X before Y or Y before X routing, and whether a multicast loads each link of its tree once or once per destination |
| $n_f$ | flits of flow $f$: $\sum_{\text{packets}} (\lceil p/32 \rceil + 1)$ over its 512-byte packets of $p$ bytes |
| $\ell_h(y)$ | largest link load of placement $y$ under $h$, in ns of NoC clock |
| $\mathcal{D}_{<u}$ | all evaluated placements of the updates before $u$, with latencies $\lambda_i$ and recency weights $w_i = 2^{-\mathrm{age}_i / 640}$ (age in samples) |
| $\hat a_h, \hat b_h, R^2_h$ | weighted least-squares slope, intercept and coefficient of determination of $\lambda_i$ on $\ell_h(y_i)$ over $\mathcal{D}_{<u}$ |
| $P(h \mid \mathcal{D}_{<u})$ | posterior of $h$ under a uniform prior and a Zellner g-prior with $g = n_{\mathrm{eff}} = \sum_i w_i$ |
| $Q(y)$ | critic reward, $-\sum_h P(h \mid \mathcal{D}_{<u})\,(\hat a_h \ell_h(y) + \hat b_h)$ |
| $M$ | $1{,}024$ (`LINK_LOAD_CRITIC_FREE_SAMPLE_COUNT`) free samples $\tilde y_j \sim \pi_{\mathrm{old}}$ per update, never simulated |
| $\tilde\rho_j(\theta)$ | importance ratio of free sample $\tilde y_j$ |
| $\hat A^{\mathrm{res}}_i, \tilde A_j$ | scaled advantages of the batch residuals and of the free samples' critic rewards |
| $L_{\mathrm{CV}}(\theta)$ | control-variate estimate of the same gain as $L$ |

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

With `optimizer: reinforce_link_load_critic` (this branch) the walk maximizes, from update 2 on, the control-variate estimate instead of $L$:

$$
\ell_h(y) = \tau_{\mathrm{NoC}}\,\max_{e}\ \sum_f n_f\,\big|\{\,e \in \mathcal{T}_{f,h}(y)\,\}\big|,\qquad
\log P(h \mid \mathcal{D}_{<u}) = \mathrm{const} - \frac{n_{\mathrm{eff}} - 1}{2}\log\!\big(1 + n_{\mathrm{eff}}\,(1 - R^2_h)\big),\qquad
Q(y) = -\sum_h P(h \mid \mathcal{D}_{<u})\big(\hat a_h\,\ell_h(y) + \hat b_h\big)
$$

where $\mathcal{T}_{f,h}(y)$ is flow $f$'s XY (or YX) multicast tree, counted once per link when $h_{\mathrm{tree}}$ and once per destination path otherwise, and

$$
\boxed{\,L_{\mathrm{CV}}(\theta) = \frac{1}{B}\sum_{i=1}^{B}\rho_i(\theta)\,\hat A^{\mathrm{res}}_i + \frac{1}{M}\sum_{j=1}^{M}\tilde\rho_j(\theta)\,\tilde A_j,\qquad
\hat A^{\mathrm{res}}_i = \frac{(R_i - Q(y_i)) - \overline{(R - Q)}}{s},\qquad \tilde A_j = \frac{Q(\tilde y_j) - \overline{Q(\tilde y)}}{s}\,}
$$

The critic is fitted on $\mathcal{D}_{<u}$ only, so $Q$ does not depend on the current batch and $\mathbb{E}[L_{\mathrm{CV}}(\theta)] = \mathbb{E}[L(\theta)]$: the term over the batch carries what the critic misses and the free-sample term carries the critic's own landscape with $M \gg B$ samples. $D$ is still taken over the $B$ evaluated samples only. In update 1 (no data yet) the walk uses $L$.

`ppo_link_load_critic` minimizes $-\frac{1}{B}\sum_i \min(\rho_i A_i, \operatorname{clip}(\rho_i, 1 \pm \varepsilon) A_i) - \frac{1}{M}\sum_j \min(\tilde\rho_j \tilde A_j, \operatorname{clip}(\tilde\rho_j, 1 \pm \varepsilon)\tilde A_j)$ over its 5 epochs, with $A_i$ and $\tilde A_j$ as above but divided by the batch reward standard deviation instead of $s$; `approx_kl` is measured on the batch only. The other `_link_load_critic` variants weight each sample's clipped objective, averaged over its steps (GRPO, GSPO, TAPO) or over its tiles and summed over the two axes (prior work), by $1/B$ on the batch and $1/M$ on the free samples, with $A_i$ and $\tilde A_j$ divided by the rule's own reward scale (the batch population standard deviation; for prior work the unbiased one, then clamped to $\pm 10$). The logged `critic_*` statistics describe the posterior used in the update, before the batch is added.

The logged `loss` is $-L(\theta_{\mathrm{new}})$ for every variant (with the critic, $-L_{\mathrm{CV}}$); `step_gain`, `step_gains` and `inner_gains` are $L$, and `step_estimator_gain`, `step_estimator_gains` and `inner_estimator_gains` are $\hat L_\star$.

### Optimizer

Write the optimizer function (parameter updating function) of `reinforce`.
Show every relationship between Objective function and Optimizer.

**1. Gradient of the objective.** With $\nabla_\theta \rho_i = \rho_i \nabla_\theta \log\pi_\theta(y_i)$ and every weight held constant (stop-gradient) at the parameters $\theta$:

$$
g_\star(\theta) = \sum_{i=1}^{B} \omega_i(\theta)\, \nabla_\theta \log \pi_\theta(y_i) = \frac{B}{B-1}\,\nabla_\theta \hat L_\star(\theta)
$$

With the critic the gradient covers the batch and the free samples with $\omega_i = \rho_i \hat A^{\mathrm{res}}_i / (B-1)$ and $\tilde\omega_j = \tilde\rho_j \tilde A_j / (M-1)$.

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

**3. Latency schedule $\delta_{\mathrm{sched}}$ (off on this branch).** With `kl_delta_schedule: true`, with $W = \operatorname{round}(640 / B)$ updates per window and $\bar\ell_k$ the mean latency of update $k$, after every $W$-th update (from update $2W$ on):

$$
q = \frac{\frac{1}{W}\sum_{k=u-W+1}^{u} \bar\ell_k}{\frac{1}{W}\sum_{k=u-2W+1}^{u-W} \bar\ell_k},\qquad
\delta_{\mathrm{sched}} \leftarrow
\begin{cases}
\min(1.5\,\delta_{\mathrm{sched}},\ \delta_{\max}) & q < 0.99\\
\max(0.5\,\delta_{\mathrm{sched}},\ \delta_{\mathrm{floor}}) & q \ge 1\\
\delta_{\mathrm{sched}} & \text{otherwise}
\end{cases}
$$

With `kl_delta_schedule: false` (this branch) $q$ is still computed and logged as `delta_ratio`, but the radius never changes:

$$
\boxed{\,\delta = \texttt{kl\_delta} = 0.07\ \text{in every update}\,}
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
- the constraint $D \le \delta$ ($= 0.07$ on this branch) bounds the length, and the natural direction of C measures the direction in the same KL;
- with the defaults (`importance_sampled`, `adam`, no switch) the walk is the paper's REINFORCE (only the stop threshold of the first inner step is the computed $\hat L_\star(\theta_{\mathrm{old}}) = \bar A$ instead of the constant 0);
- the next batch is sampled from $\pi_{\theta_{\mathrm{new}}}$, which becomes the next $\pi_{\mathrm{old}}$.
