# Formula documentation

## Time of this record

> Commit hash of current implementation:

`ede44fab69887e7daf59f6346c0c3c5adac0eb8d` (`main`)

## Summary and result explaination of this experiment

The exact-objective walk of `exact-objective-fixed-radius` ($L$, Adam, $K = 5$, fixed $\delta = 0.07$, no clip) and the fast_sim PPO (joint-ratio clip $\varepsilon_{\mathrm{clip}} = 0.6$) with the link-load critic (`optimizer: reinforce_link_load_critic` and `ppo_link_load_critic`; every rule takes a critic and `<algorithm>_link_load_critic` selects it for grpo, ppo, gspo, tapo, reinforce, prior_work and prior_work_sequential, the bare name keeps the batch mean and standard deviation): a critic $Q(y)$ predicts each placement's latency from its largest XY link load, the routing order and the multicast tree sharing being chosen by a posterior over the run's past evaluations, and the update uses the batch residuals $R_i - Q(y_i)$ plus $M = 1{,}024$ free samples from $\pi_{\mathrm{old}}$ scored only by the critic (a control variate: the expectation stays $J(\theta) - J(\theta_{\mathrm{old}})$, only the variance changes).
Why: on 576 fast_sim-scored placements resampled from the logged policies of seeds 1 and 4 (updates 1–300), the critic calibrated on earlier updates left 34–80% of the within-batch reward variance (within-batch $r$ 0.65–0.82; about 100% left at convergence), the same as an event-driven packet-level model at 24 ms per placement, while a cycle-level replica of the simulator left 0.2–13% but costs 277 ms per placement, about as much as fast_sim. The user chose to run the cheapest critic and to drop the critic idea if it does not help.
Result (case B, seeds 1–15, 400 updates, run at `1a110a3` with the former config key `latency_critic: link_load`; the same runs without the critic in brackets; the current code repeats the first 3 updates of seed 4 exactly for REINFORCE and to $10^{-7}$ in the loss for PPO, whose batch standard deviation is now taken in float32 like the critic-free PPO). REINFORCE (lab2, `configs/link_load_critic_reinforce_t2a_s1`): 0 trapped seeds [2: seed 4 at 9,540, seed 15 at 9,900; with the critic 7,490 and 7,490], final best mean 7,501 [7,820], worst 7,570 [9,900], 14/15 reached the +2% target 7,548 [8/15] at 10,240–18,816 evaluations, median over all seeds 13,504 [19,904]; median best at update 40 8,410 [9,600], at update 100 7,860 [7,920]; seed 12 found 7,340, below the known best 7,400. PPO (lab1, `configs/link_load_critic_ppo_t2a_s1`): 0 trapped [0], final best mean 7,535 [7,552], 9/15 reached [5/15] at 7,744–11,392 evaluations, median 10,496 [>25,600]; median best at update 40 8,200 [11,400]; seed 13 found 7,350. The critic's within-batch correlation with the simulator (median over updates and seeds, REINFORCE / PPO) was 0.81 / 0.80 in updates 2–50 (residual variance 36% / 37%), 0.65 / 0.24 in updates 51–150 and 0.19 / 0.16 in updates 151–300 (residual variance about 100%), so the gain comes from the early updates where the trapping fork lies. The posterior's top hypothesis was XY routing with shared tree links in 94% / 76% of the updates.
Result for every optimizer (cases A, B, C; seeds 1–15, 400 updates; `configs/link_load_critic_<optimizer>_<t1a|t2a|t1dense>_s1`; the REINFORCE and PPO critic runs used the code of `1a110a3`, the other critic variants ran at `3bac126`). Each cell is seeds that reached the +2% target and the median evaluations to it over all seeds, with the critic first and the same optimizer without the critic in brackets (REINFORCE: the exact fixed-radius walk without the critic; the others: the paper runs, prior_work with 7 seeds):

| optimizer | A (target 10,934) | B (target 7,548) | C (target 12,495) |
|---|---|---|---|
| REINFORCE | 15/15, 6,336 [15/15, 7,104] | 14/15, 13,504 [8/15, 19,904] | 10/15, 15,360 [11/15, 14,080] |
| PPO | 15/15, 4,928 [14/15, 6,720] | 9/15, 10,496 [9/15, 14,464] | 6/15, >25,600 [7/15, >25,600] |
| GRPO | 15/15, 7,168 [15/15, 7,936] | 11/15, 13,120 [9/15, 20,288] | 8/15, 17,984 [12/15, 13,824] |
| GSPO | 14/15, 5,120 [15/15, 6,400] | 10/15, 10,688 [8/15, 17,024] | 9/15, 11,456 [11/15, 11,968] |
| TAPO | 15/15, 5,440 [15/15, 6,976] | 10/15, 10,176 [8/15, 15,616] | 9/15, 12,352 [10/15, 14,272] |
| prior_work_sequential | 0/15 [0/15] | 0/15 [0/15] | 1/15 [1/15] |
| prior_work | 0/15 [0/7] | 0/15 [0/7] | 0/15 [0/7] |

On case B every rule except the prior work ones improves, and the seeds trapped above 8,140 drop to 0 for REINFORCE (from 2), GSPO (from 2) and TAPO (from 2). On case A every rule reaches the target 10–27% sooner. On case C the critic does not help: 42/75 seeds reach the target against 51/75 without it, with the same final best means within 60 ns. The prior work rules stay trapped with or without the critic. At the best placements found, the largest XY tree link load is 95%, 89% and 77% of the latency on A, B and C, so the single link-load feature explains C least.

## Variables
> Write variables and their meaning/definitions here

| Symbol | Meaning |
|---|---|
| $\theta$ | policy parameters |
| $y = (a_1, \dots, a_T)$ | a placement: core router $a_t$ of compute tile $t$, tiles in a fixed step order |
| $x_r$ | grid position of core router $r$, measured from the centre of the core block |
| $\mu_t(\theta), \sigma_t(\theta)$ | mean and standard deviation of tile $t$'s Gaussian over the grid, from an MLP on the tile features |
| $\pi_\theta, \pi_{\mathrm{old}}$ | the policy, and the policy that sampled the current batch |
| $R(y)$ | reward, $-$latency in ns from the simulator |
| $B$ | evaluated samples $y_i$ per update (64), rewards $R_i$ |
| $M$ | free samples $\tilde y_j \sim \pi_{\mathrm{old}}$ per update, scored only by the critic ($0$ without a critic, $1{,}024$ with the link-load critic) |
| $\rho(y) = \pi_\theta(y) / \pi_{\mathrm{old}}(y)$ | placement ratio; $\rho_i = \rho(y_i)$, $\tilde\rho_j = \rho(\tilde y_j)$ |
| $s$ | population standard deviation of the latest $\max(B, 64)$ rewards |
| $Q(y)$ | critic reward; $Q \equiv 0$ for the batch-mean baseline |
| $A_i, \tilde A_j$ | scaled advantages of the evaluated and the free samples |
| $D(\theta)$ | chain-rule KL from $\pi_{\mathrm{old}}$ to $\pi_\theta$ on the $B$ evaluated samples |
| $\delta, K, \Delta$ | KL radius of the update, inner steps ($5$), $\Delta = \delta / K$ |
| $h$ | critic hypothesis: X-before-Y or Y-before-X routing, and whether a multicast loads each tree link once or once per destination |
| $n_f$ | flits of flow $f$ |
| $\ell_h(y)$ | largest link load of $y$ under $h$, in ns of NoC clock |
| $\mathcal{D}$ | all evaluated placements of earlier updates, latencies $\lambda_i$, weights $w_i = 2^{-\mathrm{age}_i/640}$ (age in samples), $n_{\mathrm{eff}} = \sum_i w_i$ |
| $\hat a_h, \hat b_h, R^2_h$ | weighted least-squares fit of $\lambda_i$ on $\ell_h(y_i)$ over $\mathcal{D}$ |

## Formula

### Objective function

> Write the objective function of `reinforce`.

Policy:

$$
\pi_\theta(a_t = r \mid a_{<t}) = \frac{\mathbb{1}[r \notin a_{<t}]\, \mathcal{N}(x_r;\, \mu_t, \sigma_t^2)}{\sum_{r' \notin a_{<t}} \mathcal{N}(x_{r'};\, \mu_t, \sigma_t^2)},
\qquad
\pi_\theta(y) = \prod_{t=1}^{T} \pi_\theta(a_t \mid a_{<t})
$$

Critic (link-load; fitted on $\mathcal{D}$ only, so it does not depend on the current batch):

$$
\ell_h(y) = \tau_{\mathrm{NoC}} \max_{e} \sum_f n_f\, c_{f,h}(e; y),
\qquad
P(h \mid \mathcal{D}) \propto \big(1 + n_{\mathrm{eff}}(1 - R^2_h)\big)^{-\frac{n_{\mathrm{eff}} - 1}{2}},
\qquad
Q(y) = -\sum_h P(h \mid \mathcal{D})\big(\hat a_h\, \ell_h(y) + \hat b_h\big)
$$

where $c_{f,h}(e; y)$ counts how often flow $f$'s XY (or YX) multicast uses link $e$ under $h$. In update 1 ($\mathcal{D}$ empty), and in any group whose measured rewards are all equal, the link-load critic acts as the baseline (zero advantages, $M = 0$); the group is still added to $\mathcal{D}$.

Advantages and objective:

$$
A_i = \frac{(R_i - Q(y_i)) - \overline{(R - Q)}}{s},
\qquad
\tilde A_j = \frac{Q(\tilde y_j) - \overline{Q(\tilde y)}}{s}
$$

$$
\boxed{\,\max_\theta\ L(\theta) = \frac{1}{B}\sum_{i=1}^{B} \rho_i(\theta)\, A_i + \frac{1}{M}\sum_{j=1}^{M} \tilde\rho_j(\theta)\, \tilde A_j
\quad \text{subject to} \quad
D(\theta) = \frac{1}{B}\sum_{i=1}^{B}\sum_{t=1}^{T} \mathrm{KL}\big(\pi_{\mathrm{old}}(\cdot \mid a_{i,<t})\, \big\|\, \pi_\theta(\cdot \mid a_{i,<t})\big) \le \delta\,}
$$

(the second sum is absent when $M = 0$). With $J(\theta) = \mathbb{E}_{\pi_\theta}[R]$, $L$ estimates $\big(J(\theta) - J(\theta_{\mathrm{old}})\big)/s$ without bias up to the batch means, for any $Q$ fitted on past data; the critic only lowers the variance.

The other rules use the same samples and weights: `<algorithm>_link_load_critic` replaces $\rho_i A_i$ by each rule's clipped per-sample term (averaged over steps for GRPO, GSPO and TAPO, over tiles and summed over the two axes for prior work), weights it by $1/B$ and $1/M$, and takes $s$ as the batch population standard deviation (prior work: the unbiased one, then clamped to $\pm 10$).

### Optimizer

> Write the optimizer function (parameter updating function) of `reinforce`. Show every relationship between Objective function and Optimizer.

**1. Gradient** (weights held constant at the current $\theta$):

$$
g(\theta) = \sum_{i=1}^{B} \frac{\rho_i A_i}{B - 1}\, \nabla_\theta \log \pi_\theta(y_i) + \sum_{j=1}^{M} \frac{\tilde\rho_j \tilde A_j}{M - 1}\, \nabla_\theta \log \pi_\theta(\tilde y_j)
$$

the leave-one-out form of $\nabla_\theta L$.

**2. Direction** (Adam, moments in float64, $n$ accumulations so far, $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$):

$$
m \leftarrow \beta_1 m + (1 - \beta_1)\, g,\qquad
v \leftarrow \beta_2 v + (1 - \beta_2)\, g^{\odot 2},\qquad
d = \frac{m / (1 - \beta_1^{\,n})}{\sqrt{v / (1 - \beta_2^{\,n})} + \epsilon}
$$

**3. Inner walk on the same batch.** From $\theta_0 = \theta_{\mathrm{old}}$, for $k = 0, \dots, K - 1$, with $d_k$ the direction at $\theta_k$:

$$
\alpha_f = \max\{\alpha \ge 0 : D(\theta_k + \alpha d_k) \le (k + f)\Delta\},\quad f \in \{\tfrac18, \tfrac14, \tfrac12, 1\},
\qquad
\boxed{\,f^\star = \arg\max_f L(\theta_k + \alpha_f d_k),\quad
\theta_{k+1} = \theta_k + \alpha_{f^\star} d_k \ \text{ if } L(\theta_k + \alpha_{f^\star} d_k) > L(\theta_k),\ \text{otherwise stop}\,}
$$

Each $\alpha_f$ is bracketed and bisected to a relative tolerance of $10^{-3}$; the walk also stops when $d_k = 0$ or is not finite.

**4. Radius.** With `kl_delta_schedule: false`, $\delta = $ `kl_delta` in every update. With `kl_delta_schedule: true` (the paper), after every $W = \operatorname{round}(640/B)$ updates, with $q$ the mean latency of the last $W$ updates over that of the $W$ before:

$$
\delta \leftarrow
\begin{cases}
\min(1.5\,\delta,\ \delta_{\max}) & q < 0.99\\
\max(0.5\,\delta,\ 10^{-6}) & q \ge 1\\
\delta & \text{otherwise}
\end{cases}
$$

**5. Result.** $\theta_{\mathrm{new}}$ is the last accepted $\theta_k$, so $D(\theta_{\mathrm{new}}) \le \delta$ and every accepted step raised $L$. $L$ sets the direction (through $g$ into Adam) and the length (through $f^\star$ and the stop rule); $D \le \delta$ bounds the length. The next batch is sampled from $\pi_{\theta_{\mathrm{new}}}$. The logged `loss` is $-L(\theta_{\mathrm{new}})$, and `step_gain`, `step_gains` and `inner_gains` are values of $L$.
