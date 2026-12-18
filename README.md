# core-placement-reinforce

Places the compute tiles of a layer group on chiplet cores with reinforcement learning.

```math
\boxed{\,\max_\theta\ L(\theta) = \frac{1}{B}\sum_{i=1}^{B} \rho_i(\theta)\, A_i + \frac{1}{M}\sum_{j=1}^{M} \tilde\rho_j(\theta)\, \tilde A_j
\quad \text{subject to} \quad
D(\theta) = \frac{1}{B}\sum_{i=1}^{B}\sum_{t=1}^{T} \mathrm{KL}\big(\pi_{\mathrm{old}}(\cdot \mid a_{i,\lt t})\, \big\|\, \pi_\theta(\cdot \mid a_{i,\lt t})\big) \le \delta\,}
```
