# Reference 14: DeepSeekMath & DeepSeek-R1: Group Relative Policy Optimization
**Authors:** Zhihong Shao et al. (2024), DeepSeek-AI (2025)
**arXiv:** [2402.03300](https://arxiv.org/abs/2402.03300), [2501.12948](https://arxiv.org/abs/2501.12948)
**Associated Figures:** `diagrams/grpo_vs_ppo.png`

### Core Technical Insights
Standard PPO requires training a separate critic model $V_\phi(x)$ alongside the actor policy $\pi_\theta(y \mid x)$ to compute advantages $A_t = R_t - V_\phi(x)$, doubling memory footprint during RL alignment.

Group Relative Policy Optimization (GRPO) eliminates the critic model entirely. For each prompt $x$, GRPO samples a group of outputs $\{y_1, y_2, \dots, y_G\}$ from the old policy $\pi_{\theta_{old}}$, evaluates reward scores $\{r_1, r_2, \dots, r_G\}$, and computes normalized advantages relative to the group mean and standard deviation:
$$A_i = \frac{r_i - \text{mean}(\{r_g\})}{\text{std}(\{r_g\})}$$
The policy objective maximizes KL-constrained clipped surrogate rewards:
$$\mathcal{L}_{\text{GRPO}}(\theta) = \mathbb{E} \left[ \frac{1}{G} \sum_{i=1}^G \min\left( \frac{\pi_\theta(y_i \mid x)}{\pi_{\theta_{old}}(y_i \mid x)} A_i, \text{clip}\left(\frac{\pi_\theta(y_i \mid x)}{\pi_{\theta_{old}}(y_i \mid x)}, 1-\epsilon, 1+\epsilon\right) A_i \right) - \beta D_{\text{KL}}(\pi_\theta \parallel \pi_{\text{ref}}) \right]$$
GRPO serves as the backbone alignment engine powering frontier reasoning models such as DeepSeek-R1.
