# Reference 9: Direct Preference Optimization (DPO)
**Authors:** Rafael Rafailov, Archit Sharma, Eric Mitchell, Stefano Ermon, Christopher D. Manning, Chelsea Finn (2023)
**arXiv:** [2305.18290](https://arxiv.org/abs/2305.18290)
**Associated Downloaded Figure:**
- `diagrams/dpo_vs_rlhf_pipeline.png` (Figure 1: Direct Preference Optimization vs RLHF Alignment Pipeline)

### Summary & Core Technical Insights
Direct Preference Optimization (DPO) simplifies preference alignment by eliminating the need for a separate reward model and reinforcement learning optimization loop.

1. **Mathematical Derivation:**
   - DPO reparameterizes the reward function using the policy $\pi_\theta$ relative to a reference model $\pi_{\text{ref}}$:
     $$r(x, y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$$
2. **DPO Loss Function:**
   $$\mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma \left( \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right) \right]$$
   where $y_w$ is the preferred response and $y_l$ is the dispreferred response.
