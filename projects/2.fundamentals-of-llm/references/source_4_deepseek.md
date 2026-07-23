# Reference 4: Sparse Mixture-of-Experts & Multi-Head Latent Attention (DeepSeek-V3)
**Authors:** DeepSeek-AI (2024) "DeepSeek-V3 Technical Report"
**arXiv:** [2412.19437](https://arxiv.org/abs/2412.19437)
**Associated Downloaded Figure:**
- `diagrams/deepseek_v3_moe.png` (Figure 2: DeepSeekMoE Architecture with Shared & Routed Experts)

### Summary & Core Technical Insights
DeepSeek-V3 introduces architectural innovations that radically reduce training and inference costs:
1. **Multi-Head Latent Attention (MLA):**
   - Uses low-rank key-value joint compression to dramatically shrink the GPU KV cache overhead during inference without sacrificing performance.

2. **DeepSeekMoE Architecture:**
   - Decouples experts into shared experts (always active for common knowledge) and fine-grained routed experts (dynamically selected via top-$K$ routing).
   - Total Parameters: 671B; Activated Parameters per token: 37B.
   - Auxiliary-loss-free load balancing strategy to avoid degrading model performance.
