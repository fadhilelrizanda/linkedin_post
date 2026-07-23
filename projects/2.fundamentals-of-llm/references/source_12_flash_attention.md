# Reference 12: FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness
**Authors:** Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, Christopher Ré (2022, 2023, 2024)
**arXiv:** [2205.14135](https://arxiv.org/abs/2205.14135), [2307.08691](https://arxiv.org/abs/2307.08691)
**Associated Figures:** `diagrams/flash_attention_tiling.png`

### Core Technical Insights
Standard Attention requires writing the intermediate $N \times N$ attention weight matrix $S = Q K^T$ and Softmax matrix $P = \text{softmax}(S)$ to slow High Bandwidth Memory (HBM), resulting in $O(N^2)$ memory reads/writes.

FlashAttention restructures the attention computation into fused sub-block matrix multiplications loaded directly into fast GPU SRAM. By applying online Softmax rescaling:
$$m^{(new)} = \max(m^{(prev)}, m^{(block)}), \quad d^{(new)} = d^{(prev)} e^{m^{(prev)} - m^{(new)}} + d^{(block)} e^{m^{(block)} - m^{(new)}}$$
FlashAttention computes exact Attention without storing $O(N^2)$ intermediate matrices in HBM, reducing memory overhead to $O(N)$ and accelerating wall-clock execution by $2\times - 4\times$.
