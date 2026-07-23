# Reference 15: LoRA: Low-Rank Adaptation of Large Language Models
**Authors:** Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen (2021)
**arXiv:** [2106.09685](https://arxiv.org/abs/2106.09685)

### Core Technical Insights
Fine-tuning full parameter sets of multi-billion parameter LLMs is computationally prohibitive. LoRA freezes pre-trained model weights $W_0 \in \mathbb{R}^{d \times k}$ and injects trainable rank decomposition matrices:
$$W = W_0 + \Delta W = W_0 + \frac{\alpha}{r} B A$$
where $B \in \mathbb{R}^{d \times r}, A \in \mathbb{R}^{r \times k}$, and rank $r \ll \min(d, k)$.

During forward passes:
$$h = W_0 x + \Delta W x = W_0 x + \frac{\alpha}{r} B A x$$
LoRA reduces trainable parameters by up to 10,000 times and GPU memory requirements by 3 times without degradation in downstream task performance.
