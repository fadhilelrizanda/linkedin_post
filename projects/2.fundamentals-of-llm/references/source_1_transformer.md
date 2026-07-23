# Reference 1: Attention Is All You Need (Transformer Architecture)
**Authors:** Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser, Illia Polosukhin (2017)
**arXiv:** [1706.03762](https://arxiv.org/abs/1706.03762)
**Associated Downloaded Figures:**
- `diagrams/transformer_architecture.png` (Figure 1: Transformer Model Architecture)
- `diagrams/attention_mechanism.png` (Figure 2: Scaled Dot-Product Attention & Multi-Head Attention)

### Summary & Core Technical Insights
The Transformer model discards recurrent and convolutional structures entirely in favor of self-attention mechanisms. Modern decoder-only Large Language Models rely on the Transformer decoder stack with causal masking.

Key mathematical formulations:
1. **Scaled Dot-Product Attention:**
   $$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$
   where $Q$, $K$, and $V$ are Query, Key, and Value matrices derived from input projections, and $d_k$ is the dimensionality of the key vectors.

2. **Multi-Head Attention (MHA):**
   $$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \dots, \text{head}_h)W^O$$
   $$\text{head}_i = \text{Attention}(Q W_i^Q, K W_i^K, V W_i^V)$$
   MHA allows the model to jointly attend to information from different representation subspaces at different positions.
