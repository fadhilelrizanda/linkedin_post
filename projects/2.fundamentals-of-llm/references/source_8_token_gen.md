# Reference 8: Tokenization & Rotary Positional Embeddings (RoPE)
**Authors:** Jianlin Su et al. (2021/2024) "RoFormer: Enhanced Transformer with Rotary Position Embedding"
**arXiv:** 2104.09864

### Summary & Core Technical Insights
1. **Tokenization:**
   - Subword tokenization via Byte-Pair Encoding (BPE) or WordPiece.
   - Converts raw strings into discrete token IDs mapped to dense embedding vectors $E \in \mathbb{R}^{V \times d_{\text{model}}}$.

2. **Rotary Position Embedding (RoPE):**
   - Encodes positional information by multiplying Query and Key representations by a complex rotation matrix:
     $$R_{\Theta, m}^d q_m = \begin{pmatrix} \cos m\theta_1 & -\sin m\theta_1 \\ \sin m\theta_1 & \cos m\theta_1 \end{pmatrix} \begin{pmatrix} q_{m,1} \\ q_{m,2} \end{pmatrix}$$
   - Preserves relative token distances naturally and scales smoothly to extended context lengths.
