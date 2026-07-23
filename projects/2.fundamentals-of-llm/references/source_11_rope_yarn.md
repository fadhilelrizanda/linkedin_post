# Reference 11: RoFormer and YaRN (Rotary Positional Encodings & Context Scaling)
**Authors:** Jianlin Su et al. (2024), Bowen Peng et al. (2023)
**arXiv:** [2104.09864](https://arxiv.org/abs/2104.09864), [2309.00071](https://arxiv.org/abs/2309.00071)
**Associated Figures:** `diagrams/rope_visualization.png`

### Core Technical Insights
Rotary Position Embedding (RoPE) encodes relative positional information by multiplying query and key vectors by an orthogonal rotation matrix operating on 2D two-dimensional subspaces:
$$\mathbf{R}_{\Theta, m}^{d} \mathbf{x}_m = \text{diag}\left(\mathbf{R}_{\theta_1, m}, \mathbf{R}_{\theta_2, m}, \dots, \mathbf{R}_{\theta_{d/2}, m}\right) \mathbf{x}_m$$
Where $\mathbf{R}_{\theta_i, m} = \begin{pmatrix} \cos m\theta_i & -\sin m\theta_i \\ \sin m\theta_i & \cos m\theta_i \end{pmatrix}$ and $\theta_i = 10000^{-2(i-1)/d}$.

YaRN (Yet Another RoPE Extension) extends context windows beyond pre-training limits by applying localized frequency scaling across high and low frequency dimensions, preserving high-frequency resolution while stretching low-frequency position bounds.
