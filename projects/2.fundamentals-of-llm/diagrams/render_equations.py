import matplotlib.pyplot as plt
import os

os.environ["PATH"] = "/home/fadhil/.TinyTeX/bin/x86_64-linux:/home/fadhil/.local/bin:" + os.environ.get("PATH", "")

base_dir = "/home/fadhil/Documents/Obsidian AI/Obsidian AI/linkedin_post/projects/2.fundamentals-of-llm/diagrams/equations"
os.makedirs(base_dir, exist_ok=True)

plt.style.use('default')
plt.rcParams['text.usetex'] = True
plt.rcParams['font.size'] = 14
plt.rcParams['text.latex.preamble'] = r'\usepackage{amsmath}\usepackage{amssymb}'

equations = [
    ("eq_01_joint_prob.png", r"\[ P(W) = P(w_1, w_2, \dots, w_T) = \prod_{t=1}^T P(w_t \mid w_1, w_2, \dots, w_{t-1}) = \prod_{t=1}^T P(w_t \mid w_{<t}) \]"),
    ("eq_02_softmax.png", r"\[ P_\theta(w_t = k \mid w_{<t}) = \text{Softmax}(\mathbf{z}_t)_k = \frac{\exp(z_{t,k} / \tau)}{\sum_{j=1}^{|V|} \exp(z_{t,j} / \tau)} \]"),
    ("eq_03_clm_loss.png", r"\[ \mathcal{L}_{\text{CLM}}(\theta) = -\frac{1}{|\mathcal{D}|} \sum_{W \in \mathcal{D}} \sum_{t=1}^T \log P_\theta(w_t \mid w_{<t}) \]"),
    ("eq_04_perplexity.png", r"\[ \text{PPL}(W) = \exp\left( -\frac{1}{T} \sum_{t=1}^T \log P_\theta(w_t \mid w_{<t}) \right) = \left( \prod_{t=1}^T \frac{1}{P_\theta(w_t \mid w_{<t})} \right)^{\frac{1}{T}} \]"),
    ("eq_05_topk.png", r"\[ P_{\text{top-}k}(w_t) = \begin{cases} \frac{P_\theta(w_t \mid w_{<t})}{\sum_{v \in V^{(k)}} P_\theta(v \mid w_{<t})} & \text{if } w_t \in V^{(k)} \\ 0 & \text{otherwise} \end{cases} \]"),
    ("eq_06_topp.png", r"\[ \sum_{v \in V^{(p)}} P_\theta(v \mid w_{<t}) \ge p \]"),
    ("eq_07_minp.png", r"\[ V^{(\text{min-}p)} = \{ v \in V \mid P_\theta(v \mid w_{<t}) \ge p_{\text{min}} \cdot \max_{w} P_\theta(w \mid w_{<t}) \} \]"),
    ("eq_08_embedding.png", r"\[ \mathbf{x}_t^{(0)} = E[w_t] \]"),
    ("eq_09_rope_matrix.png", r"\[ \mathbf{R}_{\Theta, m}^{d} \mathbf{x}_m = \text{diag}\left(\mathbf{R}_{\theta_1, m}, \mathbf{R}_{\theta_2, m}, \dots, \mathbf{R}_{\theta_{d/2}, m}\right) \mathbf{x}_m \]"),
    ("eq_10_rope_submatrix.png", r"\[ \mathbf{R}_{\theta_i, m} = \begin{pmatrix} \cos m\theta_i & -\sin m\theta_i \\ \sin m\theta_i & \cos m\theta_i \end{pmatrix}, \quad \theta_i = 10000^{-2(i-1)/d} \]"),
    ("eq_11_rope_inner_product.png", r"\[ \langle \mathbf{R}_{\Theta, m}^{d} \mathbf{q}_m, \mathbf{R}_{\Theta, n}^{d} \mathbf{k}_n \rangle = \mathbf{q}_m^T \mathbf{R}_{\Theta, n-m}^{d} \mathbf{k}_n \]"),
    ("eq_12_qkv_projections.png", r"\[ Q = X W^Q, \quad K = X W^K, \quad V = X W^V \quad (W^Q, W^K, W^V \in \mathbb{R}^{d_{\text{model}} \times d_k}) \]"),
    ("eq_13_attention.png", r"\[ \text{Attention}(Q, K, V) = \text{Softmax}\left( \frac{Q K^T}{\sqrt{d_k}} + M \right) V \]"),
    ("eq_14_mla_latent.png", r"\[ \mathbf{c}_t^{KV} = W^{DKV} \mathbf{h}_t, \quad [\mathbf{k}_t^C; \mathbf{v}_t^C] = W^{UKV} \mathbf{c}_t^{KV} \]"),
    ("eq_15_swiglu.png", r"\[ \text{SwiGLU}(x) = \left( \text{Swish}_{\beta}(x W_g) \odot x W_1 \right) W_2 \]"),
    ("eq_16_swish.png", r"\[ \text{Swish}_{\beta}(x) = x \cdot \sigma(\beta x) = \frac{x}{1 + \exp(-\beta x)} \]"),
    ("eq_17_rmsnorm.png", r"\[ \bar{h}_i = \text{RMSNorm}(h_i) = \frac{h_i}{\text{RMS}(h)} \odot \gamma_i, \quad \text{RMS}(h) = \sqrt{\frac{1}{d} \sum_{j=1}^d h_{i,j}^2 + \epsilon} \]"),
    ("eq_18_moe_gating.png", r"\[ G(x) = \text{Softmax}\left( \text{TopK}\left( x \cdot W_g + \epsilon, k \right) \right) \]"),
    ("eq_19_moe_topk.png", r"\[ \text{TopK}(v, k)_i = \begin{cases} v_i & \text{if } v_i \text{ is within top } k \text{ elements} \\ -\infty & \text{otherwise} \end{cases} \]"),
    ("eq_20_moe_output.png", r"\[ y = \sum_{i \in \text{TopK}(G(x))} G(x)_i \cdot E_i(x) \]"),
    ("eq_21_load_balancing_loss.png", r"\[ \mathcal{L}_{\text{balance}} = \alpha \cdot N \sum_{i=1}^N f_i P_i \]"),
    ("eq_22_expert_fraction.png", r"\[ f_i = \frac{1}{|\mathcal{B}|} \sum_{x \in \mathcal{B}} \mathbb{I}(\text{Expert } i \in \text{TopK}(G(x), k)) \]"),
    ("eq_23_expert_prob.png", r"\[ P_i = \frac{1}{|\mathcal{B}|} \sum_{x \in \mathcal{B}} G(x)_i \]"),
    ("eq_24_z_loss.png", r"\[ \mathcal{L}_z = \frac{1}{|\mathcal{B}|} \sum_{x \in \mathcal{B}} \left( \log \sum_{j=1}^N \exp(z_j(x)) \right)^2 \]"),
    ("eq_25_sft_loss.png", r"\[ \mathcal{L}_{\text{SFT}}(\theta) = -\sum_{i=1}^{|y|} \log P_\theta(y_i \mid x, y_{<i}) \]"),
    ("eq_26_lora.png", r"\[ W = W_0 + \Delta W = W_0 + \frac{\alpha}{r} B A \]"),
    ("eq_27_reward_model_loss.png", r"\[ \mathcal{L}_{RM}(\psi) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma \left( r_\psi(x, y_w) - r_\psi(x, y_l) \right) \right] \]"),
    ("eq_28_ppo_objective.png", r"\[ \max_\theta \mathbb{E}_{(x, y) \sim \pi_\theta} \left[ r_\psi(x, y) - \beta D_{\text{KL}}\left( \pi_\theta(y \mid x) \parallel \pi_{\text{ref}}(y \mid x) \right) \right] \]"),
    ("eq_29_dpo_reward_reparam.png", r"\[ r(x, y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)} \]"),
    ("eq_30_dpo_loss.png", r"\[ \mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma \left( \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right) \right] \]"),
    ("eq_31_grpo_advantage.png", r"\[ A_i = \frac{r_i - \text{mean}(\{r_1, \dots, r_G\})}{\text{std}(\{r_1, \dots, r_G\}) + \epsilon} \]"),
    ("eq_32_grpo_loss.png", r"\[ \mathcal{L}_{\text{GRPO}}(\theta) = \frac{1}{G} \sum_{i=1}^G \left( \min\left( \frac{\pi_\theta(y_i)}{\pi_{\theta_{\text{old}}}(y_i)} A_i, \text{clip}\left(\frac{\pi_\theta(y_i)}{\pi_{\theta_{\text{old}}}(y_i)}, 1-\epsilon, 1+\epsilon\right) A_i \right) - \beta D_{\text{KL}}(\pi_\theta \parallel \pi_{\text{ref}}) \right) \]"),
    ("eq_33_operational_intensity.png", r"\[ \text{Operational Intensity}_{\text{Decode}} = \frac{2 \cdot P \text{ FLOPs}}{2 \cdot P \text{ Bytes}} = 1 \text{ FLOP/Byte} \]"),
    ("eq_34_paged_attention.png", r"\[ \text{BlockTable}(t) = \text{PhysicalBlockID} \]"),
    ("eq_35_flash_attention_rescaling.png", r"\[ m^{(\text{new})} = \max(m^{(\text{prev})}, m^{(\text{block})}), \quad d^{(\text{new})} = d^{(\text{prev})} e^{m^{(\text{prev})} - m^{(\text{new})}} + d^{(\text{block})} e^{m^{(\text{block})} - m^{(\text{new})}} \]"),
    ("eq_36_speculative_acceptance.png", r"\[ P(\text{accept } \hat{y}_i) = \min\left(1, \frac{P_{\text{target}}(\hat{y}_i \mid x, \hat{y}_{<i})}{P_{\text{draft}}(\hat{y}_i \mid x, \hat{y}_{<i})}\right) \]")
]

for idx, (filename, eq_tex) in enumerate(equations, 1):
    fig, ax = plt.subplots(figsize=(8, 1.2), dpi=300)
    fig.patch.set_alpha(0.0)
    ax.patch.set_alpha(0.0)
    ax.axis('off')
    
    ax.text(0.5, 0.5, eq_tex, ha='center', va='center', fontsize=16, color='#111111')
    
    out_path = os.path.join(base_dir, filename)
    plt.savefig(out_path, transparent=True, bbox_inches='tight', pad_inches=0.1, dpi=300)
    plt.close()

print(f"Successfully rendered all {len(equations)} transparent equation PNG images using system LaTeX!")
