import matplotlib.pyplot as plt
import numpy as np
import matplotlib.patches as patches
import os

base_dir = "/home/fadhil/Documents/Obsidian AI/Obsidian AI/linkedin_post/projects/2.fundamentals-of-llm/diagrams"
os.makedirs(base_dir, exist_ok=True)

# Set style
plt.style.use('default')
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 10

# -------------------------------------------------------------
# Figure 1: RoPE (Rotary Position Embedding) 2D Rotation
# -------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 6), dpi=300)
ax.set_facecolor('#f8f9fa')
fig.patch.set_facecolor('#ffffff')

# Draw 2D vector rotation
theta = np.pi / 6 # 30 degrees rotation
v_orig = np.array([3.0, 1.5])
rot_matrix = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
v_rot = rot_matrix @ v_orig

# Draw coordinate axes
ax.axhline(0, color='#6c757d', linestyle='--', linewidth=1)
ax.axvline(0, color='#6c757d', linestyle='--', linewidth=1)

# Vectors
ax.quiver(0, 0, v_orig[0], v_orig[1], angles='xy', scale_units='xy', scale=1, color='#1f77b4', label=r'Original Vector $\mathbf{x}_m^{(i)}$', width=0.008)
ax.quiver(0, 0, v_rot[0], v_rot[1], angles='xy', scale_units='xy', scale=1, color='#d62728', label=r'Rotated Vector $\mathbf{R}_{\Theta, m}^{d} \mathbf{x}_m^{(i)}$', width=0.008)

# Arc for angle m*theta_i
arc = patches.Arc((0,0), 2.5, 2.5, angle=0, theta1=np.degrees(np.arctan2(v_orig[1], v_orig[0])), 
                  theta2=np.degrees(np.arctan2(v_rot[1], v_rot[0])), color='#2ca02c', linewidth=2)
ax.add_patch(arc)
ax.text(1.5, 1.2, r'$m \theta_i$', fontsize=14, color='#2ca02c', fontweight='bold')

# Dotted circle path
circle = patches.Circle((0,0), np.linalg.norm(v_orig), fill=False, linestyle=':', color='#abd9e9', linewidth=1.5)
ax.add_patch(circle)

ax.set_xlim(-1, 4)
ax.set_ylim(-1, 4)
ax.set_title("Rotary Position Embedding (RoPE): 2D Subspace Rotation", fontsize=14, fontweight='bold', pad=15)
ax.set_xlabel(r"Dimension $2i$", fontsize=12)
ax.set_ylabel(r"Dimension $2i+1$", fontsize=12)
ax.legend(loc='upper left', frameon=True, facecolor='#ffffff', edgecolor='#cccccc')
ax.grid(True, linestyle=':', alpha=0.6)

plt.tight_layout()
plt.savefig(os.path.join(base_dir, "rope_visualization.png"), dpi=300)
plt.close()

# -------------------------------------------------------------
# Figure 2: Attention Architecture Comparison (MHA vs GQA vs MQA vs MLA)
# -------------------------------------------------------------
fig, axes = plt.subplots(1, 4, figsize=(14, 5), dpi=300)
fig.patch.set_facecolor('#ffffff')

colors = {'Q': '#1f77b4', 'K': '#ff7f0e', 'V': '#2ca02c', 'Latent': '#9467bd'}

titles = [
    "Multi-Head Attention\n(MHA: 8 Q, 8 K, 8 V)",
    "Grouped-Query Attention\n(GQA: 8 Q, 2 K, 2 V)",
    "Multi-Query Attention\n(MQA: 8 Q, 1 K, 1 V)",
    "Multi-Head Latent Attention\n(MLA: Low-Rank Latent)"
]

# MHA
ax = axes[0]
ax.set_facecolor('#f8f9fa')
for i in range(8):
    ax.add_patch(patches.Rectangle((0.1 + i*0.1, 0.7), 0.08, 0.2, color=colors['Q']))
    ax.add_patch(patches.Rectangle((0.1 + i*0.1, 0.4), 0.08, 0.2, color=colors['K']))
    ax.add_patch(patches.Rectangle((0.1 + i*0.1, 0.1), 0.08, 0.2, color=colors['V']))
ax.text(0.5, 0.8, "8 Query Heads", ha='center', fontsize=9, color='white', fontweight='bold')
ax.text(0.5, 0.5, "8 Key Heads", ha='center', fontsize=9, color='white', fontweight='bold')
ax.text(0.5, 0.2, "8 Value Heads", ha='center', fontsize=9, color='white', fontweight='bold')
ax.set_title(titles[0], fontsize=10, fontweight='bold')

# GQA
ax = axes[1]
ax.set_facecolor('#f8f9fa')
for i in range(8):
    ax.add_patch(patches.Rectangle((0.1 + i*0.1, 0.7), 0.08, 0.2, color=colors['Q']))
for i in range(2):
    ax.add_patch(patches.Rectangle((0.15 + i*0.4, 0.4), 0.3, 0.2, color=colors['K']))
    ax.add_patch(patches.Rectangle((0.15 + i*0.4, 0.1), 0.3, 0.2, color=colors['V']))
ax.text(0.5, 0.8, "8 Query Heads", ha='center', fontsize=9, color='white', fontweight='bold')
ax.text(0.5, 0.5, "2 Grouped Keys", ha='center', fontsize=9, color='white', fontweight='bold')
ax.text(0.5, 0.2, "2 Grouped Values", ha='center', fontsize=9, color='white', fontweight='bold')
ax.set_title(titles[1], fontsize=10, fontweight='bold')

# MQA
ax = axes[2]
ax.set_facecolor('#f8f9fa')
for i in range(8):
    ax.add_patch(patches.Rectangle((0.1 + i*0.1, 0.7), 0.08, 0.2, color=colors['Q']))
ax.add_patch(patches.Rectangle((0.15, 0.4), 0.7, 0.2, color=colors['K']))
ax.add_patch(patches.Rectangle((0.15, 0.1), 0.7, 0.2, color=colors['V']))
ax.text(0.5, 0.8, "8 Query Heads", ha='center', fontsize=9, color='white', fontweight='bold')
ax.text(0.5, 0.5, "1 Single Key Head", ha='center', fontsize=9, color='white', fontweight='bold')
ax.text(0.5, 0.2, "1 Single Value Head", ha='center', fontsize=9, color='white', fontweight='bold')
ax.set_title(titles[2], fontsize=10, fontweight='bold')

# MLA
ax = axes[3]
ax.set_facecolor('#f8f9fa')
for i in range(8):
    ax.add_patch(patches.Rectangle((0.1 + i*0.1, 0.7), 0.08, 0.2, color=colors['Q']))
ax.add_patch(patches.Rectangle((0.2, 0.2), 0.6, 0.4, color=colors['Latent']))
ax.text(0.5, 0.8, "8 Query Heads", ha='center', fontsize=9, color='white', fontweight='bold')
ax.text(0.5, 0.4, "Compressed KV Latent\n$c_t^{KV}$ Vector", ha='center', va='center', fontsize=9, color='white', fontweight='bold')
ax.set_title(titles[3], fontsize=10, fontweight='bold')

for ax in axes:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

plt.suptitle("Architectural Spectrum of Attention Key-Value Cache Compression", fontsize=13, fontweight='bold', y=1.03)
plt.tight_layout()
plt.savefig(os.path.join(base_dir, "gqa_mqa_mha_comparison.png"), dpi=300)
plt.close()

# -------------------------------------------------------------
# Figure 3: GRPO vs PPO Paradigm
# -------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), dpi=300)
fig.patch.set_facecolor('#ffffff')

# PPO Pipeline
ax1.set_facecolor('#f8f9fa')
ax1.set_title("Standard PPO (Dual Network Architecture)", fontsize=11, fontweight='bold')
ax1.add_patch(patches.FancyBboxPatch((0.1, 0.65), 0.8, 0.25, boxstyle="round,pad=0.03", fc="#e3f2fd", ec="#1565c0", lw=2))
ax1.text(0.5, 0.775, "Actor Policy Model $\pi_\theta(y \mid x)$\n(Generates Output $y$)", ha="center", va="center", fontsize=10, fontweight="bold")

ax1.add_patch(patches.FancyBboxPatch((0.1, 0.1), 0.8, 0.25, boxstyle="round,pad=0.03", fc="#ffebee", ec="#c62828", lw=2))
ax1.text(0.5, 0.225, "Critic Value Model $V_\phi(x)$\n(Estimates Expected Baseline)", ha="center", va="center", fontsize=10, fontweight="bold")
ax1.text(0.5, 0.48, "Advantage $A_t = R_t - V_\phi(x)$", ha="center", va="center", fontsize=10, color="#d32f2f", fontweight="bold")
ax1.axis('off')

# GRPO Pipeline
ax2.set_facecolor('#f8f9fa')
ax2.set_title("Group Relative Policy Optimization (GRPO)", fontsize=11, fontweight='bold')
ax2.add_patch(patches.FancyBboxPatch((0.1, 0.65), 0.8, 0.25, boxstyle="round,pad=0.03", fc="#e3f2fd", ec="#1565c0", lw=2))
ax2.text(0.5, 0.775, "Actor Policy Model $\pi_\theta$\n(Generates Group $\{y_1, y_2, \dots, y_G\}$)", ha="center", va="center", fontsize=10, fontweight="bold")

ax2.add_patch(patches.FancyBboxPatch((0.1, 0.1), 0.8, 0.35, boxstyle="round,pad=0.03", fc="#e8f5e9", ec="#2e7d32", lw=2))
ax2.text(0.5, 0.275, "Group Relative Advantage\n$A_i = \\frac{r_i - \\text{mean}(\\{r_g\\})}{\\text{std}(\\{r_g\\})}$\n(No Separate Critic Model Required!)", ha="center", va="center", fontsize=9, fontweight="bold")
ax2.axis('off')

plt.suptitle("Policy Optimization Paradigms: PPO with Learned Critic vs. GRPO Group Normalization", fontsize=13, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(base_dir, "grpo_vs_ppo.png"), dpi=300)
plt.close()

# -------------------------------------------------------------
# Figure 4: PagedAttention Memory Allocation
# -------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), dpi=300)
fig.patch.set_facecolor('#ffffff')

# Traditional Contiguous Allocation
ax1.set_facecolor('#f8f9fa')
ax1.set_title("Traditional Contiguous Allocation (Severe Fragmentation & Pre-allocation Waste)", fontsize=11, fontweight='bold')
ax1.add_patch(patches.Rectangle((0.05, 0.3), 0.3, 0.4, color='#bbdefb', ec='#1976d2', lw=2, label="Used Tokens"))
ax1.add_patch(patches.Rectangle((0.35, 0.3), 0.55, 0.4, color='#ffcdd2', ec='#d32f2f', lw=2, hatch='//', label="Reserved Unused Memory (Internal Fragmentation)"))
ax1.text(0.2, 0.5, "Prompt + Generated\nTokens", ha='center', va='center', fontsize=9, fontweight='bold')
ax1.text(0.625, 0.5, "Wasted Pre-allocated Space\n(Max Context Limit Reserved)", ha='center', va='center', fontsize=9, color='#b71c1c', fontweight='bold')
ax1.set_xlim(0, 1)
ax1.set_ylim(0, 1)
ax1.axis('off')

# PagedAttention
ax2.set_facecolor('#f8f9fa')
ax2.set_title("PagedAttention Non-Contiguous Block Allocation (Zero Waste, Dynamic Paging)", fontsize=11, fontweight='bold')
block_colors = ['#c8e6c9', '#bbdefb', '#d1c4e9', '#ffe0b2']
for i in range(8):
    color = block_colors[i % 4]
    ax2.add_patch(patches.Rectangle((0.05 + i*0.11, 0.3), 0.09, 0.4, color=color, ec='#388e3c', lw=1.5))
    ax2.text(0.095 + i*0.11, 0.5, f"Block {i}", ha='center', va='center', fontsize=8, fontweight='bold')
ax2.text(0.94, 0.5, "Dynamic\nPhysical\nBlocks", ha='center', va='center', fontsize=8, fontweight='bold', color='#2e7d32')
ax2.set_xlim(0, 1)
ax2.set_ylim(0, 1)
ax2.axis('off')

plt.suptitle("KV Cache Virtual Memory Management: Contiguous Reservation vs. PagedAttention", fontsize=13, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(base_dir, "paged_attention_memory.png"), dpi=300)
plt.close()

# -------------------------------------------------------------
# Figure 5: FlashAttention SRAM Tiling
# -------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), dpi=300)
fig.patch.set_facecolor('#ffffff')

# Standard Attention HBM
ax1.set_facecolor('#f8f9fa')
ax1.set_title("Standard Attention (High Memory IO Bottleneck)", fontsize=11, fontweight='bold')
ax1.add_patch(patches.Rectangle((0.1, 0.6), 0.8, 0.3, color='#e0e0e0', ec='#424242', lw=2))
ax1.text(0.5, 0.75, "GPU HBM (High Bandwidth Memory)\nSlow Reads/Writes of $N \\times N$ Attention Matrix $S, P$", ha='center', va='center', fontsize=9, fontweight='bold')
ax1.add_patch(patches.Rectangle((0.2, 0.1), 0.6, 0.3, color='#fff9c4', ec='#fbc02d', lw=2))
ax1.text(0.5, 0.25, "GPU SRAM (On-Chip Memory)\nLimited Size", ha='center', va='center', fontsize=9, fontweight='bold')
ax1.annotate("", xy=(0.5, 0.4), xytext=(0.5, 0.6), arrowprops=dict(arrowstyle="<->", color="red", lw=2.5))
ax1.text(0.52, 0.5, "Frequent $O(N^2)$ Reads/Writes", color="red", fontsize=8, fontweight="bold")
ax1.set_xlim(0, 1)
ax1.set_ylim(0, 1)
ax1.axis('off')

# FlashAttention SRAM Tiling
ax2.set_facecolor('#f8f9fa')
ax2.set_title("FlashAttention (SRAM Tiling & Tiling Fusion)", fontsize=11, fontweight='bold')
ax2.add_patch(patches.Rectangle((0.1, 0.6), 0.8, 0.3, color='#e0e0e0', ec='#424242', lw=2))
ax2.text(0.5, 0.75, "GPU HBM\nOnly Loads Blocks of $Q, K, V$ and Stores Final Output $O$", ha='center', va='center', fontsize=9, fontweight='bold')
ax2.add_patch(patches.Rectangle((0.2, 0.1), 0.6, 0.3, color='#c8e6c9', ec='#388e3c', lw=2))
ax2.text(0.5, 0.25, "GPU SRAM (On-Chip)\nComputes Softmax Incrementally\nvia Tiling Blocks ($B_r \\times B_c$)", ha='center', va='center', fontsize=9, fontweight='bold')
ax2.annotate("", xy=(0.5, 0.4), xytext=(0.5, 0.6), arrowprops=dict(arrowstyle="<->", color="green", lw=2.5))
ax2.text(0.52, 0.5, "Fused Sub-block Tiling ($O(N)$ HBM IO)", color="green", fontsize=8, fontweight="bold")
ax2.set_xlim(0, 1)
ax2.set_ylim(0, 1)
ax2.axis('off')

plt.suptitle("Hardware-Aware Execution: Standard Attention vs. FlashAttention Tiling", fontsize=13, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(base_dir, "flash_attention_tiling.png"), dpi=300)
plt.close()

print("All 5 academic figures successfully generated and saved to:", base_dir)
