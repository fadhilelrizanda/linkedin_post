import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import matplotlib.patches as patches
import matplotlib.font_manager as fm

# Absolute paths for fonts & output
BASE_DIR = "/home/fadhil/Documents/Obsidian AI/Obsidian AI/linkedin_post/projects/2.fundamentals-of-llm/diagrams"
FONTS_DIR = "/home/fadhil/Documents/Obsidian AI/Obsidian AI/linkedin_post/shared_assets/fonts"
FONT_REG_PATH = os.path.join(FONTS_DIR, "Montserrat-Regular.ttf")
FONT_BOLD_PATH = os.path.join(FONTS_DIR, "Montserrat-Bold.ttf")

try:
    font_regular_plt = fm.FontProperties(fname=FONT_REG_PATH)
    font_bold_plt = fm.FontProperties(fname=FONT_BOLD_PATH)
except Exception:
    font_regular_plt = fm.FontProperties(family='sans-serif')
    font_bold_plt = fm.FontProperties(family='sans-serif', weight='bold')

plt.style.use('dark_background')

# Color Palette
BG_COLOR = '#0b0f19'
CARD_BG = '#131b2e'
TEXT_COLOR = '#e2e8f0'
TEXT_MUTED = '#94a3b8'

CYAN = '#00f3ff'     # Architecture & Inputs
PURPLE = '#a855f7'   # MoE & Attention
GREEN = '#10b981'    # Alignment & Training
AMBER = '#f59e0b'    # Serving & Systems
WHITE = '#ffffff'

def draw_card(ax, x, y, w, h, title, subtitle="", border_color=CYAN, bg_color=CARD_BG):
    """Draws a sleek card box with rounded corners and header accent."""
    rect = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.03,rounding_size=0.15",
        facecolor=bg_color,
        edgecolor=border_color,
        linewidth=1.8,
        zorder=2
    )
    ax.add_patch(rect)
    
    # Title text
    ax.text(
        x + 0.15, y + h - 0.25, title,
        color=border_color, fontsize=11, fontproperties=font_bold_plt,
        ha='left', va='top', zorder=4
    )
    if subtitle:
        ax.text(
            x + 0.15, y + h - 0.5, subtitle,
            color=TEXT_MUTED, fontsize=8.5, fontproperties=font_regular_plt,
            ha='left', va='top', zorder=4
        )

def draw_item_box(ax, x, y, w, h, text, detail="", color=WHITE, bg_color='#1a243b'):
    """Draws a sub-item block inside a card."""
    rect = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor=bg_color,
        edgecolor=color,
        linewidth=1.2,
        alpha=0.9,
        zorder=3
    )
    ax.add_patch(rect)
    
    if detail:
        ax.text(x + w/2, y + h*0.65, text, color=color, fontsize=9.5, fontproperties=font_bold_plt, ha='center', va='center', zorder=4)
        ax.text(x + w/2, y + h*0.28, detail, color=TEXT_MUTED, fontsize=7.5, fontproperties=font_regular_plt, ha='center', va='center', zorder=4)
    else:
        ax.text(x + w/2, y + h/2, text, color=color, fontsize=9, fontproperties=font_bold_plt, ha='center', va='center', zorder=4)

def generate_master_diagram():
    fig, ax = plt.subplots(figsize=(15, 9.5), dpi=300)
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    ax.axis('off')
    
    # Set coordinates bounds
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 10)

    # -------------------------------------------------------------
    # 0. HEADER & FOOTER
    # -------------------------------------------------------------
    # Main Title
    ax.text(8.0, 9.5, "THE DEEP ARCHITECTURE & SYSTEMS STACK OF MODERN LLMs", 
            color=CYAN, fontsize=17, ha='center', va='top', fontproperties=font_bold_plt)
    
    # Subtitle
    ax.text(8.0, 9.15, "From Probabilistic Autoregressive Foundations to Sparse MoE, DPO/GRPO Alignment, & Flash/Paged Serving", 
            color=TEXT_MUTED, fontsize=9.5, ha='center', va='top', fontproperties=font_regular_plt)
    
    # Branding Card (Bottom Right)
    ax.text(15.7, 0.4, "created by: Fadhil Elrizanda", 
            color=WHITE, fontsize=9.5, ha='right', va='bottom', fontproperties=font_bold_plt,
            bbox=dict(facecolor='#1e293b', edgecolor='#334155', boxstyle='round,pad=0.4', alpha=0.95))

    # -------------------------------------------------------------
    # 1. PILLAR 1: INPUT & POSITIONAL ENCODING (x: 0.5 -> 3.8)
    # -------------------------------------------------------------
    draw_card(ax, 0.5, 1.2, 3.4, 7.5, "1. INPUT & EMBEDDING", "Foundations & Positional Encoding", border_color=CYAN)
    
    draw_item_box(ax, 0.7, 7.3, 3.0, 0.8, "Input Context (w_{<t})", "Raw text prompt sequence", color=CYAN)
    draw_item_box(ax, 0.7, 6.1, 3.0, 0.8, "BPE / WordPiece Tokenizer", "Discrete Integer IDs v_t in V", color=CYAN)
    draw_item_box(ax, 0.7, 4.9, 3.0, 0.8, "Embedding Lookup Matrix", "E in R^(|V| x d_model)", color=CYAN)
    
    # RoPE Sub-card
    draw_item_box(ax, 0.7, 2.3, 3.0, 2.2, "Rotary Position Embedding (RoPE)", "", color=WHITE, bg_color='#0f172a')
    ax.text(2.2, 3.9, "• 2D Subspace Rotation: R_Theta,m^d", color=TEXT_COLOR, fontsize=8, fontproperties=font_regular_plt, ha='center')
    ax.text(2.2, 3.4, "• Preserves Relative Distance (m-n)", color=TEXT_COLOR, fontsize=8, fontproperties=font_regular_plt, ha='center')
    ax.text(2.2, 2.9, "• Long Context: YaRN & NTK-Aware", color=CYAN, fontsize=8, fontproperties=font_bold_plt, ha='center')
    
    draw_item_box(ax, 0.7, 1.4, 3.0, 0.6, "Autoregressive Density P(W)", "Chain Rule Factorization", color=CYAN)

    # -------------------------------------------------------------
    # 2. PILLAR 2: DECODER & SPARSE COMPUTE (x: 4.3 -> 7.8)
    # -------------------------------------------------------------
    draw_card(ax, 4.3, 1.2, 3.5, 7.5, "2. CORE DECODER BLOCK", "Sparse Compute & Attention Evolution", border_color=PURPLE)

    draw_item_box(ax, 4.5, 7.3, 3.1, 0.8, "RMSNorm (Pre-LayerNorm)", "x / RMS(x) * gamma (No Mean Shift)", color=PURPLE)
    
    # Attention Block
    draw_item_box(ax, 4.5, 4.8, 3.1, 2.2, "Attention Evolution (MLA / GQA)", "", color=WHITE, bg_color='#1e1b4b')
    ax.text(6.05, 6.4, "• MLA: Low-Rank KV Compression", color=PURPLE, fontsize=8.5, fontproperties=font_bold_plt, ha='center')
    ax.text(6.05, 5.9, "• GQA: Grouped Query Key-Value", color=TEXT_COLOR, fontsize=8, fontproperties=font_regular_plt, ha='center')
    ax.text(6.05, 5.4, "• FlashAttention-3 SRAM Tiling", color=CYAN, fontsize=8.5, fontproperties=font_bold_plt, ha='center')
    ax.text(6.05, 5.0, "• Causal Masking (M_ij = -inf)", color=TEXT_MUTED, fontsize=7.5, fontproperties=font_regular_plt, ha='center')

    draw_item_box(ax, 4.5, 3.7, 3.1, 0.8, "SwiGLU Feed-Forward Network", "Swish(xW) * (xV) W_2", color=PURPLE)

    # MoE Block
    draw_item_box(ax, 4.5, 1.4, 3.1, 2.0, "Sparse Mixture-of-Experts (MoE)", "", color=WHITE, bg_color='#2e1065')
    ax.text(6.05, 2.9, "• Top-k Dynamic Router G(x)", color=PURPLE, fontsize=8.5, fontproperties=font_bold_plt, ha='center')
    ax.text(6.05, 2.4, "• Shared & Fine-Grained Experts", color=TEXT_COLOR, fontsize=8, fontproperties=font_regular_plt, ha='center')
    ax.text(6.05, 1.8, "• Aux Load Balancing Loss sum f_i P_i", color=AMBER, fontsize=7.5, fontproperties=font_regular_plt, ha='center')

    # -------------------------------------------------------------
    # 3. PILLAR 3: TRAINING & ALIGNMENT (x: 8.3 -> 11.7)
    # -------------------------------------------------------------
    draw_card(ax, 8.3, 1.2, 3.4, 7.5, "3. ALIGNMENT & REASONING", "Training Pipeline & Policy Tuning", border_color=GREEN)

    draw_item_box(ax, 8.5, 7.3, 3.0, 0.8, "1. Pre-Training Phase", "Trillions of Tokens (BF16/FP8)", color=GREEN)
    draw_item_box(ax, 8.5, 6.1, 3.0, 0.8, "2. Supervised Fine-Tuning (SFT)", "Curated Instruction-Response Pairs", color=GREEN)
    draw_item_box(ax, 8.5, 4.9, 3.0, 0.8, "Parameter-Efficient Adapt (LoRA)", "W = W_0 + (alpha/r) B A", color=GREEN)

    # Alignment Sub-card
    draw_item_box(ax, 8.5, 1.4, 3.0, 3.2, "Preference Alignment Paradigms", "", color=WHITE, bg_color='#064e3b')
    ax.text(10.0, 4.1, "Direct Preference Optimization (DPO)", color=GREEN, fontsize=8.5, fontproperties=font_bold_plt, ha='center')
    ax.text(10.0, 3.7, "• Closed-form preference loss", color=TEXT_COLOR, fontsize=7.5, fontproperties=font_regular_plt, ha='center')
    ax.text(10.0, 3.3, "• Eliminates explicit Reward Model", color=TEXT_MUTED, fontsize=7.5, fontproperties=font_regular_plt, ha='center')
    
    ax.text(10.0, 2.7, "Group Relative Policy Opt (GRPO)", color=CYAN, fontsize=8.5, fontproperties=font_bold_plt, ha='center')
    ax.text(10.0, 2.3, "• Group Advantage: (r_i - mu) / std", color=TEXT_COLOR, fontsize=7.5, fontproperties=font_regular_plt, ha='center')
    ax.text(10.0, 1.8, "• DeepSeek-R1 CoT Self-Evolution", color=AMBER, fontsize=7.5, fontproperties=font_bold_plt, ha='center')

    # -------------------------------------------------------------
    # 4. PILLAR 4: INFERENCE & SERVING (x: 12.2 -> 15.5)
    # -------------------------------------------------------------
    draw_card(ax, 12.2, 1.2, 3.3, 7.5, "4. SERVING & GENERATION", "Memory Systems & Sampling", border_color=AMBER)

    draw_item_box(ax, 12.4, 7.3, 2.9, 0.8, "PagedAttention (vLLM)", "Virtual Memory Block Paging", color=AMBER)
    draw_item_box(ax, 12.4, 6.1, 2.9, 0.8, "0% KV Cache Fragmentation", "Dynamic physical block table", color=AMBER)
    
    draw_item_box(ax, 12.4, 4.2, 2.9, 1.6, "Speculative Decoding", "", color=WHITE, bg_color='#451a03')
    ax.text(13.85, 5.3, "• Small Draft Model (M_draft)", color=AMBER, fontsize=8, fontproperties=font_bold_plt, ha='center')
    ax.text(13.85, 4.8, "• Parallel Target Verification", color=TEXT_COLOR, fontsize=8, fontproperties=font_regular_plt, ha='center')
    ax.text(13.85, 4.4, "• 2x - 3x Generation Speedup", color=CYAN, fontsize=8.5, fontproperties=font_bold_plt, ha='center')

    # Sampling Strategy Sub-card
    draw_item_box(ax, 12.4, 2.3, 2.9, 1.6, "Stochastic Truncation / Sampling", "", color=WHITE, bg_color='#1e293b')
    ax.text(13.85, 3.4, "• Temperature Scaling (Tau)", color=TEXT_COLOR, fontsize=8, fontproperties=font_regular_plt, ha='center')
    ax.text(13.85, 3.0, "• Top-k & Top-p (Nucleus)", color=TEXT_COLOR, fontsize=8, fontproperties=font_regular_plt, ha='center')
    ax.text(13.85, 2.6, "• Dynamic Min-P Filtering", color=AMBER, fontsize=8, fontproperties=font_bold_plt, ha='center')

    draw_item_box(ax, 12.4, 1.4, 2.9, 0.6, "Output Next Token (w_t)", "Autoregressive Loop", color=CYAN)

    # -------------------------------------------------------------
    # 5. PIPELINE ARROWS (Inter-Pillar Data Flow)
    # -------------------------------------------------------------
    arrows = [
        # Internal Pillar 1
        ((2.2, 7.3), (2.2, 6.9), CYAN),
        ((2.2, 6.1), (2.2, 5.7), CYAN),
        ((2.2, 4.9), (2.2, 4.5), CYAN),
        ((2.2, 2.3), (2.2, 2.0), CYAN),

        # Pillar 1 -> Pillar 2
        ((3.9, 4.9), (4.3, 4.9), CYAN),

        # Internal Pillar 2
        ((6.05, 7.3), (6.05, 7.0), PURPLE),
        ((6.05, 4.8), (6.05, 4.5), PURPLE),
        ((6.05, 3.7), (6.05, 3.4), PURPLE),

        # Pillar 2 -> Pillar 3
        ((7.8, 4.9), (8.3, 4.9), PURPLE),

        # Internal Pillar 3
        ((10.0, 7.3), (10.0, 6.9), GREEN),
        ((10.0, 6.1), (10.0, 5.7), GREEN),
        ((10.0, 4.9), (10.0, 4.6), GREEN),

        # Pillar 3 -> Pillar 4
        ((11.7, 4.9), (12.2, 4.9), GREEN),

        # Internal Pillar 4
        ((13.85, 7.3), (13.85, 6.9), AMBER),
        ((13.85, 6.1), (13.85, 5.8), AMBER),
        ((13.85, 4.2), (13.85, 3.9), AMBER),
        ((13.85, 2.3), (13.85, 2.0), AMBER),
    ]

    for start, end, col in arrows:
        arrow = patches.FancyArrowPatch(start, end, arrowstyle='-|>', mutation_scale=14, color=col, lw=2.0, zorder=5)
        ax.add_patch(arrow)

    # -------------------------------------------------------------
    # 6. FEEDBACK LOOP ARROW (Autoregressive Token Generation)
    # -------------------------------------------------------------
    fb_path = patches.Path(
        [(13.85, 1.4), (13.85, 0.7), (8.0, 0.7), (2.2, 0.7), (2.2, 1.2)],
        [patches.Path.MOVETO, patches.Path.LINETO, patches.Path.LINETO, patches.Path.LINETO, patches.Path.LINETO]
    )
    fb_patch = patches.PathPatch(fb_path, edgecolor=CYAN, facecolor='none', lw=2.0, linestyle='--', zorder=5)
    ax.add_patch(fb_patch)
    
    # Feedback Label
    ax.text(8.0, 0.85, "Autoregressive Next-Token Feedback Loop (w_t → w_{<t+1})", color=CYAN, fontsize=8.5, fontproperties=font_bold_plt, ha='center', va='bottom')

    plt.tight_layout()
    
    output_png = os.path.join(BASE_DIR, "master_llm_diagram.png")
    plt.savefig(output_png, dpi=300, facecolor=BG_COLOR)
    print(f"Successfully generated static PNG: {output_png}")

    # -------------------------------------------------------------
    # 7. ANIMATED GIF (Data Pulses traversing the pipeline)
    # -------------------------------------------------------------
    pulse_pts, = ax.plot([], [], 'o', color=WHITE, markersize=8, zorder=10)
    glow_pts, = ax.plot([], [], 'o', color=CYAN, markersize=16, alpha=0.5, zorder=9)

    # Define key path points for data pulse
    path_nodes = [
        (2.2, 7.7), (2.2, 6.5), (2.2, 5.3), (2.2, 3.4), (2.2, 1.7), # Pillar 1 down
        (4.5, 4.9), (6.05, 7.7), (6.05, 5.9), (6.05, 4.1), (6.05, 2.4), # Pillar 2
        (8.5, 4.9), (10.0, 7.7), (10.0, 6.5), (10.0, 5.3), (10.0, 3.0), # Pillar 3
        (12.4, 4.9), (13.85, 7.7), (13.85, 6.5), (13.85, 5.0), (13.85, 1.7), # Pillar 4
        (13.85, 0.7), (8.0, 0.7), (2.2, 0.7), (2.2, 1.2) # Feedback loop
    ]

    total_frames = 120
    
    def update(frame):
        t = frame / total_frames
        idx = float(t * (len(path_nodes) - 1))
        base_i = int(np.floor(idx))
        frac = idx - base_i
        
        if base_i >= len(path_nodes) - 1:
            p1 = path_nodes[-1]
            p2 = path_nodes[-1]
        else:
            p1 = path_nodes[base_i]
            p2 = path_nodes[base_i + 1]
            
        cur_x = p1[0] + (p2[0] - p1[0]) * frac
        cur_y = p1[1] + (p2[1] - p1[1]) * frac
        
        pulse_pts.set_data([cur_x], [cur_y])
        glow_pts.set_data([cur_x], [cur_y])
        
        return pulse_pts, glow_pts

    ani = FuncAnimation(fig, update, frames=total_frames, interval=50, blit=True)
    output_gif = os.path.join(BASE_DIR, "master_llm_diagram.gif")
    ani.save(output_gif, writer=PillowWriter(fps=20))
    print(f"Successfully generated animated GIF: {output_gif}")
    plt.close(fig)

if __name__ == '__main__':
    generate_master_diagram()
