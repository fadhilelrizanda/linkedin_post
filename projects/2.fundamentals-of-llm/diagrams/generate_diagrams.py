import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import matplotlib.patches as patches
import matplotlib.font_manager as fm
import os
import json
import base64
import zlib
import re
import lzstring
import subprocess
import shutil
from PIL import Image, ImageDraw, ImageFont

# Absolute paths for fonts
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
BG_COLOR = '#0b0f19'
TEXT_COLOR = '#a9bfe3'
MAIN_COLOR = '#00f3ff'       # Glowing Neon Cyan
PULSE_COLOR = '#ffffff'      # Bright white pulses
DIM_COLOR = '#1f3c5e'        # Dark blue lines

def parse_excalidraw(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()
    match = re.search(r"```compressed-json\n(.*?)```", content, re.DOTALL)
    if not match:
        raise ValueError("No compressed-json block found in Excalidraw file.")
    compressed_str = match.group(1).replace("\n", "").strip()
    lz = lzstring.LZString()
    decompressed = lz.decompressFromBase64(compressed_str)
    data = json.loads(decompressed)
    return [el for el in data["elements"] if not el.get("isDeleted", False)]

def trace_inference_path(rectangles, arrows, container_to_text):
    input_cid = None
    for r in rectangles:
        t = container_to_text.get(r["id"])
        if t and t.get("text") == "Input Context":
            input_cid = r["id"]
            break
            
    if not input_cid:
        input_cid = rectangles[0]["id"] if rectangles else None
            
    current_cid = input_cid
    ordered_arrows = []
    visited_cids = {current_cid}
    
    while True:
        next_arrow = None
        for arr in arrows:
            sb = arr.get("startBinding")
            if sb and sb.get("elementId") == current_cid:
                next_arrow = arr
                break
        if not next_arrow:
            break
            
        ordered_arrows.append(next_arrow)
        eb = next_arrow.get("endBinding")
        if eb:
            next_cid = eb.get("elementId")
        else:
            # Fallback if endBinding is missing:
            # If the current arrow is NoJGZ9pk, we know it points to Input (EUuglFON)
            if next_arrow.get("id") == "NoJGZ9pk":
                next_cid = "EUuglFON"
            else:
                next_cid = None
                
        if next_cid and next_cid not in visited_cids:
            visited_cids.add(next_cid)
            current_cid = next_cid
        else:
            break
            
    return ordered_arrows


# --- 1. LLM Training Pipeline ---
def generate_training_pipeline():
    fig, ax = plt.subplots(figsize=(10, 7.5))
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    ax.axis('off')
    ax.set_xlim(-0.5, 9.5)
    ax.set_ylim(0.5, 6.5)
    
    ax.text(9.3, 0.7, "created by: Fadhil Elrizanda", 
            color='#ffffff', fontsize=10, ha='right', va='bottom', 
            fontproperties=font_bold_plt, alpha=1.0,
            bbox=dict(facecolor='#1a1a1a', edgecolor='#333333', boxstyle='round,pad=0.4', alpha=0.9))
    
    ax.text(4.5, 6.1, "THE LLM TRAINING PIPELINE", color=MAIN_COLOR, fontsize=16, ha='center', fontproperties=font_bold_plt)

    nodes_data = {
        'A1': (1.5, 5.0, "Web-Scale Text\n(Raw Corpus)", "INPUT CORPUS", '#00f3ff'),
        'A2': (4.5, 5.0, "Pre-Training\n(Next-Token Prediction)", "PRE-TRAINING", '#00f3ff'),
        'A3': (7.5, 5.0, "Base Model\n(Unaligned Foundation)", "FOUNDATION MODEL", '#00f3ff'),
        
        'B1': (1.5, 3.3, "Instruction Set\n(Curated Q&A)", "INSTRUCTION SET", '#ff00ff'),
        'B2': (4.5, 3.3, "Supervised Fine-Tuning\n(Learning formatting)", "FINE-TUNING (SFT)", '#ff00ff'),
        'B3': (7.5, 3.3, "SFT Model\n(Instruction Follower)", "SFT ASSISTANT", '#ff00ff'),
        
        'C1': (1.5, 1.6, "Preference Dataset\n(Chosen/Rejected pairs)", "PREFERENCES", '#00ff99'),
        'C2': (4.5, 1.6, "RLHF / DPO\n(Policy optimization)", "ALIGNMENT", '#00ff99'),
        'C3': (7.5, 1.6, "Aligned Assistant\n(Helpful, Honest, Harmless)", "PRODUCTION MODEL", '#00ff99')
    }

    for key, (x, y, text, title, col) in nodes_data.items():
        ax.text(x, y + 0.45, title, color=col, fontsize=10, ha='center', va='bottom', fontproperties=font_bold_plt)
        bbox_props = dict(boxstyle="round,pad=0.5", fc='#0b0f19', ec=col, lw=1.5)
        ax.text(x, y, text, color='#ffffff', fontsize=9, ha='center', va='center', bbox=bbox_props, fontproperties=font_regular_plt)

    arrows = [
        ((2.6, 5.0), (3.4, 5.0), '#00f3ff'),
        ((5.6, 5.0), (6.4, 5.0), '#00f3ff'),
        ((2.6, 3.3), (3.4, 3.3), '#ff00ff'),
        ((5.6, 3.3), (6.4, 3.3), '#ff00ff'),
        ((2.6, 1.6), (3.4, 1.6), '#00ff99'),
        ((5.6, 1.6), (6.4, 1.6), '#00ff99'),
        ((7.3, 4.6), (5.5, 3.7), '#4a6b82'),
        ((7.3, 2.9), (5.5, 2.0), '#4a6b82')
    ]

    for start, end, col in arrows:
        arrow = patches.FancyArrowPatch(start, end, arrowstyle='-|>', mutation_scale=12, color=col, lw=1.5, zorder=1)
        ax.add_patch(arrow)
        
    plt.tight_layout()
    output_png = "/home/fadhil/Documents/Obsidian AI/Obsidian AI/linkedin_post/projects/2.fundamentals-of-llm/diagrams/llm_training_pipeline.png"
    plt.savefig(output_png, dpi=300, facecolor=BG_COLOR)
    print(f"Saved static PNG to {output_png}")
    
    pulse_pts, = ax.plot([], [], 'o', color=PULSE_COLOR, markersize=5, zorder=4)
    
    def update(frame):
        cycle_frame = frame % 45
        prog = (cycle_frame % 15) / 15.0
        px, py = [], []
        if cycle_frame < 15:
            px.append(2.6 + (3.4 - 2.6) * prog)
            py.append(5.0)
            px.append(5.6 + (6.4 - 5.6) * prog)
            py.append(5.0)
        elif cycle_frame < 30:
            px.append(7.3 + (5.5 - 7.3) * prog)
            py.append(4.6 + (3.7 - 4.6) * prog)
            px.append(2.6 + (3.4 - 2.6) * prog)
            py.append(3.3)
            px.append(5.6 + (6.4 - 5.6) * prog)
            py.append(3.3)
        else:
            px.append(7.3 + (5.5 - 7.3) * prog)
            py.append(2.9 + (2.0 - 2.9) * prog)
            px.append(2.6 + (3.4 - 2.6) * prog)
            py.append(1.6)
            px.append(5.6 + (6.4 - 5.6) * prog)
            py.append(1.6)
        pulse_pts.set_data(px, py)
        return pulse_pts,

    ani = FuncAnimation(fig, update, frames=90, interval=60, blit=True)
    output_gif = "/home/fadhil/Documents/Obsidian AI/Obsidian AI/linkedin_post/projects/2.fundamentals-of-llm/diagrams/llm_training_pipeline.gif"
    ani.save(output_gif, writer=PillowWriter(fps=15))
    print(f"Saved animated GIF to {output_gif}")
    plt.close(fig)

# --- 2. LLM Architecture (Overlay on Excalidraw PNG) ---
def generate_architecture_diagram():
    diag_dir = "/home/fadhil/Documents/Obsidian AI/Obsidian AI/linkedin_post/projects/2.fundamentals-of-llm/diagrams"
    excal_file = os.path.join(diag_dir, "diagram_excalidraw.md")
    temp_excal = os.path.join(diag_dir, "temp_drawing.excalidraw")
    diagram_png = os.path.join(diag_dir, "diagram_excalidraw.png")
    output_png = os.path.join(diag_dir, "llm_architecture.png")
    output_gif = os.path.join(diag_dir, "llm_architecture.gif")

    print("Parsing and decompressing Excalidraw file...")
    # Load and decompress Excalidraw
    with open(excal_file, "r", encoding="utf-8") as f:
        content = f.read()
    match = re.search(r"```compressed-json\n(.*?)```", content, re.DOTALL)
    compressed_str = match.group(1).replace("\n", "").strip()
    lz = lzstring.LZString()
    decompressed = lz.decompressFromBase64(compressed_str)
    
    # Parse and modify #1e1e1e colors to white (#ffffff) to keep visible on dark theme
    excal_data = json.loads(decompressed)
    for el in excal_data["elements"]:
        if el.get("strokeColor") == "#1e1e1e":
            el["strokeColor"] = "#ffffff"
            
    with open(temp_excal, "w", encoding="utf-8") as tf:
        json.dump(excal_data, tf)

    active_elements = [el for el in excal_data["elements"] if not el.get("isDeleted", False)]

    # Compile drawing to PNG using npx
    print("Compiling Excalidraw drawing to PNG via excalidraw-export...")
    cmd = ["npx", "@moona3k/excalidraw-export", temp_excal, "-o", diagram_png, "--scale", "2"]
    subprocess.run(cmd, capture_output=True, text=True)
    
    # Remove temp drawing
    if os.path.exists(temp_excal):
        os.remove(temp_excal)

    if not os.path.exists(diagram_png):
        raise FileNotFoundError("Failed to generate static Excalidraw PNG.")

    # Copy the static Excalidraw render as the final static image
    shutil.copy(diagram_png, output_png)
    print(f"Saved plain static image to {output_png}")

    # Process layout coordinates from Excalidraw JSON
    rectangles = [el for el in active_elements if el["type"] == "rectangle"]
    texts = [el for el in active_elements if el["type"] == "text"]
    arrows = [el for el in active_elements if el["type"] == "arrow"]
    
    container_to_text = {}
    for t in texts:
        cid = t.get("containerId")
        if cid:
            container_to_text[cid] = t
            
    ordered_arrows = trace_inference_path(rectangles, arrows, container_to_text)
    
    # Calculate bounding box of all Excalidraw components
    all_xs = []
    all_ys = []
    for el in rectangles:
        all_xs.extend([el["x"], el["x"] + el["width"]])
        all_ys.extend([el["y"], el["y"] + el["height"]])
    for arr in arrows:
        for pt in arr["points"]:
            all_xs.append(arr["x"] + pt[0])
            all_ys.append(arr["y"] + pt[1])
            
    min_x, max_x = min(all_xs), max(all_xs)
    min_y, max_y = min(all_ys), max(all_ys)
    
    canvas_w = max_x - min_x
    canvas_h = max_y - min_y

    # Open PNG using Pillow
    bg_img = Image.open(diagram_png).convert("RGBA")
    img_w, img_h = bg_img.size

    # Solve for padding and scale used by Excalidraw export
    denom = 2 * (img_w - img_h)
    if abs(denom) > 1e-3:
        padding = (img_h * canvas_w - img_w * canvas_h) / denom
        padding = max(10.0, padding)
    else:
        padding = 40.0
        
    scale = img_w / (canvas_w + 2 * padding)

    def to_pixel(cx, cy):
        px = (cx - min_x + padding) * scale
        py = (cy - min_y + padding) * scale
        return px, py

    # Background color (sample from top-left pixel)
    bg_color = bg_img.getpixel((5, 5))
    is_dark_mode = (bg_color[0] + bg_color[1] + bg_color[2]) / 3 < 128

    # Cycles text definition for stateful loop
    cycles = [
        {
            'in': "The dog chased the",
            'tok': "[385, 3290, 12844, 262]",
            'out': "cat"
        },
        {
            'in': "The dog chased the cat",
            'tok': "[... 12844, 262, 3797]",
            'out': "and"
        },
        {
            'in': "The dog chased the cat and",
            'tok': "[... 262, 3797, 290]",
            'out': "the"
        },
        {
            'in': "The dog chased the cat and the",
            'tok': "[... 3797, 290, 262, 1024]",
            'out': "mouse"
        }
    ]

    # Pre-calculate path coordinates in pixels
    path_pixels = []
    for arr in ordered_arrows:
        pts = arr["points"]
        for i in range(len(pts) - 1):
            x1, y1 = to_pixel(arr["x"] + pts[i][0], arr["y"] + pts[i][1])
            x2, y2 = to_pixel(arr["x"] + pts[i+1][0], arr["y"] + pts[i+1][1])
            
            # Interpolate segment
            steps = 15
            for t in np.linspace(0, 1, steps):
                px = x1 + (x2 - x1) * t
                py = y1 + (y2 - y1) * t
                path_pixels.append((px, py))
                
    # Loopback Bezier curve coordinates
    out_rect = next((r for r in rectangles if container_to_text.get(r["id"]) and container_to_text[r["id"]]["text"] == "Output"), rectangles[-1])
    in_rect = next((r for r in rectangles if container_to_text.get(r["id"]) and container_to_text[r["id"]]["text"] == "Input Context"), rectangles[0])
    
    p0_canvas = np.array([out_rect["x"] + out_rect["width"] / 2, out_rect["y"] + out_rect["height"]])
    p2_canvas = np.array([in_rect["x"] + in_rect["width"] / 2, in_rect["y"] + in_rect["height"]])
    p1_canvas = np.array([(p0_canvas[0] + p2_canvas[0])/2, max_y + 80])
    
    p0 = np.array(to_pixel(p0_canvas[0], p0_canvas[1]))
    p2 = np.array(to_pixel(p2_canvas[0], p2_canvas[1]))
    p1 = np.array(to_pixel(p1_canvas[0], p1_canvas[1]))
    
    loopback_pixels = []
    for t in np.linspace(0, 1, 15):
        pt = (1-t)**2 * p0 + 2*(1-t)*t * p1 + t**2 * p2
        loopback_pixels.append((pt[0], pt[1]))

    # Identify boxes to cover and dynamically update texts
    boxes_to_update = {}
    for r in rectangles:
        text_el = container_to_text.get(r["id"])
        if text_el:
            text = text_el.get("text", "")
            if text in ("Input Context", "Input", "Output"):
                # Cover up original text using background color (slightly shrunken to avoid borders)
                x1, y1 = to_pixel(r["x"] + 4, r["y"] + 4)
                x2, y2 = to_pixel(r["x"] + r["width"] - 4, r["y"] + r["height"] - 4)
                
                cx, cy = to_pixel(r["x"] + r["width"]/2, r["y"] + r["height"]/2)
                
                excal_size = text_el.get("fontSize", 20)
                font_size = int(excal_size * scale * 0.95)
                
                # Match Excalidraw text color
                orig_color = text_el.get("strokeColor", "#ffffff")
                if orig_color == "#1e1e1e" and is_dark_mode:
                    text_color = "#ffcc00" if text == "Output" else "#ffffff"
                else:
                    text_color = orig_color
                
                boxes_to_update[text] = {
                    "bbox": (x1, y1, x2, y2),
                    "center": (cx, cy),
                    "font_size": font_size,
                    "color": text_color
                }

    print("Generating animation frames overlaying your Excalidraw design...")
    frames = []
    total_cycle_frames = 60
    total_frames = total_cycle_frames * 4
    
    # Load fonts
    try:
        font_regular = ImageFont.truetype(FONT_REG_PATH, 16)
        font_bold = ImageFont.truetype(FONT_BOLD_PATH, 16)
    except Exception:
        font_regular = ImageFont.load_default()
        font_bold = ImageFont.load_default()

    for frame in range(total_frames):
        cycle_idx = frame // total_cycle_frames
        cycle_frame = frame % total_cycle_frames
        
        # Copy background image
        frame_img = bg_img.copy()
        draw = ImageDraw.Draw(frame_img)
        
        # 1. Cover and update text inside boxes
        for text, box_info in boxes_to_update.items():
            draw.rectangle(box_info["bbox"], fill=bg_color)
            
            if text == "Input Context":
                val = cycles[cycle_idx]["in"]
                font = ImageFont.truetype(FONT_REG_PATH, box_info["font_size"]) if os.path.exists(FONT_REG_PATH) else font_regular
            elif text == "Input":
                val = cycles[cycle_idx]["tok"]
                font = ImageFont.truetype(FONT_REG_PATH, box_info["font_size"]) if os.path.exists(FONT_REG_PATH) else font_regular
            else:
                val = cycles[cycle_idx]["out"]
                font = ImageFont.truetype(FONT_BOLD_PATH, box_info["font_size"]) if os.path.exists(FONT_BOLD_PATH) else font_bold
                
            draw.text(box_info["center"], val, fill=box_info["color"], font=font, anchor="mm")
            
        # 2. Draw glowing pulse point
        px, py = 0, 0
        if cycle_frame < 45:
            # Traveling forward
            t_ratio = cycle_frame / 45.0
            idx = int(t_ratio * (len(path_pixels) - 1))
            px, py = path_pixels[idx]
        else:
            # Traveling backward (feedback loop)
            t_ratio = (cycle_frame - 45) / 15.0
            idx = int(t_ratio * (len(loopback_pixels) - 1))
            px, py = loopback_pixels[idx]
            
        # Draw glowing point (outer glow + inner core)
        draw.ellipse([px - 16, py - 16, px + 16, py + 16], fill=(0, 243, 255, 40))
        draw.ellipse([px - 8, py - 8, px + 8, py + 8], fill=(0, 243, 255, 100))
        draw.ellipse([px - 4, py - 4, px + 4, py + 4], fill=(255, 255, 255, 255))
        
        frames.append(frame_img.convert("RGB"))
        
    print(f"Saving compiled GIF to {output_gif}...")
    frames[0].save(output_gif, save_all=True, append_images=frames[1:], duration=70, loop=0)
    
    # Remove the temp diagram PNG
    if os.path.exists(diagram_png):
        os.remove(diagram_png)
        
    print("Animation completed successfully!")


if __name__ == '__main__':
    print("Generating LLM Training Pipeline diagrams...")
    generate_training_pipeline()
    print("Generating LLM Architecture diagrams from Excalidraw...")
    generate_architecture_diagram()
    print("Done!")
