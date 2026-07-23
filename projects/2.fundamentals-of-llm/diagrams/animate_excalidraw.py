import os
import json
import base64
import zlib
import re
import lzstring
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Paths
EXCAL_FILE = "/home/fadhil/Documents/Obsidian AI/Obsidian AI/linkedin_post/projects/2.fundamentals-of-llm/diagrams/diagram_excalidraw.md"
PNG_FILE = "/home/fadhil/Documents/Obsidian AI/Obsidian AI/linkedin_post/projects/2.fundamentals-of-llm/diagrams/diagram_excalidraw.png"
GIF_FILE = "/home/fadhil/Documents/Obsidian AI/Obsidian AI/linkedin_post/projects/2.fundamentals-of-llm/diagrams/llm_architecture.gif"

FONTS_DIR = "/home/fadhil/Documents/Obsidian AI/Obsidian AI/linkedin_post/shared_assets/fonts"
FONT_REG_PATH = os.path.join(FONTS_DIR, "Montserrat-Regular.ttf")
FONT_BOLD_PATH = os.path.join(FONTS_DIR, "Montserrat-Bold.ttf")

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


def animate():
    if not os.path.exists(PNG_FILE):
        print(f"Error: {PNG_FILE} not found. Please export your Excalidraw drawing to PNG and save it as diagram_excalidraw.png in the diagrams/ folder first.")
        return False
        
    print("Loading Excalidraw elements...")
    active_elements = parse_excalidraw(EXCAL_FILE)
    # Fix invisible dark strokes
    for el in active_elements:
        if el.get("strokeColor") == "#1e1e1e":
            el["strokeColor"] = "#ffffff"

    rectangles = [el for el in active_elements if el["type"] == "rectangle"]
    texts = [el for el in active_elements if el["type"] == "text"]
    arrows = [el for el in active_elements if el["type"] == "arrow"]
    
    container_to_text = {}
    for t in texts:
        cid = t.get("containerId")
        if cid:
            container_to_text[cid] = t
            
    ordered_arrows = trace_inference_path(rectangles, arrows, container_to_text)
    
    # Calculate bounding box of all elements to map coordinates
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
    
    # Load PNG
    bg_img = Image.open(PNG_FILE).convert("RGBA")
    img_w, img_h = bg_img.size
    
    # Excalidraw export padding is typically 10 pixels on each side.
    # We solve for scale: W_png = (W_canvas + 2 * padding) * scale
    # To be safe, we sample padding = 10.
    padding = 10
    scale = img_w / (canvas_w + 2 * padding)
    
    def to_pixel(cx, cy):
        px = (cx - min_x + padding) * scale
        py = (cy - min_y + padding) * scale
        return px, py

    # Background color (sample from top-left pixel)
    bg_color = bg_img.getpixel((5, 5))
    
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
                # Bounding box in pixels (slightly shrunken to avoid borders)
                x1, y1 = to_pixel(r["x"] + 4, r["y"] + 4)
                x2, y2 = to_pixel(r["x"] + r["width"] - 4, r["y"] + r["height"] - 4)
                
                cx, cy = to_pixel(r["x"] + r["width"]/2, r["y"] + r["height"]/2)
                
                excal_size = text_el.get("fontSize", 20)
                font_size = int(excal_size * scale * 0.95)
                
                # Match Excalidraw text color
                orig_color = text_el.get("strokeColor", "#ffffff")
                if orig_color == "#1e1e1e" and bg_color[0] < 50: # dark theme background
                    text_color = "#ffcc00" if text == "Output" else "#ffffff"
                else:
                    text_color = orig_color
                
                boxes_to_update[text] = {
                    "bbox": (x1, y1, x2, y2),
                    "center": (cx, cy),
                    "font_size": font_size,
                    "color": text_color
                }

    print("Generating animation frames...")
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
        
    print(f"Saving compiled GIF to {GIF_FILE}...")
    frames[0].save(GIF_FILE, save_all=True, append_images=frames[1:], duration=70, loop=0)
    print("Animation completed successfully!")
    return True

if __name__ == '__main__':
    animate()
