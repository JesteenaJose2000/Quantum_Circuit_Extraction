"""
Gallery Viewer - Simple HTML gallery for circuit images with gates.
"""

from pathlib import Path
from PIL import Image
from IPython.display import HTML, display
import base64, io, json
import pandas as pd


def img_to_data_uri(p: Path, w=220):
    im = Image.open(p).convert("RGB")
    im.thumbnail((w, w*10_000))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=80)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def parse_gates(cell):
    """cell is typically a JSON string like '["h","cx"]' or empty"""
    if cell is None:
        return []
    if isinstance(cell, float):  # NaN
        return []
    s = str(cell).strip()
    if not s or s == "nan":
        return []
    try:
        v = json.loads(s)
        if isinstance(v, list):
            return v
    except Exception:
        pass
    # fallback: treat as comma-separated
    return [x.strip() for x in s.strip("[]").split(",") if x.strip()]


def display_gallery(figures_dir, csv_path=None, image_width=220, max_images=500):
    """
    Display gallery in Jupyter notebook.
    
    Args:
        figures_dir: Directory containing images (flat folder)
        csv_path: CSV with gates information (must have image_path and gates columns)
        image_width: Width for displayed images
        max_images: Maximum images to display
    """
    ROOT = Path(figures_dir)
    CSV = Path(csv_path) if csv_path else None
    THUMB_W = image_width

    # --- Load CSV and build filename->gates mapping ---
    name_to_gates = {}
    if CSV and CSV.exists():
        df = pd.read_csv(CSV)
        if "image_path" in df.columns and "gates" in df.columns:
            for _, r in df.iterrows():
                ip = r.get("image_path", "")
                if isinstance(ip, str) and ip:
                    key = Path(ip).name
                    name_to_gates[key] = parse_gates(r.get("gates", ""))

    # --- Collect images (flat folder, no subfolders) ---
    imgs = []
    for ext in ("*.png", "*.jpg", "*.jpeg", "*.webp"):
        imgs += list(ROOT.glob(ext))
    imgs = sorted(imgs)[:max_images]

    if not imgs:
        print(f"No images found in {ROOT}")
        return

    # --- Render HTML ---
    html = ["""
<style>
.grid{display:flex;flex-wrap:wrap;gap:8px}
.card{width:260px}
img{max-width:100%;height:auto;border:1px solid #ddd}
.h{margin:18px 0 6px;font-weight:700}
.cap{font:12px monospace;word-break:break-all;margin-top:4px}
.gates{font:12px sans-serif;white-space:normal;word-break:break-word;color:#333}
.badge{display:inline-block;padding:2px 6px;border:1px solid #ddd;border-radius:10px;margin:2px 4px 0 0;font:11px monospace;background:#fafafa}
</style>
"""]

    html.append(f"<div class='h'>Circuit Images ({len(imgs)} images)</div><div class='grid'>")
    
    for p in imgs:
        uri = img_to_data_uri(p, THUMB_W)

        html.append(
            f"<div class='card'>"
            f"<img src='{uri}'/>"
            f"<div class='cap'>{p.name}</div>"
            f"</div>"
        )
    
    html.append("</div>")
    display(HTML("".join(html)))


def generate_html(figures_dir, csv_path=None, image_width=220, max_images=500):
    """
    Generate HTML string for gallery (for saving to file).
    
    Returns:
        HTML string
    """
    ROOT = Path(figures_dir)
    CSV = Path(csv_path) if csv_path else None
    THUMB_W = image_width

    name_to_gates = {}
    if CSV and CSV.exists():
        df = pd.read_csv(CSV)
        if "image_path" in df.columns and "gates" in df.columns:
            for _, r in df.iterrows():
                ip = r.get("image_path", "")
                if isinstance(ip, str) and ip:
                    key = Path(ip).name
                    name_to_gates[key] = parse_gates(r.get("gates", ""))

    imgs = []
    for ext in ("*.png", "*.jpg", "*.jpeg", "*.webp"):
        imgs += list(ROOT.glob(ext))
    imgs = sorted(imgs)[:max_images]

    html = ["""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Circuit Gallery</title>
<style>
.grid{display:flex;flex-wrap:wrap;gap:8px}
.card{width:260px}
img{max-width:100%;height:auto;border:1px solid #ddd}
.h{margin:18px 0 6px;font-weight:700}
.cap{font:12px monospace;word-break:break-all;margin-top:4px}
.gates{font:12px sans-serif;white-space:normal;word-break:break-word;color:#333}
.badge{display:inline-block;padding:2px 6px;border:1px solid #ddd;border-radius:10px;margin:2px 4px 0 0;font:11px monospace;background:#fafafa}
</style></head><body>
"""]

    html.append(f"<div class='h'>Circuit Images ({len(imgs)} images)</div><div class='grid'>")
    
    for p in imgs:
        uri = img_to_data_uri(p, THUMB_W)

        html.append(
            f"<div class='card'>"
            f"<img src='{uri}'/>"
            f"<div class='cap'>{p.name}</div>"
            f"</div>"
        )
    
    html.append("</div></body></html>")
    return "".join(html)

