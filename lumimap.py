#!/usr/bin/env python3
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRGB_TO_XYZ = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
], dtype=np.float64)

def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    a = 0.055
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + a) / (1 + a)) ** 2.4)

def rgb_to_xyz(rgb_lin: np.ndarray) -> np.ndarray:
    H, W, _ = rgb_lin.shape
    resh = rgb_lin.reshape(-1, 3)
    xyz = resh @ SRGB_TO_XYZ.T
    return xyz.reshape(H, W, 3)

def compute_luminance_Y(xyz: np.ndarray) -> np.ndarray:
    return xyz[:, :, 1]

def colorize(Y, vmin, vmax, cmap_name="turbo"):
    Yc = np.clip((Y - vmin) / (vmax - vmin + 1e-12), 0, 1)
    cmap = plt.get_cmap(cmap_name)
    rgb = (cmap(Yc)[:, :, :3] * 255).astype(np.uint8)
    return rgb

def overlay_heatmap_on_rgb(rgb_img, heat_rgb, alpha=0.6):
    alpha = float(np.clip(alpha, 0.0, 1.0))
    out = (alpha * heat_rgb.astype(np.float32) + (1.0 - alpha) * rgb_img.astype(np.float32)).astype(np.uint8)
    return out

def add_legend_to_image(rgb_img: np.ndarray, legend_img: Image.Image, pad: int = 8) -> Image.Image:
    h, w, _ = rgb_img.shape
    canvas = Image.new("RGB", (w + pad + legend_img.width, h), (255,255,255))
    canvas.paste(Image.fromarray(rgb_img), (0,0))
    canvas.paste(legend_img, (w + pad, 0))
    return canvas

def draw_rect_outline(img: Image.Image, rect, color=(255, 80, 0), width=2):
    if rect is None: return img
    x0, y0, x1, y1 = rect
    d = ImageDraw.Draw(img)
    for i in range(width):
        d.rectangle([x0-i, y0-i, x1+i, y1+i], outline=color)
    return img

def make_legend(min_val, max_val, units, height, cmap_name="turbo"):
    """
    Build a vertical legend with:
    - Gradient bar 2x wider than before (80px)
    - Text 10x larger than before (~140px)
    - Extra text area so large labels don't clip
    """
    # Parameters per user request
    grad_w = 80  # 2x of previous 40
    base_font_size = 14
    font_size = base_font_size * 10  # 10x larger
    pad = 20

    # Vertical gradient
    grad = np.linspace(0, 1, height).reshape(height, 1)
    cmap = plt.get_cmap(cmap_name)
    colors = (cmap(grad)[:, :, :3] * 255).astype(np.uint8)
    grad_strip = Image.fromarray(np.repeat(colors, grad_w, axis=1), mode="RGB")

    # Font and text width calculation
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", size=font_size)
    except:
        font = ImageFont.load_default()

    # Prepare labels
    ticks = np.linspace(min_val, max_val, 7)
    if max_val - min_val < 10:
        labels = [f"{t:.2f}" for t in ticks]
    else:
        labels = [f"{t:.0f}" for t in ticks]
    labels.append(units)

    # Compute max label width
    dummy = Image.new("RGB", (10,10), (255,255,255))
    d0 = ImageDraw.Draw(dummy)
    def text_w(s):
        bbox = d0.textbbox((0,0), s, font=font)
        return (bbox[2]-bbox[0])
    max_label_w = max(text_w(s) for s in labels)

    legend_w = grad_w + pad + max_label_w + pad
    legend = Image.new("RGB", (legend_w, height), (255,255,255))
    legend.paste(grad_strip, (0, 0))

    draw = ImageDraw.Draw(legend)

    # Draw tick lines across the gradient only, and labels in text area
    for t in ticks:
        y = int((1 - (t - min_val) / (max_val - min_val + 1e-12)) * (height - 1))
        draw.line([(0, y), (grad_w, y)], fill=(0,0,0), width=2)
        label = f"{t:.2f}" if max_val - min_val < 10 else f"{t:.0f}"
        draw.text((grad_w + pad, max(0, y - font_size//2)), label, fill=(0,0,0), font=font)

    # Units at top-right area
    draw.text((grad_w + pad, 5), units, fill=(0,0,0), font=font)

    return legend

def apply_absolute_calibration(Y_rel, absolute=None, ref_box=None, scale=None):
    if absolute is not None and ref_box is not None:
        x0, y0, x1, y1 = ref_box
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(Y_rel.shape[1], x1), min(Y_rel.shape[0], y1)
        if x1 <= x0 or y1 <= y0:
            raise ValueError("Invalid ref_box coordinates")
        patch = Y_rel[y0:y1, x0:x1]
        mean_rel = float(np.mean(patch))
        if mean_rel <= 1e-9:
            raise ValueError("Reference patch average is ~0; cannot calibrate")
        k = absolute / mean_rel
        return Y_rel * k, "cd/m^2", mean_rel
    elif scale is not None:
        return Y_rel * scale, "cd/m^2", None
    else:
        return Y_rel, "relative", None

def process_array(rgb,
                  absolute=None, ref_box=None, scale=None,
                  vmin=None, vmax=None, cmap="turbo",
                  overlay_original=True, overlay_alpha=0.6, ref_cutout=False):
    # rgb: float32 [0..1]
    lin = srgb_to_linear(rgb)
    xyz = rgb_to_xyz(lin)
    Yrel = compute_luminance_Y(xyz)
    Y, units, ref_mean_rel = apply_absolute_calibration(Yrel, absolute, ref_box, scale)

    if vmin is None: vmin = float(np.percentile(Y, 2.0))
    if vmax is None: vmax = float(np.percentile(Y, 98.0))
    if vmax <= vmin: vmax = vmin + 1e-6

    heat = colorize(Y, vmin, vmax, cmap_name=cmap)  # uint8
    rgb_255 = (rgb * 255.0).astype(np.uint8)

    if overlay_original:
        comp = overlay_heatmap_on_rgb(rgb_255, heat, alpha=overlay_alpha)
    else:
        comp = heat

    if ref_cutout and ref_box is not None:
        x0, y0, x1, y1 = ref_box
        comp[y0:y1, x0:x1, :] = rgb_255[y0:y1, x0:x1, :]

    legend = make_legend(min_val=vmin, max_val=vmax, units=units, height=comp.shape[0], cmap_name=cmap)
    out_img = add_legend_to_image(comp, legend)

    # Outline rectangle for documentation
    out_img = draw_rect_outline(out_img, ref_box, color=(255,80,0), width=3)

    return out_img, Y, units, vmin, vmax, ref_mean_rel
