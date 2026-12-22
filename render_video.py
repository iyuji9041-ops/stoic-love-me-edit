#!/usr/bin/env python3
"""
STOIC — "Love Me" Cinematic Edit Renderer v2 (Cloud / GitHub Actions)
Upgrades over v1:
  - Bigger, more dominant full-body STOIC foreground framing in Shot 1 (still 100% head-to-toe)
  - Closer, bolder emotional framing in Shot 2 (shocked face + upper body)
  - TRUE Live2D-style MOVING HEAD ANIMATION (neck-pivoted head tilt/nod + shoulder breathing)
    on ALL characters across Shots 1, 2, and 3!
  - Smooth root-locked WIND-BLOWN HAIR animation (left-to-right breeze + gust ripples)
    plus subtle blue headphone cord sway on STOIC and flowing wavy hair on the woman!
  - Seamless bokeh clean-plate fill behind warped foreground cutouts (rembg isnet-anime)
    so brick arches & glowing streetlights NEVER wobble!
"""

import argparse
import json
import math
import os
import random
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont


# ---------------------------------------------------------------------------
# Helpers & Easing
# ---------------------------------------------------------------------------

def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def ease_out_cubic(t: float) -> float:
    t = clamp(t)
    return 1.0 - (1.0 - t) ** 3


def ease_in_out_cubic(t: float) -> float:
    t = clamp(t)
    return 4 * t * t * t if t < 0.5 else 1 - ((-2 * t + 2) ** 3) / 2


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * clamp(t)


def fit_cover(img: Image.Image, tw: int, th: int) -> Image.Image:
    """Resize and center-crop image to cover (tw, th)."""
    sw, sh = img.size
    scale = max(tw / sw, th / sh)
    nw, nh = int(round(sw * scale)), int(round(sh * scale))
    resized = img.resize((nw, nh), Image.Resampling.LANCZOS)
    x0 = (nw - tw) // 2
    y0 = (nh - th) // 2
    return resized.crop((x0, y0, x0 + tw, y0 + th))


def zoom_crop(img: Image.Image, zoom: float, cx: float = 0.5, cy: float = 0.5) -> Image.Image:
    """Smooth Ken Burns zoom centered at normalized (cx, cy)."""
    w, h = img.size
    if zoom <= 1.0001:
        return img
    cw = w / zoom
    ch = h / zoom
    x0 = clamp(cx * w - cw / 2.0, 0.0, w - cw)
    y0 = clamp(cy * h - ch / 2.0, 0.0, h - ch)
    return img.resize(
        (w, h),
        Image.Resampling.BICUBIC,
        box=(x0, y0, x0 + cw, y0 + ch),
    )


def sample_bilinear(arr: np.ndarray, map_x: np.ndarray, map_y: np.ndarray) -> np.ndarray:
    """Fast vectorized bilinear image sampling for RGB or RGBA float32/uint8 arrays."""
    h, w = arr.shape[:2]
    x = np.clip(map_x, 0.0, w - 1.001)
    y = np.clip(map_y, 0.0, h - 1.001)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = x0 + 1
    y1 = y0 + 1
    dx = (x - x0)[..., None]
    dy = (y - y0)[..., None]

    top = arr[y0, x0] * (1.0 - dx) + arr[y0, x1] * dx
    bot = arr[y1, x0] * (1.0 - dx) + arr[y1, x1] * dx
    return top * (1.0 - dy) + bot * dy


def make_grid(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    """Return float32 (xx, yy) pixel coordinate grids."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return xx, yy


def apply_head_and_hair_rig(
    base_arr: np.ndarray,
    xx: np.ndarray,
    yy: np.ndarray,
    heads: list[dict],
    hairs: list[dict],
    breaths: list[dict],
    t: float,
) -> np.ndarray:
    """
    Live2D-style inverse-mapped 2D rig:
      - heads: neck-pivoted head rotation (angle_deg), subtle nod (nod_x/nod_y)
      - hairs: progressive root-locked wind wave sway (left-to-right gusts)
      - breaths: gentle vertical chest/shoulder breathing
    Zero seam tearing because every mask smoothly feathers to 0 at its pivot & outer edge.
    """
    h, w = base_arr.shape[:2]
    src_x = xx.copy()
    src_y = yy.copy()

    # 1. Head pivot rotation + nod (neck stays anchored smoothly!)
    for hd in heads:
        nx = hd["nx"] * w
        ny = hd["ny"] * h
        hx = hd["hx"] * w
        hy = hd["hy"] * h
        rx = hd["rx"] * w
        ry = hd["ry"] * h

        phase = hd.get("phase", 0.0)
        freq = hd.get("freq", 1.35)
        amp_deg = hd.get("amp_deg", 3.2)
        nod_px = hd.get("nod_px", 0.008) * h
        sway_px = hd.get("sway_px", 0.004) * w

        # Smooth organic dual-sine oscillation (feels alive, never robotic)
        wave = 0.72 * math.sin(t * freq + phase) + 0.28 * math.sin(t * freq * 1.9 + phase * 1.7 + 0.6)
        nod_wave = math.sin(t * freq * 0.9 + phase + 0.9)
        angle = math.radians(amp_deg * wave)
        dx_nod = sway_px * wave
        dy_nod = nod_px * nod_wave

        # Elliptical head weight mask centered above neck
        ex = (xx - hx) / rx
        ey = (yy - hy) / ry
        r2 = ex * ex + ey * ey
        head_w = np.clip(1.0 - r2, 0.0, 1.0) ** 1.35

        # Smooth ramp from neck pivot upward (0 at neck bottom, 1 above neck)
        neck_ramp = np.clip((ny + ry * 0.35 - yy) / (ry * 0.85), 0.0, 1.0)
        neck_ramp = neck_ramp * neck_ramp * (3.0 - 2.0 * neck_ramp)
        w_mask = head_w * neck_ramp

        # Inverse rotation around neck pivot (nx, ny)
        cos_a = math.cos(-angle)
        sin_a = math.sin(-angle)
        rx0 = xx - nx
        ry0 = yy - ny
        rot_x = nx + rx0 * cos_a - ry0 * sin_a - dx_nod
        rot_y = ny + rx0 * sin_a + ry0 * cos_a - dy_nod

        src_x += (rot_x - xx) * w_mask
        src_y += (rot_y - yy) * w_mask

    # 2. Gentle torso/shoulder breathing
    for br in breaths:
        bx = br["cx"] * w
        by = br["cy"] * h
        rx = br["rx"] * w
        ry = br["ry"] * h
        phase = br.get("phase", 0.0)
        freq = br.get("freq", 1.5)
        amp_y = br.get("amp_y", 0.008) * h

        ex = (xx - bx) / rx
        ey = (yy - by) / ry
        bm = np.clip(1.0 - (ex * ex + ey * ey), 0.0, 1.0) ** 1.6
        dy = amp_y * math.sin(t * freq + phase)
        src_y -= dy * bm

    # 3. Wind-blown hair & headphone cord sway (root-locked progressive wave)
    for hr in hairs:
        x0, x1 = hr["x0"] * w, hr["x1"] * w
        y0, y1 = hr["y0"] * h, hr["y1"] * h
        amp_x = hr.get("amp_x", 0.008) * w
        amp_y = hr.get("amp_y", 0.002) * h
        gust_freq = hr.get("gust_freq", 2.2)
        wave_k = hr.get("wave_k", 1.8)
        phase = hr.get("phase", 0.0)
        anchor_y = hr.get("anchor", "top")  # "top" = roots at y0, tips flutter toward y1

        nx = np.clip((xx - x0) / max(1.0, (x1 - x0)), 0.0, 1.0)
        ny = np.clip((yy - y0) / max(1.0, (y1 - y0)), 0.0, 1.0)
        # Soft elliptical region mask
        ex = (nx - 0.5) * 2.0
        ey = (ny - 0.5) * 2.0
        inside = np.clip(1.0 - (ex * ex * 0.85 + ey * ey * 0.70), 0.0, 1.0) ** 1.1

        if anchor_y == "top":
            prog = ny ** 1.35
        elif anchor_y == "bottom":
            prog = (1.0 - ny) ** 1.35
        else:
            prog = 0.5 + 0.5 * ny

        # Gust envelope + travelling wave (left-to-right wind)
        gust = 0.65 + 0.35 * math.sin(t * 0.95 + phase)
        disp_x = (
            amp_x
            * gust
            * (0.45 + 0.55 * np.sin(t * gust_freq + ny * wave_k * math.pi + phase))
        )
        disp_y = amp_y * np.cos(t * gust_freq * 1.1 + nx * 2.5 + phase)

        hm = inside * prog
        # Subtract displacement for inverse sampling so pixels move RIGHT in breeze
        src_x -= disp_x * hm
        src_y -= disp_y * hm

    warped = sample_bilinear(base_arr, src_x, src_y)
    return np.clip(warped, 0, 255).astype(np.uint8)


def make_clean_bokeh_plate(bg_rgb: Image.Image, fg_rgba: Image.Image, dilate_px: int = 16) -> Image.Image:
    """
    Create a seamless clean background plate behind a rembg foreground cutout
    using normalized multi-scale Gaussian inpainting — ideal for softly blurred
    night bokeh so moving character heads NEVER pull/wobble background arches!
    """
    bg = np.array(bg_rgb.convert("RGB"), dtype=np.float32)
    alpha = np.array(fg_rgba.split()[3], dtype=np.float32) / 255.0

    # Dilate mask slightly to cover anti-aliased hair rim
    mask_img = Image.fromarray((alpha * 255).astype(np.uint8), mode="L")
    ksize = max(3, dilate_px | 1)
    mask_img = mask_img.filter(ImageFilter.MaxFilter(ksize))
    mask = (np.array(mask_img, dtype=np.float32) / 255.0)
    valid = np.clip(1.0 - mask, 0.0, 1.0)

    # Normalized Gaussian convolution over valid background pixels
    r_blur = max(18, bg_rgb.height // 24)
    w_img = Image.fromarray((valid * 255.0).astype(np.uint8), mode="L").filter(ImageFilter.GaussianBlur(r_blur))
    w_arr = np.array(w_img, dtype=np.float32) / 255.0
    w_arr = np.maximum(w_arr, 1e-4)[..., None]

    valid_rgb = bg * valid[..., None]
    filled_channels = []
    for c in range(3):
        ch = Image.fromarray(np.clip(valid_rgb[..., c], 0, 255).astype(np.uint8), mode="L")
        ch = ch.filter(ImageFilter.GaussianBlur(r_blur))
        filled_channels.append(np.array(ch, dtype=np.float32) / w_arr[..., 0])
    inpainted = np.stack(filled_channels, axis=-1)

    # Extra soft blend only inside the masked hole (preserve 100% crisp real background outside!)
    soft_m = np.array(
        mask_img.filter(ImageFilter.GaussianBlur(max(4, dilate_px // 2))),
        dtype=np.float32,
    )[..., None] / 255.0
    out = bg * (1.0 - soft_m) + inpainted * soft_m
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")


def chroma_key_green(img: Image.Image, spill_strength: float = 0.9) -> Image.Image:
    """Clean green-dominance chroma keying with gentle despilling."""
    rgba = np.array(img.convert("RGBA"), dtype=np.float32)
    r, g, b = rgba[..., 0], rgba[..., 1], rgba[..., 2]
    max_rb = np.maximum(r, b)
    green_excess = g - max_rb

    low = 26.0
    high = 85.0
    matte = 1.0 - np.clip((green_excess - low) / (high - low), 0.0, 1.0)
    bright_green = (g > 140) & (green_excess > 35)
    matte = np.where(bright_green, 0.0, matte)
    # Remove any faint light-green watermark sparkle in far bottom-right corner
    h, w = matte.shape
    matte[int(h * 0.90):, int(w * 0.86):] = 0.0

    alpha = (matte * 255.0).astype(np.uint8)
    alpha_img = Image.fromarray(alpha, mode="L").filter(ImageFilter.GaussianBlur(radius=0.8))
    alpha_arr = np.array(alpha_img, dtype=np.float32)
    alpha_arr = np.clip((alpha_arr - 28.0) / (230.0 - 28.0), 0.0, 1.0) * 255.0

    g_despilled = np.where(green_excess > 0, g - green_excess * spill_strength, g)
    rgba[..., 1] = np.clip(g_despilled, 0, 255)
    rgba[..., 3] = np.clip(alpha_arr, 0, 255)
    return Image.fromarray(rgba.astype(np.uint8), mode="RGBA")


def crop_to_alpha(img: Image.Image, pad: int = 8) -> Image.Image:
    bbox = img.getbbox()
    if not bbox:
        return img
    w, h = img.size
    return img.crop((
        max(0, bbox[0] - pad),
        max(0, bbox[1] - pad),
        min(w, bbox[2] + pad),
        min(h, bbox[3] + pad),
    ))


def load_font(fonts_dir: Path, filename: str, size: int) -> ImageFont.FreeTypeFont:
    path = fonts_dir / filename
    if path.exists():
        return ImageFont.truetype(str(path), size)
    fallback = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    if os.path.exists(fallback):
        return ImageFont.truetype(fallback, size)
    return ImageFont.load_default()


def add_vignette(arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return np.clip(arr * mask, 0, 255)


def make_vignette_mask(w: int, h: int, strength: float = 0.50) -> np.ndarray:
    y, x = np.ogrid[:h, :w]
    nx = (x - w / 2.0) / (w / 2.0)
    ny = (y - h / 2.0) / (h / 2.0)
    dist = np.sqrt(nx * nx + ny * ny) / math.sqrt(2.0)
    vig = 1.0 - strength * np.clip((dist - 0.35) / 0.65, 0.0, 1.0) ** 1.6
    return vig[..., None].astype(np.float32)


def make_glow_text_layer(
    size: tuple[int, int],
    lines: list[tuple[str, ImageFont.FreeTypeFont, tuple[int, int, int], int, int]],
    glow_color: tuple[int, int, int],
    glow_radius: int = 16,
    glow_strength: float = 0.9,
    angle: float = 0.0,
) -> Image.Image:
    w, h = size
    base = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(base)
    glow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(glow)

    for text, font, color, cx, cy in lines:
        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        tx = cx - tw // 2 - bbox[0]
        ty = cy - th // 2 - bbox[1]
        gdraw.text((tx, ty), text, font=font, fill=(*glow_color, 255))
        draw.text((tx + 4, ty + 6), text, font=font, fill=(10, 0, 0, 185))
        draw.text((tx, ty), text, font=font, fill=(*color, 255))

    glow = glow.filter(ImageFilter.GaussianBlur(radius=glow_radius))
    if glow_strength != 1.0:
        r, g, b, a = glow.split()
        a = a.point(lambda p: int(clamp(p * glow_strength, 0, 255)))
        glow = Image.merge("RGBA", (r, g, b, a))

    out = Image.alpha_composite(glow, base)
    if abs(angle) > 0.01:
        out = out.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False)
    return out


def make_rembg_cutout(img: Image.Image) -> Image.Image:
    """Segment the foreground characters using rembg (preferring isnet-anime)."""
    from rembg import new_session, remove

    for model_name in ("isnet-anime", "u2net"):
        try:
            print(f"[rembg] Running foreground segmentation with '{model_name}'...")
            session = new_session(model_name)
            cut = remove(img.convert("RGB"), session=session, post_process_mask=True)
            cut_rgba = cut.convert("RGBA")
            r, g, b, a = cut_rgba.split()
            a = a.filter(ImageFilter.GaussianBlur(radius=1.0))
            return Image.merge("RGBA", (r, g, b, a))
        except Exception as exc:
            print(f"[rembg] '{model_name}' failed: {exc}")
    raise RuntimeError("All rembg segmentation models failed.")


def is_probably_greenscreen(img: Image.Image) -> bool:
    arr = np.array(img.convert("RGB"), dtype=np.float32)
    h, w, _ = arr.shape
    patches = [
        arr[0:min(20, h), 0:min(20, w)],
        arr[0:min(20, h), max(0, w - 20):w],
        arr[max(0, h - 20):h, 0:min(20, w)],
        arr[max(0, h - 20):h, max(0, w - 20):w],
    ]
    means = [p.mean(axis=(0, 1)) for p in patches]
    green_hits = sum(1 for r, g, b in means if g > 140 and (g - max(r, b)) > 55)
    return green_hits >= 2


def extract_foreground_smart(img: Image.Image) -> Image.Image:
    if is_probably_greenscreen(img):
        print("[cutout] Detected green screen -> using chroma key + despill")
        return crop_to_alpha(chroma_key_green(img))
    print("[cutout] No flat green screen detected -> using rembg segmentation")
    return crop_to_alpha(make_rembg_cutout(img))


def load_config(assets_dir: Path) -> dict:
    cfg = {
        "rose_start_x": 0.308,
        "rose_start_y": 0.625,
        "char_height_ratio": 0.99,
        "char_center_x": 0.225,
        "char_bottom_y": 0.996,
        "rose_height_ratio": 0.175,
        "couple_bg_focus_x": 0.72,
        "couple_bg_focus_y": 0.50,
        "shot1_love_cx": 0.465,
        "shot1_love_cy1": 0.255,
        "shot1_love_cy2": 0.365,
        "shot2_love_cx": 0.815,
        "shot2_love_cy1": 0.415,
        "shot2_love_cy2": 0.535,
    }
    cfg_path = assets_dir / "layout.json"
    if cfg_path.exists():
        cfg.update(json.loads(cfg_path.read_text(encoding="utf-8")))
    return cfg


def create_ember_particles(count: int, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    parts = []
    for _ in range(count):
        parts.append({
            "x": rng.uniform(0.18, 0.82),
            "y": rng.uniform(0.15, 0.92),
            "vx": rng.uniform(-0.015, 0.015),
            "vy": rng.uniform(-0.065, -0.022),
            "r": rng.uniform(2.0, 6.2),
            "phase": rng.uniform(0, math.tau),
            "freq": rng.uniform(2.0, 6.5),
            "kind": rng.choice(["dot", "dot", "spark"]),
            "color": rng.choice([
                (255, 224, 52),
                (255, 190, 28),
                (255, 120, 24),
                (255, 245, 140),
            ]),
        })
    return parts


def create_rain_streaks(count: int = 48, seed: int = 77) -> list[dict]:
    rng = random.Random(seed)
    drops = []
    for _ in range(count):
        drops.append({
            "x": rng.uniform(0.0, 1.0),
            "y": rng.uniform(0.0, 1.0),
            "speed": rng.uniform(0.45, 0.92),
            "len": rng.uniform(0.035, 0.085),
            "alpha": rng.randint(28, 70),
        })
    return drops


def draw_rain_layer(canvas: Image.Image, drops: list[dict], t: float) -> None:
    w, h = canvas.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    wind_slope = 0.14  # gentle left-to-right wind angle matching hair sway!
    for d in drops:
        y = (d["y"] + d["speed"] * t) % 1.15 - 0.10
        x = (d["x"] + d["speed"] * wind_slope * t) % 1.15 - 0.08
        x0, y0 = int(x * w), int(y * h)
        x1, y1 = int((x + d["len"] * wind_slope) * w), int((y + d["len"]) * h)
        draw.line((x0, y0, x1, y1), fill=(220, 228, 255, d["alpha"]), width=max(1, h // 900))
    canvas.alpha_composite(overlay, (0, 0))


def build_outro_logo(text: str, fonts_dir: Path, size: tuple[int, int]) -> Image.Image:
    w, h = size
    font_size = int(h * 0.42)
    font = load_font(fonts_dir, "Anton-Regular.ttf", font_size)
    tmp = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(tmp)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    tx = (w - tw) // 2 - bbox[0]
    ty = (h - th) // 2 - bbox[1]
    draw.text((tx, ty), text, font=font, fill=(228, 12, 12, 255))

    crop = tmp.crop((
        max(0, (w - tw) // 2 - 20), max(0, (h - th) // 2 - 20),
        min(w, (w + tw) // 2 + 20), min(h, (h + th) // 2 + 20),
    ))
    stretched_w = int(crop.width * 0.68)
    stretched_h = int(crop.height * 1.18)
    stretched = crop.resize((stretched_w, stretched_h), Image.Resampling.LANCZOS)

    arr = np.array(stretched, dtype=np.float32)
    rng = np.random.default_rng(7)
    for _ in range(28):
        sx = int(rng.integers(0, stretched_w))
        sy0 = int(rng.integers(0, max(1, stretched_h - 40)))
        sy1 = min(stretched_h, sy0 + int(rng.integers(14, 70)))
        arr[sy0:sy1, sx:min(stretched_w, sx + 1), 3] *= 0.25
    stretched = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGBA")

    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    canvas.alpha_composite(stretched, ((w - stretched_w) // 2, (h - stretched_h) // 2))

    glow = canvas.filter(ImageFilter.GaussianBlur(radius=max(6, h // 90)))
    r, g, b, a = glow.split()
    a = a.point(lambda p: int(clamp(p * 0.55, 0, 255)))
    glow = Image.merge("RGBA", (r, g, b, a))
    return Image.alpha_composite(glow, canvas)


def prebuild_love_me_variants(
    fonts_dir: Path,
    frame_size: tuple[int, int],
    mode: str = "side",
    cx_norm: float = 0.875,
    cy1_norm: float = 0.435,
    cy2_norm: float = 0.545,
) -> list[Image.Image]:
    w, h = frame_size
    font_files = [
        "RubikWetPaint-Regular.ttf",
        "PermanentMarker-Regular.ttf",
        "Creepster-Regular.ttf",
    ]
    variants = []
    for idx, fname in enumerate(font_files):
        if mode == "side":
            fsize = int(h * (0.095 if idx != 2 else 0.11))
            font = load_font(fonts_dir, fname, fsize)
            cx = int(w * cx_norm)
            cy1 = int(h * cy1_norm)
            cy2 = int(h * cy2_norm)
            lines = [
                ("LOVE", font, (228, 18, 18), cx, cy1),
                ("ME", font, (228, 18, 18), cx + int(w * 0.006 * (idx - 1)), cy2),
            ]
            variants.append(
                make_glow_text_layer(
                    (w, h), lines, glow_color=(210, 0, 0),
                    glow_radius=max(8, h // 75), glow_strength=0.95,
                    angle=(-2.5 if idx == 0 else (1.5 if idx == 1 else -4.0)),
                )
            )
        else:
            fsize = int(h * (0.285 if idx != 2 else 0.31))
            font = load_font(fonts_dir, fname, fsize)
            cx = int(w * 0.50)
            cy1 = int(h * 0.225)
            cy2 = int(h * 0.545)
            lines = [
                ("LOVE", font, (220, 12, 12), cx, cy1),
                ("ME", font, (220, 12, 12), cx, cy2),
            ]
            variants.append(
                make_glow_text_layer(
                    (w, h), lines, glow_color=(180, 0, 0),
                    glow_radius=max(12, h // 52), glow_strength=0.85,
                    angle=(-2.0 if idx == 0 else (-0.8 if idx == 1 else -3.0)),
                )
            )
    return variants


def paste_alpha(dst: Image.Image, src: Image.Image, x: int, y: int, opacity: float = 1.0) -> None:
    if opacity <= 0.001:
        return
    if opacity < 0.999:
        r, g, b, a = src.split()
        a = a.point(lambda p: int(p * opacity))
        src = Image.merge("RGBA", (r, g, b, a))
    dst.alpha_composite(src, (x, y))


def render(args: argparse.Namespace) -> None:
    assets_dir = Path(args.assets)
    fonts_dir = Path(args.fonts)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    W, H = (int(v) for v in args.resolution.lower().split("x"))
    FPS = int(args.fps)
    TOTAL_DUR = 22.833333
    TOTAL_FRAMES = int(round(TOTAL_DUR * FPS))

    T_INTRO_END = 3.7667
    T_SHOT1_END = 9.7333
    T_SHOT2_END = 12.6667
    T_SHOT3_END = 15.7667

    cfg = load_config(assets_dir)
    vignette = make_vignette_mask(W, H, strength=0.48)
    rng_grain = np.random.default_rng(123)
    rain_drops = create_rain_streaks(52, seed=77)

    print(f"[render v2] Target: {W}x{H} @ {FPS}fps ({TOTAL_FRAMES} frames = {TOTAL_DUR:.2f}s)")

    # --- Load & prepare all assets ---
    print("[assets] Loading images...")
    bg_couple_raw = Image.open(assets_dir / "scene1_bg_couple.png").convert("RGB")
    bg_couple = fit_cover(bg_couple_raw, W, H)

    # Cutout distant couple for clean moving-head + hair animation WITHOUT warping courtyard arches!
    print("[assets] Segmenting Shot 1 distant couple for moving-head rig...")
    bg_couple_fg = make_rembg_cutout(bg_couple)
    # Zero out any accidental left-half mask noise (couple lives strictly on x > 0.56!)
    s1_fg_arr = np.array(bg_couple_fg, dtype=np.uint8)
    s1_fg_arr[:, :int(W * 0.56), 3] = 0
    bg_couple_fg = Image.fromarray(s1_fg_arr, mode="RGBA")
    bg_couple_plate = make_clean_bokeh_plate(bg_couple, bg_couple_fg, dilate_px=max(10, H // 60))

    # Full-body STOIC foreground (scaled BIGGER — filling ~99% frame height, still 100% head-to-toe!)
    char_raw = Image.open(assets_dir / "scene1_char_full.png")
    char_fg = extract_foreground_smart(char_raw)
    target_char_h = int(H * cfg["char_height_ratio"])
    target_char_w = int(round(char_fg.width * (target_char_h / char_fg.height)))
    char_fg = char_fg.resize((target_char_w, target_char_h), Image.Resampling.LANCZOS)
    c_rgb = ImageEnhance.Brightness(char_fg.convert("RGB")).enhance(0.89)
    char_fg = Image.merge("RGBA", (*c_rgb.split(), char_fg.split()[3]))
    char_fg_np = np.array(char_fg, dtype=np.float32)
    char_xx, char_yy = make_grid(target_char_h, target_char_w)

    # Contact shadow grounded tightly beneath STOIC's bigger sneakers
    shadow_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    sh_draw = ImageDraw.Draw(shadow_layer)
    sh_cx = int(W * cfg["char_center_x"])
    sh_cy = int(H * cfg["char_bottom_y"] - H * 0.012)
    sh_draw.ellipse(
        (sh_cx - int(target_char_w * 0.44), sh_cy - int(H * 0.025),
         sh_cx + int(target_char_w * 0.44), sh_cy + int(H * 0.030)),
        fill=(4, 3, 7, 175),
    )
    shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=max(8, H // 60)))

    # Single falling crimson rose
    rose_raw = Image.open(assets_dir / "rose_single.png")
    rose_fg = extract_foreground_smart(rose_raw)
    target_rose_h = int(H * cfg["rose_height_ratio"])
    target_rose_w = int(round(rose_fg.width * (target_rose_h / rose_fg.height)))
    rose_fg = rose_fg.resize((target_rose_w, target_rose_h), Image.Resampling.LANCZOS)

    # Shot 2: Full-face + upper-body shocked STOIC with clean bokeh plate + moving-head rig!
    shocked_raw = Image.open(assets_dir / "scene2_shocked_full.png").convert("RGB")
    shocked_base = fit_cover(shocked_raw, W, H)
    shocked_arr = np.array(shocked_base, dtype=np.float32)
    shocked_arr[..., 0] *= 0.96
    shocked_arr[..., 1] *= 0.88
    shocked_arr[..., 2] *= 1.07
    shocked_base = Image.fromarray(np.clip(shocked_arr, 0, 255).astype(np.uint8), mode="RGB")
    print("[assets] Segmenting Shot 2 shocked STOIC for moving-head + hair rig...")
    shocked_fg = make_rembg_cutout(shocked_base)
    shocked_plate = make_clean_bokeh_plate(shocked_base, shocked_fg, dilate_px=max(14, H // 46))
    shocked_fg_np = np.array(shocked_fg, dtype=np.float32)

    # Shot 3: Close-up couple with clean bokeh plate + giant depth-layered LOVE ME + moving-head rig!
    couple_cu_raw = Image.open(assets_dir / "scene3_couple_closeup.png").convert("RGB")
    couple_cu_bg = fit_cover(couple_cu_raw, W, H)
    print("[assets] Segmenting Shot 3 close-up couple for depth text + moving-head rig...")
    couple_cu_fg = make_rembg_cutout(couple_cu_bg)
    couple_cu_plate = make_clean_bokeh_plate(couple_cu_bg, couple_cu_fg, dilate_px=max(12, H // 50))
    couple_cu_fg_np = np.array(couple_cu_fg, dtype=np.float32)

    # Reusable full-frame grids & Shot 1 bg cutout grid
    full_xx, full_yy = make_grid(H, W)
    bg_couple_fg_np = np.array(bg_couple_fg, dtype=np.float32)

    # -----------------------------------------------------------------------
    # Verified Neck-Pivot Moving Head & Wind-Hair Rig Specs (from grids!)
    # -----------------------------------------------------------------------
    RIG_S1_STOIC = {
        "heads": [
            {"nx": 0.51, "ny": 0.145, "hx": 0.51, "hy": 0.085, "rx": 0.22, "ry": 0.115,
             "amp_deg": 4.5, "nod_px": 0.006, "sway_px": 0.005, "freq": 1.55, "phase": 0.0}
        ],
        "hairs": [
            {"x0": 0.25, "x1": 0.76, "y0": 0.00, "y1": 0.14, "amp_x": 0.028, "amp_y": 0.005,
             "gust_freq": 3.1, "wave_k": 1.7, "phase": 0.3, "anchor": "bottom"}
        ],
        "breaths": [
            {"cx": 0.50, "cy": 0.33, "rx": 0.40, "ry": 0.20, "amp_y": 0.007, "freq": 1.65, "phase": 0.8}
        ],
    }

    RIG_S1_COUPLE = {
        "heads": [
            # Man (distant right-center)
            {"nx": 0.71, "ny": 0.270, "hx": 0.72, "hy": 0.205, "rx": 0.058, "ry": 0.080,
             "amp_deg": 3.2, "nod_px": 0.004, "sway_px": 0.002, "freq": 1.35, "phase": 0.4},
            # Woman (distant right)
            {"nx": 0.80, "ny": 0.360, "hx": 0.80, "hy": 0.298, "rx": 0.058, "ry": 0.075,
             "amp_deg": 3.2, "nod_px": 0.004, "sway_px": 0.002, "freq": 1.35, "phase": 2.6},
        ],
        "hairs": [
            # Woman flowing hair
            {"x0": 0.79, "x1": 0.87, "y0": 0.29, "y1": 0.52, "amp_x": 0.006, "amp_y": 0.001,
             "gust_freq": 3.0, "wave_k": 2.2, "phase": 0.5, "anchor": "top"},
            # Man hair tips
            {"x0": 0.67, "x1": 0.76, "y0": 0.14, "y1": 0.24, "amp_x": 0.004, "amp_y": 0.001,
             "gust_freq": 2.8, "wave_k": 1.6, "phase": 0.1, "anchor": "bottom"},
        ],
        "breaths": [
            {"cx": 0.70, "cy": 0.42, "rx": 0.08, "ry": 0.14, "amp_y": 0.004, "freq": 1.4, "phase": 0.2},
            {"cx": 0.80, "cy": 0.48, "rx": 0.07, "ry": 0.13, "amp_y": 0.004, "freq": 1.4, "phase": 1.7},
        ],
    }

    RIG_S2_SHOCKED = {
        "heads": [
            {"nx": 0.39, "ny": 0.500, "hx": 0.40, "hy": 0.290, "rx": 0.185, "ry": 0.255,
             "amp_deg": 4.6, "nod_px": 0.012, "sway_px": 0.006, "freq": 1.75, "phase": 0.2}
        ],
        "hairs": [
            # White hair locks blowing left-to-right
            {"x0": 0.25, "x1": 0.53, "y0": 0.03, "y1": 0.29, "amp_x": 0.016, "amp_y": 0.004,
             "gust_freq": 3.4, "wave_k": 2.0, "phase": 0.0, "anchor": "bottom"},
            # Subtle royal blue headphone cord sway across chest
            {"x0": 0.30, "x1": 0.48, "y0": 0.42, "y1": 0.72, "amp_x": 0.009, "amp_y": 0.002,
             "gust_freq": 2.6, "wave_k": 2.0, "phase": 1.2, "anchor": "top"},
        ],
        "breaths": [
            {"cx": 0.39, "cy": 0.76, "rx": 0.30, "ry": 0.26, "amp_y": 0.011, "freq": 1.9, "phase": 1.1}
        ],
    }

    RIG_S3_COUPLE = {
        "heads": [
            # Man (left-center)
            {"nx": 0.50, "ny": 0.475, "hx": 0.508, "hy": 0.370, "rx": 0.095, "ry": 0.125,
             "amp_deg": 4.8, "nod_px": 0.010, "sway_px": 0.005, "freq": 1.55, "phase": 0.3},
            # Woman (right-center)
            {"nx": 0.642, "ny": 0.600, "hx": 0.640, "hy": 0.500, "rx": 0.095, "ry": 0.120,
             "amp_deg": 4.8, "nod_px": 0.009, "sway_px": 0.005, "freq": 1.55, "phase": 2.5},
        ],
        "hairs": [
            # Woman long wavy hair flowing in wind
            {"x0": 0.64, "x1": 0.77, "y0": 0.49, "y1": 0.84, "amp_x": 0.018, "amp_y": 0.004,
             "gust_freq": 3.2, "wave_k": 2.5, "phase": 0.4, "anchor": "top"},
            # Man messy hair tips
            {"x0": 0.43, "x1": 0.59, "y0": 0.26, "y1": 0.42, "amp_x": 0.011, "amp_y": 0.002,
             "gust_freq": 3.0, "wave_k": 1.9, "phase": 0.0, "anchor": "bottom"},
        ],
        "breaths": [
            {"cx": 0.46, "cy": 0.70, "rx": 0.12, "ry": 0.22, "amp_y": 0.009, "freq": 1.6, "phase": 0.5},
            {"cx": 0.64, "cy": 0.76, "rx": 0.11, "ry": 0.20, "amp_y": 0.009, "freq": 1.6, "phase": 2.0},
        ],
    }

    # Blur caches for buttery Shot 1 rack focus
    print("[cache] Prebuilding typography & blur caches...")
    bg_plate_blur = bg_couple_plate.filter(ImageFilter.GaussianBlur(radius=max(11, H // 40)))
    blur_r_bg = max(11, H // 40)
    blur_r_fg = max(5, H // 130)
    rose_blur_soft = rose_fg.filter(ImageFilter.GaussianBlur(radius=blur_r_fg))

    # Intro text layers
    intro_font_1 = load_font(fonts_dir, "BebasNeue-Regular.ttf", int(H * 0.088))
    intro_font_2 = load_font(fonts_dir, "Anton-Regular.ttf", int(H * 0.118))
    intro_line1 = make_glow_text_layer(
        (W, H),
        [("I SURVIVED ALL THE SNAKES,", intro_font_1, (255, 240, 200), W // 2, int(H * 0.415))],
        glow_color=(255, 196, 110), glow_radius=max(8, H // 70), glow_strength=0.65,
    )
    intro_line2 = make_glow_text_layer(
        (W, H),
        [("BUT A BUTTERFLY KILLED ME.", intro_font_2, (226, 14, 14), W // 2, int(H * 0.545))],
        glow_color=(220, 0, 0), glow_radius=max(12, H // 52), glow_strength=0.95,
    )

    love_side_s1 = prebuild_love_me_variants(
        fonts_dir, (W, H), mode="side",
        cx_norm=cfg.get("shot1_love_cx", 0.465),
        cy1_norm=cfg.get("shot1_love_cy1", 0.255),
        cy2_norm=cfg.get("shot1_love_cy2", 0.365),
    )
    love_side_s2 = prebuild_love_me_variants(
        fonts_dir, (W, H), mode="side",
        cx_norm=cfg.get("shot2_love_cx", 0.815),
        cy1_norm=cfg.get("shot2_love_cy1", 0.415),
        cy2_norm=cfg.get("shot2_love_cy2", 0.535),
    )
    love_behind_variants = prebuild_love_me_variants(fonts_dir, (W, H), mode="behind")

    wm_font = load_font(fonts_dir, "PermanentMarker-Regular.ttf", int(H * 0.036))
    wm_layer = make_glow_text_layer(
        (W, H),
        [(args.watermark, wm_font, (255, 205, 85), W // 2, int(H * 0.945))],
        glow_color=(220, 45, 20), glow_radius=max(4, H // 160), glow_strength=0.75,
    )

    outro_logo = build_outro_logo(args.outro_text, fonts_dir, (W, H))
    embers = create_ember_particles(36, seed=99)

    preview_times = [0.8, 2.8, 4.5, 5.7, 7.6, 9.2, 10.6, 12.1, 13.5, 15.0, 17.5, 21.0]
    preview_frames: dict[int, Image.Image] = {int(round(pt * FPS)): None for pt in preview_times}

    # --- Spawn FFmpeg pipe encoder ---
    audio_path = assets_dir / "audio.m4a"
    ffmpeg_cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-i", str(audio_path),
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest",
        str(out_path),
    ]
    print("[ffmpeg] Starting encode pipeline...")
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    char_base_x = int(W * cfg["char_center_x"] - target_char_w / 2)
    char_base_y = int(H * cfg["char_bottom_y"] - target_char_h)

    try:
        for i in range(TOTAL_FRAMES):
            t = i / FPS

            # ---------------------------------------------------------------
            # INTRO CARD (0.00s - 3.77s)
            # ---------------------------------------------------------------
            if t < T_INTRO_END:
                canvas = Image.new("RGBA", (W, H), (4, 2, 3, 255))
                a1 = ease_out_cubic(t / 0.35)
                a2 = ease_out_cubic((t - 1.95) / 0.35) if t >= 1.95 else 0.0
                paste_alpha(canvas, intro_line1, 0, 0, a1)
                paste_alpha(canvas, intro_line2, 0, 0, a2)
                zoom = lerp(1.00, 1.04, t / T_INTRO_END)
                frame = zoom_crop(canvas.convert("RGB"), zoom, 0.5, 0.5)
                if t > T_INTRO_END - 0.14:
                    frame = ImageEnhance.Brightness(frame).enhance(clamp((T_INTRO_END - t) / 0.14))

            # ---------------------------------------------------------------
            # SHOT 1: BIGGER FULL-BODY STOIC + MOVING HEADS + WIND + ROSE
            # ---------------------------------------------------------------
            elif t < T_SHOT1_END:
                st = t - T_INTRO_END
                sdur = T_SHOT1_END - T_INTRO_END
                rf = ease_in_out_cubic((st - 2.15) / 1.05)

                # Animate distant couple with moving head & hair over clean static courtyard!
                bg_couple_anim = Image.fromarray(
                    apply_head_and_hair_rig(
                        bg_couple_fg_np, full_xx, full_yy,
                        RIG_S1_COUPLE["heads"], RIG_S1_COUPLE["hairs"], RIG_S1_COUPLE["breaths"],
                        st,
                    ),
                    mode="RGBA",
                )
                bg_sharp = bg_couple_plate.convert("RGBA")
                bg_sharp.alpha_composite(bg_couple_anim, (0, 0))
                bg_sharp_rgb = bg_sharp.convert("RGB")
                bg_blur_now = bg_sharp_rgb.filter(ImageFilter.GaussianBlur(radius=blur_r_bg))

                # Keep background gently wider so STOIC feels bigger in the foreground!
                bg_zoom = lerp(1.00, 1.045, st / sdur)
                bg_frame = Image.blend(bg_blur_now, bg_sharp_rgb, rf)
                bg_frame = zoom_crop(
                    bg_frame, bg_zoom,
                    cfg["couple_bg_focus_x"], cfg["couple_bg_focus_y"],
                )
                bg_frame = ImageEnhance.Brightness(bg_frame).enhance(lerp(0.84, 0.94, rf))
                canvas = bg_frame.convert("RGBA")

                # Animate full-body STOIC (neck-pivoted head tilt + wind white hair + breathing!)
                canvas.alpha_composite(shadow_layer, (0, 0))
                stoic_anim = Image.fromarray(
                    apply_head_and_hair_rig(
                        char_fg_np, char_xx, char_yy,
                        RIG_S1_STOIC["heads"], RIG_S1_STOIC["hairs"], RIG_S1_STOIC["breaths"],
                        st,
                    ),
                    mode="RGBA",
                )
                if rf > 0.02:
                    stoic_soft = stoic_anim.filter(ImageFilter.GaussianBlur(radius=blur_r_fg))
                    stoic_anim = Image.blend(stoic_anim, stoic_soft, rf * 0.85)
                paste_alpha(canvas, stoic_anim, char_base_x, char_base_y, 1.0)

                # Slow-mo falling crimson rose right beneath his open right fingers
                drop_start = 0.20
                drop_dur = 2.65
                if st >= drop_start:
                    dp = clamp((st - drop_start) / drop_dur)
                    fall_eased = 0.25 * dp + 0.75 * (dp * dp)
                    rx_center = W * cfg["rose_start_x"] + math.sin(dp * math.pi * 2.2) * (W * 0.018)
                    ry_center = lerp(H * cfg["rose_start_y"], H * 0.91, fall_eased)
                    angle = lerp(-10.0, 26.0, dp) + math.sin(dp * math.pi * 3.0) * 6.0
                    rose_cur = Image.blend(rose_fg, rose_blur_soft, rf * 0.85)
                    rose_rot = rose_cur.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)
                    paste_alpha(
                        canvas, rose_rot,
                        int(round(rx_center - rose_rot.width / 2)),
                        int(round(ry_center - rose_rot.height / 2)),
                        1.0 if dp < 0.92 else clamp((1.0 - dp) / 0.08),
                    )

                # Drifting diagonal rain matching wind direction!
                draw_rain_layer(canvas, rain_drops, t)

                # Cycling red LOVE ME in the dark archway gap
                v_idx = int(st / 0.48) % len(love_side_s1)
                lm = love_side_s1[v_idx]
                jitter_x = int(round(math.sin(st * 29.0) * (W * 0.002)))
                jitter_y = int(round(math.cos(st * 23.0) * (H * 0.002)))
                paste_alpha(canvas, lm, jitter_x, jitter_y, ease_out_cubic(st / 0.30))

                paste_alpha(canvas, wm_layer, 0, 0, 0.85)
                frame = canvas.convert("RGB")
                if st < 0.22:
                    frame = ImageEnhance.Brightness(frame).enhance(clamp(st / 0.22))

            # ---------------------------------------------------------------
            # SHOT 2: BIGGER SHOCKED STOIC + MOVING HEAD + WIND HAIR & CORD
            # ---------------------------------------------------------------
            elif t < T_SHOT2_END:
                st = t - T_SHOT1_END
                sdur = T_SHOT2_END - T_SHOT1_END

                stoic_s2_anim = Image.fromarray(
                    apply_head_and_hair_rig(
                        shocked_fg_np, full_xx, full_yy,
                        RIG_S2_SHOCKED["heads"], RIG_S2_SHOCKED["hairs"], RIG_S2_SHOCKED["breaths"],
                        st,
                    ),
                    mode="RGBA",
                )
                s2_canvas = shocked_plate.convert("RGBA")
                s2_canvas.alpha_composite(stoic_s2_anim, (0, 0))
                draw_rain_layer(s2_canvas, rain_drops, t)

                # Slightly closer, bolder framing on his face & upper body!
                zoom = lerp(1.06, 1.18, ease_out_cubic(st / sdur))
                shake_amp = lerp(W * 0.0055, W * 0.0018, st / sdur)
                cx = 0.415 + math.sin(st * 37.0) * (shake_amp / W)
                cy = 0.35 + math.cos(st * 43.0) * (shake_amp / H)
                shot = zoom_crop(s2_canvas.convert("RGB"), zoom, cx, cy)
                canvas = shot.convert("RGBA")

                v_idx = int(st / 0.44) % len(love_side_s2)
                lm = love_side_s2[v_idx]
                jitter_x = int(round(math.sin(st * 31.0) * (W * 0.003)))
                jitter_y = int(round(math.cos(st * 27.0) * (H * 0.003)))
                paste_alpha(canvas, lm, jitter_x, jitter_y, 0.96)

                frame = canvas.convert("RGB")
                if st < 0.14:
                    frame = ImageEnhance.Contrast(frame).enhance(lerp(1.35, 1.0, st / 0.14))

            # ---------------------------------------------------------------
            # SHOT 3: CLOSE-UP COUPLE + DEPTH 'LOVE ME' + MOVING HEADS & HAIR
            # ---------------------------------------------------------------
            elif t < T_SHOT3_END:
                st = t - T_SHOT2_END
                sdur = T_SHOT3_END - T_SHOT2_END
                zoom = lerp(1.00, 1.065, ease_in_out_cubic(st / sdur))

                # Layer 1: Clean static courtyard bokeh plate
                bg_layer = zoom_crop(couple_cu_plate, zoom, 0.50, 0.48).convert("RGBA")
                # Layer 2: Giant distressed crimson LOVE ME physically BEHIND the couple
                v_idx = int(st / 0.52) % len(love_behind_variants)
                behind_txt = zoom_crop(love_behind_variants[v_idx], lerp(1.00, 1.045, st / sdur), 0.50, 0.45)
                bg_layer.alpha_composite(behind_txt, (0, 0))
                # Layer 3: Moving-head + wind-blown wavy hair couple OVER the text!
                fg_anim = Image.fromarray(
                    apply_head_and_hair_rig(
                        couple_cu_fg_np, full_xx, full_yy,
                        RIG_S3_COUPLE["heads"], RIG_S3_COUPLE["hairs"], RIG_S3_COUPLE["breaths"],
                        st,
                    ),
                    mode="RGBA",
                )
                fg_layer = zoom_crop(fg_anim, zoom, 0.50, 0.48)
                bg_layer.alpha_composite(fg_layer, (0, 0))
                draw_rain_layer(bg_layer, rain_drops, t)

                frame = bg_layer.convert("RGB")
                if t > T_SHOT3_END - 0.30:
                    frame = ImageEnhance.Brightness(frame).enhance(clamp((T_SHOT3_END - t) / 0.30))

            # ---------------------------------------------------------------
            # OUTRO: CONDENSED RED 'STOIC' + GOLDEN EMBERS (15.77 - 22.83s)
            # ---------------------------------------------------------------
            else:
                st = t - T_SHOT3_END
                sdur = TOTAL_DUR - T_SHOT3_END
                canvas = Image.new("RGBA", (W, H), (0, 0, 0, 255))

                scale = lerp(0.76, 1.12, ease_out_cubic(st / sdur))
                nw, nh = int(round(W * scale)), int(round(H * scale))
                logo_scaled = outro_logo.resize((nw, nh), Image.Resampling.BICUBIC)
                px = (W - nw) // 2
                py = (H - nh) // 2
                if scale <= 1.0:
                    canvas.alpha_composite(logo_scaled, (px, py))
                else:
                    crop_x = (nw - W) // 2
                    crop_y = (nh - H) // 2
                    canvas.alpha_composite(logo_scaled.crop((crop_x, crop_y, crop_x + W, crop_y + H)), (0, 0))

                draw = ImageDraw.Draw(canvas)
                for p in embers:
                    ex = ((p["x"] + p["vx"] * st) % 0.72) + 0.14
                    ey = (p["y"] + p["vy"] * st) % 0.88 + 0.06
                    flicker = 0.45 + 0.55 * (0.5 + 0.5 * math.sin(st * p["freq"] + p["phase"]))
                    alpha_val = int(clamp(flicker * 245, 0, 255))
                    sx, sy = int(ex * W), int(ey * H)
                    rr = max(1.5, p["r"] * (H / 720.0))
                    col = (*p["color"], alpha_val)
                    if p["kind"] == "dot":
                        draw.ellipse((sx - rr, sy - rr, sx + rr, sy + rr), fill=col)
                    else:
                        draw.line((sx, sy, sx + int(rr * 1.4), sy - int(rr * 2.2)), fill=col, width=max(1, int(rr * 0.6)))

                frame = canvas.convert("RGB")
                if st < 0.25:
                    frame = ImageEnhance.Brightness(frame).enhance(clamp(st / 0.25))
                elif t > TOTAL_DUR - 0.55:
                    frame = ImageEnhance.Brightness(frame).enhance(clamp((TOTAL_DUR - t) / 0.55))

            arr = np.array(frame, dtype=np.float32)
            if T_INTRO_END <= t < T_SHOT3_END:
                arr = add_vignette(arr, vignette)
                grain = rng_grain.normal(0.0, 2.2, (H, W, 1)).astype(np.float32)
                arr = np.clip(arr + grain, 0, 255)
            out_rgb = arr.astype(np.uint8)

            if i in preview_frames:
                preview_frames[i] = Image.fromarray(out_rgb, mode="RGB")

            proc.stdin.write(out_rgb.tobytes())
            if i % (FPS * 2) == 0 or i == TOTAL_FRAMES - 1:
                print(f"[render v2] {i + 1}/{TOTAL_FRAMES} ({100.0 * (i + 1) / TOTAL_FRAMES:.1f}%)")

        proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg exited with code {ret}")
    except Exception:
        proc.kill()
        raise

    if args.preview:
        cols, rows = 4, 3
        tw, th = 480, 270
        sheet = Image.new("RGB", (cols * tw, rows * th), (10, 10, 10))
        sdraw = ImageDraw.Draw(sheet)
        pfont = load_font(fonts_dir, "BebasNeue-Regular.ttf", 28)
        for idx, (fidx, img) in enumerate(sorted(preview_frames.items())):
            if img is None:
                continue
            tile = img.resize((tw, th), Image.Resampling.LANCZOS)
            ox = (idx % cols) * tw
            oy = (idx // cols) * th
            sheet.paste(tile, (ox, oy))
            label = f"{fidx / FPS:.1f}s"
            sdraw.rectangle((ox + 8, oy + 8, ox + 84, oy + 40), fill=(0, 0, 0))
            sdraw.text((ox + 16, oy + 9), label, font=pfont, fill=(255, 220, 60))
        Path(args.preview).parent.mkdir(parents=True, exist_ok=True)
        sheet.save(args.preview, quality=92)
        print(f"[preview] Saved contact sheet -> {args.preview}")

    print(f"[done] Rendered video v2 -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets", default="assets")
    parser.add_argument("--fonts", default="fonts")
    parser.add_argument("--output", default="out/stoic_love_me_edit.mp4")
    parser.add_argument("--preview", default="out/preview_storyboard.jpg")
    parser.add_argument("--outro-text", default="STOIC")
    parser.add_argument("--watermark", default="STOIC")
    parser.add_argument("--fps", default="30")
    parser.add_argument("--resolution", default="1920x1080")
    args = parser.parse_args()
    render(args)


if __name__ == "__main__":
    main()
