#!/usr/bin/env python3
"""
STOIC — "Love Me" Cinematic Edit Renderer (Cloud / GitHub Actions)
Recreates the 22.83s moody dark-anime edit with:
  - 0.00s - 3.77s : Intro black card with staggered cream + crimson glowing text
  - 3.77s - 9.73s : Full-body STOIC character dropping a rose in slow-mo + smooth rack focus
                    onto a brand-new original couple + glitching red LOVE ME overlay
  - 9.73s - 12.67s: Full-face + upper-body shocked reaction of STOIC (purple-indigo lighting)
                    with push-in zoom, heartbeat tremor & red LOVE ME overlay
  - 12.67s - 15.77s: New couple medium shot with GIANT distressed red LOVE ME layered BEHIND
                     the couple using rembg (isnet-anime) foreground segmentation
  - 15.77s - 22.83s: Tall condensed red STOIC outro logo with slow zoom & golden ember sparks
"""

import argparse
import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter, ImageFont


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


def chroma_key_green(img: Image.Image, spill_strength: float = 0.9) -> Image.Image:
    """Clean HSV + green-dominance chroma keying with gentle despilling."""
    rgba = np.array(img.convert("RGBA"), dtype=np.float32)
    r, g, b = rgba[..., 0], rgba[..., 1], rgba[..., 2]

    # Green excess above max(R, B)
    max_rb = np.maximum(r, b)
    green_excess = g - max_rb

    # Smooth alpha matte (bright green screen -> 0, non-green -> 255)
    # Thresholds tuned for flat #00FF00 anime backgrounds while preserving dark olive leaves.
    low = 26.0
    high = 85.0
    matte = 1.0 - np.clip((green_excess - low) / (high - low), 0.0, 1.0)

    # Extra protection if green is strictly super saturated & bright
    bright_green = (g > 140) & (green_excess > 35)
    matte = np.where(bright_green, 0.0, matte)
    # Remove any faint light-green watermark sparkle in far bottom-right corner
    h, w = matte.shape
    matte[int(h * 0.90):, int(w * 0.86):] = 0.0

    alpha = (matte * 255.0).astype(np.uint8)
    alpha_img = Image.fromarray(alpha, mode="L").filter(ImageFilter.GaussianBlur(radius=0.8))
    # Slight erode-style edge tightening to kill 1px green halo
    alpha_arr = np.array(alpha_img, dtype=np.float32)
    alpha_arr = np.clip((alpha_arr - 28.0) / (230.0 - 28.0), 0.0, 1.0) * 255.0

    # Despill green channel on semi-transparent & fringe pixels
    g_despilled = np.where(
        green_excess > 0,
        g - green_excess * spill_strength,
        g,
    )
    rgba[..., 1] = np.clip(g_despilled, 0, 255)
    rgba[..., 3] = np.clip(alpha_arr, 0, 255)
    return Image.fromarray(rgba.astype(np.uint8), mode="RGBA")


def crop_to_alpha(img: Image.Image, pad: int = 8) -> Image.Image:
    """Tightly crop an RGBA image to its non-transparent bounding box."""
    bbox = img.getbbox()
    if not bbox:
        return img
    w, h = img.size
    x0 = max(0, bbox[0] - pad)
    y0 = max(0, bbox[1] - pad)
    x1 = min(w, bbox[2] + pad)
    y1 = min(h, bbox[3] + pad)
    return img.crop((x0, y0, x1, y1))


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


def make_vignette_mask(w: int, h: int, strength: float = 0.55) -> np.ndarray:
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
    """Render stacked glowing text onto a transparent RGBA canvas."""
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
        # Dark drop shadow for readability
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
    """Segment the foreground couple using rembg (preferring isnet-anime)."""
    from rembg import new_session, remove

    for model_name in ("isnet-anime", "u2net"):
        try:
            print(f"[rembg] Running foreground segmentation with '{model_name}'...")
            session = new_session(model_name)
            cut = remove(img.convert("RGB"), session=session, post_process_mask=True)
            cut_rgba = cut.convert("RGBA")
            # Gentle feather for crisp cinema blend
            r, g, b, a = cut_rgba.split()
            a = a.filter(ImageFilter.GaussianBlur(radius=1.0))
            return Image.merge("RGBA", (r, g, b, a))
        except Exception as exc:
            print(f"[rembg] '{model_name}' failed: {exc}")
    raise RuntimeError("All rembg segmentation models failed.")


def is_probably_greenscreen(img: Image.Image) -> bool:
    """Detect if the image corners are bright neon green."""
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
    """Use chroma key if pure green screen, otherwise fall back to rembg."""
    if is_probably_greenscreen(img):
        print("[cutout] Detected green screen -> using chroma key + despill")
        return crop_to_alpha(chroma_key_green(img))
    print("[cutout] No flat green screen detected -> using rembg segmentation")
    return crop_to_alpha(make_rembg_cutout(img))


def load_config(assets_dir: Path) -> dict:
    cfg = {
        "rose_start_x": 0.255,   # normalized X of character's open hand inside the final frame
        "rose_start_y": 0.565,   # normalized Y of character's open hand inside the final frame
        "char_height_ratio": 0.90,
        "char_center_x": 0.20,
        "char_bottom_y": 0.975,
        "rose_height_ratio": 0.17,
        "couple_bg_focus_x": 0.67,
        "couple_bg_focus_y": 0.50,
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


def build_outro_logo(text: str, fonts_dir: Path, size: tuple[int, int]) -> Image.Image:
    """Create the tall condensed distressed crimson logo (matching reference 'SAM' outro)."""
    w, h = size
    # Render onto wide tall temp canvas then stretch vertically for iconic monolithic look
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

    # Tall condensed stretch (narrower width, taller height)
    crop = tmp.crop((max(0, (w - tw) // 2 - 20), max(0, (h - th) // 2 - 20),
                     min(w, (w + tw) // 2 + 20), min(h, (h + th) // 2 + 20)))
    stretched_w = int(crop.width * 0.68)
    stretched_h = int(crop.height * 1.18)
    stretched = crop.resize((stretched_w, stretched_h), Image.Resampling.LANCZOS)

    # Subtle vertical distress scratches
    arr = np.array(stretched, dtype=np.float32)
    rng = np.random.default_rng(7)
    for _ in range(28):
        sx = int(rng.integers(0, stretched_w))
        sy0 = int(rng.integers(0, max(1, stretched_h - 40)))
        sy1 = min(stretched_h, sy0 + int(rng.integers(14, 70)))
        arr[sy0:sy1, sx:min(stretched_w, sx + 1), 3] *= 0.25
    stretched = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGBA")

    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    px = (w - stretched_w) // 2
    py = (h - stretched_h) // 2
    canvas.alpha_composite(stretched, (px, py))

    # Soft crimson outer bloom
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
    """Build 3 cycling distressed red 'LOVE ME' overlays (subtle horror/lyric jitter)."""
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
                    (w, h),
                    lines,
                    glow_color=(210, 0, 0),
                    glow_radius=max(8, h // 75),
                    glow_strength=0.95,
                    angle=(-2.5 if idx == 0 else (1.5 if idx == 1 else -4.0)),
                )
            )
        else:  # Giant depth-layered 'LOVE ME' behind couple in Shot 3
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
                    (w, h),
                    lines,
                    glow_color=(180, 0, 0),
                    glow_radius=max(12, h // 52),
                    glow_strength=0.85,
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

    # Shot boundaries matching original reference video
    T_INTRO_END = 3.7667
    T_SHOT1_END = 9.7333
    T_SHOT2_END = 12.6667
    T_SHOT3_END = 15.7667

    cfg = load_config(assets_dir)
    vignette = make_vignette_mask(W, H, strength=0.48)
    rng_grain = np.random.default_rng(123)

    print(f"[render] Target: {W}x{H} @ {FPS}fps ({TOTAL_FRAMES} frames = {TOTAL_DUR:.2f}s)")

    # --- Load & prepare all assets ---
    print("[assets] Loading images...")
    bg_couple_raw = Image.open(assets_dir / "scene1_bg_couple.png").convert("RGB")
    bg_couple = fit_cover(bg_couple_raw, W, H)

    char_raw = Image.open(assets_dir / "scene1_char_full.png")
    char_fg = extract_foreground_smart(char_raw)
    target_char_h = int(H * cfg["char_height_ratio"])
    target_char_w = int(round(char_fg.width * (target_char_h / char_fg.height)))
    char_fg = char_fg.resize((target_char_w, target_char_h), Image.Resampling.LANCZOS)
    # Match moody night exposure of the rainy courtyard background
    c_rgb = ImageEnhance.Brightness(char_fg.convert("RGB")).enhance(0.84)
    char_fg = Image.merge("RGBA", (*c_rgb.split(), char_fg.split()[3]))

    # Soft ground contact shadow under STOIC's sneakers
    shadow_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    sh_draw = ImageDraw.Draw(shadow_layer)
    sh_cx = int(W * cfg["char_center_x"])
    sh_cy = int(H * cfg["char_bottom_y"] - H * 0.015)
    sh_draw.ellipse(
        (sh_cx - int(target_char_w * 0.42), sh_cy - int(H * 0.025),
         sh_cx + int(target_char_w * 0.42), sh_cy + int(H * 0.028)),
        fill=(6, 4, 8, 155),
    )
    shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=max(8, H // 65)))

    rose_raw = Image.open(assets_dir / "rose_single.png")
    rose_fg = extract_foreground_smart(rose_raw)
    target_rose_h = int(H * cfg["rose_height_ratio"])
    target_rose_w = int(round(rose_fg.width * (target_rose_h / rose_fg.height)))
    rose_fg = rose_fg.resize((target_rose_w, target_rose_h), Image.Resampling.LANCZOS)

    shocked_raw = Image.open(assets_dir / "scene2_shocked_full.png").convert("RGB")
    shocked_base = fit_cover(shocked_raw, W, H)
    # Give Shot 2 a slightly deeper cool-purple night tone matching the reference mood
    shocked_arr = np.array(shocked_base, dtype=np.float32)
    shocked_arr[..., 0] *= 0.96
    shocked_arr[..., 1] *= 0.88
    shocked_arr[..., 2] *= 1.07
    shocked_base = Image.fromarray(np.clip(shocked_arr, 0, 255).astype(np.uint8), mode="RGB")

    couple_cu_raw = Image.open(assets_dir / "scene3_couple_closeup.png").convert("RGB")
    couple_cu_bg = fit_cover(couple_cu_raw, W, H)
    couple_cu_fg = make_rembg_cutout(couple_cu_bg)

    # Precompute blur caches for buttery smooth rack focus in Shot 1
    print("[cache] Prebuilding blur levels & typography layers...")
    bg_blur_heavy = bg_couple.filter(ImageFilter.GaussianBlur(radius=max(10, H // 42)))
    char_blur_soft = char_fg.filter(ImageFilter.GaussianBlur(radius=max(4, H // 140)))
    rose_blur_soft = rose_fg.filter(ImageFilter.GaussianBlur(radius=max(4, H // 140)))

    # Intro fonts & pre-rendered text layers
    intro_font_1 = load_font(fonts_dir, "BebasNeue-Regular.ttf", int(H * 0.088))
    intro_font_2 = load_font(fonts_dir, "Anton-Regular.ttf", int(H * 0.118))
    intro_line1 = make_glow_text_layer(
        (W, H),
        [("I SURVIVED ALL THE SNAKES,", intro_font_1, (255, 240, 200), W // 2, int(H * 0.415))],
        glow_color=(255, 196, 110),
        glow_radius=max(8, H // 70),
        glow_strength=0.65,
    )
    intro_line2 = make_glow_text_layer(
        (W, H),
        [("BUT A BUTTERFLY KILLED ME.", intro_font_2, (226, 14, 14), W // 2, int(H * 0.545))],
        glow_color=(220, 0, 0),
        glow_radius=max(12, H // 52),
        glow_strength=0.95,
    )

    love_side_s1 = prebuild_love_me_variants(
        fonts_dir, (W, H), mode="side",
        cx_norm=cfg.get("shot1_love_cx", 0.455),
        cy1_norm=cfg.get("shot1_love_cy1", 0.265),
        cy2_norm=cfg.get("shot1_love_cy2", 0.375),
    )
    love_side_s2 = prebuild_love_me_variants(
        fonts_dir, (W, H), mode="side",
        cx_norm=cfg.get("shot2_love_cx", 0.815),
        cy1_norm=cfg.get("shot2_love_cy1", 0.415),
        cy2_norm=cfg.get("shot2_love_cy2", 0.535),
    )
    love_behind_variants = prebuild_love_me_variants(fonts_dir, (W, H), mode="behind")

    # Watermark in Shot 1
    wm_font = load_font(fonts_dir, "PermanentMarker-Regular.ttf", int(H * 0.036))
    wm_layer = make_glow_text_layer(
        (W, H),
        [(args.watermark, wm_font, (255, 205, 85), W // 2, int(H * 0.935))],
        glow_color=(220, 45, 20),
        glow_radius=max(4, H // 160),
        glow_strength=0.75,
    )

    # Outro logo & embers
    outro_logo = build_outro_logo(args.outro_text, fonts_dir, (W, H))
    embers = create_ember_particles(36, seed=99)

    # Preview capture indices (matching storyboard overview)
    preview_times = [0.8, 2.8, 4.5, 5.7, 7.6, 9.2, 10.6, 12.1, 13.5, 15.0, 17.5, 21.0]
    preview_frames: dict[int, Image.Image] = {
        int(round(pt * FPS)): None for pt in preview_times
    }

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
                # Subtle tail fade out right before cut
                if t > T_INTRO_END - 0.14:
                    fade = clamp((T_INTRO_END - t) / 0.14)
                    frame = ImageEnhance.Brightness(frame).enhance(fade)

            # ---------------------------------------------------------------
            # SHOT 1: FULL CHARACTER + FALLING ROSE + RACK FOCUS (3.77 - 9.73s)
            # ---------------------------------------------------------------
            elif t < T_SHOT1_END:
                st = t - T_INTRO_END
                sdur = T_SHOT1_END - T_INTRO_END

                # Rack focus factor: 0.0 = hero sharp / bg blurred; 1.0 = bg sharp / hero blurred
                rf = ease_in_out_cubic((st - 2.15) / 1.05)

                # Background cross-blend between blurred & sharp + gentle push-in toward couple
                bg_zoom = lerp(1.00, 1.08, st / sdur)
                bg_frame = Image.blend(bg_blur_heavy, bg_couple, rf)
                bg_frame = zoom_crop(
                    bg_frame,
                    bg_zoom,
                    cfg["couple_bg_focus_x"],
                    cfg["couple_bg_focus_y"],
                )
                # Subtle moody warm darkness
                bg_frame = ImageEnhance.Brightness(bg_frame).enhance(0.92)
                canvas = bg_frame.convert("RGBA")

                # Full-body hero character (contact shadow + subtle breathing + focus shift)
                canvas.alpha_composite(shadow_layer, (0, 0))
                breath_y = int(round(math.sin(st * 1.4) * (H * 0.004)))
                char_layer = Image.blend(char_fg, char_blur_soft, rf * 0.85)
                paste_alpha(canvas, char_layer, char_base_x, char_base_y + breath_y, 1.0)

                # Falling red rose from character's open hand (starts dropping at st = 0.25s)
                drop_start = 0.20
                drop_dur = 2.65
                if st >= drop_start:
                    dp = clamp((st - drop_start) / drop_dur)
                    # Realistic gentle slow-mo gravity curve
                    fall_eased = 0.25 * dp + 0.75 * (dp * dp)
                    rx_center = W * cfg["rose_start_x"] + math.sin(dp * math.pi * 2.2) * (W * 0.018)
                    ry_center = lerp(H * cfg["rose_start_y"], H * 0.90, fall_eased)
                    angle = lerp(-10.0, 26.0, dp) + math.sin(dp * math.pi * 3.0) * 6.0
                    rose_cur = Image.blend(rose_fg, rose_blur_soft, rf * 0.85)
                    rose_rot = rose_cur.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)
                    paste_alpha(
                        canvas,
                        rose_rot,
                        int(round(rx_center - rose_rot.width / 2)),
                        int(round(ry_center - rose_rot.height / 2)),
                        1.0 if dp < 0.92 else clamp((1.0 - dp) / 0.08),
                    )

                # Cycling distressed red 'LOVE ME' in the open moody sky between STOIC & couple
                v_idx = int(st / 0.48) % len(love_side_s1)
                lm = love_side_s1[v_idx]
                jitter_x = int(round(math.sin(st * 29.0) * (W * 0.002)))
                jitter_y = int(round(math.cos(st * 23.0) * (H * 0.002)))
                lm_alpha = ease_out_cubic(st / 0.30)
                paste_alpha(canvas, lm, jitter_x, jitter_y, lm_alpha)

                # Subtle bottom watermark
                paste_alpha(canvas, wm_layer, 0, 0, 0.85)

                # Smooth opening fade-in from black
                frame = canvas.convert("RGB")
                if st < 0.22:
                    frame = ImageEnhance.Brightness(frame).enhance(clamp(st / 0.22))

            # ---------------------------------------------------------------
            # SHOT 2: FULL FACE + UPPER BODY SHOCKED REACTION (9.73 - 12.67s)
            # ---------------------------------------------------------------
            elif t < T_SHOT2_END:
                st = t - T_SHOT1_END
                sdur = T_SHOT2_END - T_SHOT1_END

                zoom = lerp(1.00, 1.11, ease_out_cubic(st / sdur))
                # Dramatic heartbeat/shock tremor
                shake_amp = lerp(W * 0.0055, W * 0.0018, st / sdur)
                cx = 0.42 + math.sin(st * 37.0) * (shake_amp / W)
                cy = 0.36 + math.cos(st * 43.0) * (shake_amp / H)
                shot = zoom_crop(shocked_base, zoom, cx, cy)
                canvas = shot.convert("RGBA")

                # Cycling red 'LOVE ME' on the right
                v_idx = int(st / 0.44) % len(love_side_s2)
                lm = love_side_s2[v_idx]
                jitter_x = int(round(math.sin(st * 31.0) * (W * 0.003)))
                jitter_y = int(round(math.cos(st * 27.0) * (H * 0.003)))
                paste_alpha(canvas, lm, jitter_x, jitter_y, 0.96)

                frame = canvas.convert("RGB")
                # Punchy impact flash decay at the cut
                if st < 0.14:
                    frame = ImageEnhance.Contrast(frame).enhance(lerp(1.35, 1.0, st / 0.14))

            # ---------------------------------------------------------------
            # SHOT 3: NEW COUPLE + DEPTH-LAYERED 'LOVE ME' BEHIND (12.67 - 15.77s)
            # ---------------------------------------------------------------
            elif t < T_SHOT3_END:
                st = t - T_SHOT2_END
                sdur = T_SHOT3_END - T_SHOT2_END
                zoom = lerp(1.00, 1.065, ease_in_out_cubic(st / sdur))

                # Layer 1: Background
                bg_layer = zoom_crop(couple_cu_bg, zoom, 0.50, 0.48).convert("RGBA")
                # Layer 2: GIANT distressed red 'LOVE ME' BEHIND the couple
                v_idx = int(st / 0.52) % len(love_behind_variants)
                behind_txt = zoom_crop(love_behind_variants[v_idx], lerp(1.00, 1.045, st / sdur), 0.50, 0.45)
                bg_layer.alpha_composite(behind_txt, (0, 0))
                # Layer 3: AI-segmented couple foreground OVER the text!
                fg_layer = zoom_crop(couple_cu_fg, zoom, 0.50, 0.48)
                bg_layer.alpha_composite(fg_layer, (0, 0))

                frame = bg_layer.convert("RGB")
                # Subtle fade to black right into outro
                if t > T_SHOT3_END - 0.30:
                    fade = clamp((T_SHOT3_END - t) / 0.30)
                    frame = ImageEnhance.Brightness(frame).enhance(fade)

            # ---------------------------------------------------------------
            # OUTRO: CONDENSED RED 'STOIC' + GOLDEN EMBERS (15.77 - 22.83s)
            # ---------------------------------------------------------------
            else:
                st = t - T_SHOT3_END
                sdur = TOTAL_DUR - T_SHOT3_END
                canvas = Image.new("RGBA", (W, H), (0, 0, 0, 255))

                # Slow zoom in (matches reference 'SAM' zoom-in feel)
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

                # Floating golden sparks / ember particles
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

            # Subtle cinematic vignette + gentle film grain (skip pure black edges)
            arr = np.array(frame, dtype=np.float32)
            if t < T_SHOT3_END and t >= T_INTRO_END:
                arr = add_vignette(arr, vignette)
                grain = rng_grain.normal(0.0, 2.2, (H, W, 1)).astype(np.float32)
                arr = np.clip(arr + grain, 0, 255)
            out_rgb = arr.astype(np.uint8)

            if i in preview_frames:
                preview_frames[i] = Image.fromarray(out_rgb, mode="RGB")

            proc.stdin.write(out_rgb.tobytes())
            if i % (FPS * 2) == 0 or i == TOTAL_FRAMES - 1:
                print(f"[render] {i + 1}/{TOTAL_FRAMES} ({100.0 * (i + 1) / TOTAL_FRAMES:.1f}%)")

        proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg exited with code {ret}")
    except Exception:
        proc.kill()
        raise

    # Build 4x3 preview contact sheet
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

    print(f"[done] Rendered video -> {out_path}")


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
