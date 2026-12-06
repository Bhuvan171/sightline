"""Realistic top-down human & distractor compositing plus 0-100 map coordinate grid for SightLine SAR."""
from __future__ import annotations

import os

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy import ndimage

FONT_PATH = os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans-Bold.ttf")

# Muted everyday outdoor clothing palettes (never bright neon markers)
JACKET_COLORS = [
    (66, 78, 56),    # olive drab
    (96, 86, 68),    # khaki / field tan
    (52, 56, 62),    # charcoal
    (46, 60, 78),    # muted navy
    (92, 70, 54),    # earth brown
    (54, 74, 58),    # forest green
    (74, 82, 92),    # faded denim
    (112, 108, 100), # stone grey
    (108, 66, 56),   # muted rust
    (132, 122, 104), # weathered beige
]
PANTS_COLORS = [
    (44, 48, 54),    # dark charcoal
    (56, 66, 82),    # denim blue
    (76, 68, 54),    # olive khaki
    (64, 54, 46),    # dark brown
    (86, 84, 78),    # slate grey
]
HAIR_COLORS = [
    (32, 26, 22),    # dark hair
    (64, 46, 34),    # brown hair
    (98, 86, 74),    # grey/ash
    (78, 74, 62),    # muted cap
    (46, 54, 48),    # olive cap
]
SKIN_TONES = [
    (184, 152, 126),
    (162, 128, 102),
    (128, 96, 74),
]

POSES = ("standing", "walking", "lying", "waving")
DISTRACTORS = ("boulder", "log", "pack")


def _font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_PATH, size)


def map_to_px(x_u: float, y_u: float, image_size: int = 1024, border_px: int = 40) -> tuple[float, float]:
    """Convert normalized map coords (0..100, X left->right, Y top->bottom) to full-image pixel coords."""
    span = float(image_size - 2 * border_px)
    return border_px + (float(x_u) / 100.0) * span, border_px + (float(y_u) / 100.0) * span


def px_to_map(px: float, py: float, image_size: int = 1024, border_px: int = 40) -> tuple[float, float]:
    """Inverse of map_to_px."""
    span = float(image_size - 2 * border_px)
    return ((float(px) - border_px) / span) * 100.0, ((float(py) - border_px) / span) * 100.0


def _shade(rgb: tuple[int, int, int], factor: float) -> tuple[int, int, int, int]:
    return (
        int(np.clip(rgb[0] * factor, 0, 255)),
        int(np.clip(rgb[1] * factor, 0, 255)),
        int(np.clip(rgb[2] * factor, 0, 255)),
        255,
    )


def render_person_sprite(
    size_px: int,
    pose: str,
    angle_deg: float,
    rng: np.random.Generator,
) -> Image.Image:
    """Render a 4x supersampled top-down person RGBA sprite in muted natural outdoor clothing."""
    scale = 4
    # Canvas large enough for rotation & extended limbs
    dim = max(int(round(size_px * 2.2)), 48)
    s = dim * scale
    c = s / 2.0
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)

    jacket = JACKET_COLORS[int(rng.integers(len(JACKET_COLORS)))]
    pants = PANTS_COLORS[int(rng.integers(len(PANTS_COLORS)))]
    hair = HAIR_COLORS[int(rng.integers(len(HAIR_COLORS)))]
    skin = SKIN_TONES[int(rng.integers(len(SKIN_TONES)))]

    # Reference unit = size_px * scale (represents ~1.7 m body span in lying/walking or ~0.65 m shoulder span)
    u = float(size_px * scale)

    if pose == "lying":
        # Full-body top-down person lying/resting on ground (~1.0 u long, ~0.34 u wide)
        head_r = 0.13 * u
        torso_w, torso_h = 0.28 * u, 0.36 * u
        leg_w, leg_l = 0.10 * u, 0.38 * u
        # Legs
        d.rounded_rectangle([c - 0.12 * u, c + 0.08 * u, c - 0.12 * u + leg_w, c + 0.08 * u + leg_l],
                            radius=int(0.04 * u), fill=_shade(pants, 0.92))
        d.rounded_rectangle([c + 0.02 * u, c + 0.08 * u, c + 0.02 * u + leg_w, c + 0.08 * u + leg_l * 0.96],
                            radius=int(0.04 * u), fill=_shade(pants, 1.02))
        # Boots
        d.ellipse([c - 0.13 * u, c + 0.42 * u, c - 0.01 * u, c + 0.50 * u], fill=(38, 34, 30, 255))
        d.ellipse([c + 0.01 * u, c + 0.41 * u, c + 0.13 * u, c + 0.49 * u], fill=(38, 34, 30, 255))
        # Arms slightly out
        d.rounded_rectangle([c - 0.22 * u, c - 0.22 * u, c - 0.11 * u, c + 0.10 * u],
                            radius=int(0.04 * u), fill=_shade(jacket, 0.9))
        d.rounded_rectangle([c + 0.11 * u, c - 0.22 * u, c + 0.22 * u, c + 0.12 * u],
                            radius=int(0.04 * u), fill=_shade(jacket, 1.05))
        # Hands
        d.ellipse([c - 0.21 * u, c + 0.07 * u, c - 0.12 * u, c + 0.15 * u], fill=_shade(skin, 0.95))
        d.ellipse([c + 0.12 * u, c + 0.09 * u, c + 0.21 * u, c + 0.17 * u], fill=_shade(skin, 0.95))
        # Torso
        d.rounded_rectangle([c - torso_w / 2, c - 0.24 * u, c + torso_w / 2, c - 0.24 * u + torso_h],
                            radius=int(0.08 * u), fill=_shade(jacket, 1.0))
        # Head
        d.ellipse([c - head_r, c - 0.44 * u, c + head_r, c - 0.44 * u + 2 * head_r], fill=_shade(skin, 0.95))
        d.ellipse([c - head_r * 0.92, c - 0.45 * u, c + head_r * 0.92, c - 0.45 * u + 1.6 * head_r],
                  fill=_shade(hair, 1.0))
    else:
        # Standing / walking / waving viewed almost vertically from above (shoulders ~0.75 u wide)
        sh_w, sh_d = 0.72 * u, 0.34 * u
        head_r = 0.17 * u

        if pose == "walking":
            # Stride legs peeking forward/backward
            d.rounded_rectangle([c - 0.24 * u, c - 0.36 * u, c - 0.05 * u, c - 0.04 * u],
                                radius=int(0.06 * u), fill=_shade(pants, 0.9))
            d.rounded_rectangle([c + 0.05 * u, c + 0.04 * u, c + 0.24 * u, c + 0.36 * u],
                                radius=int(0.06 * u), fill=_shade(pants, 1.05))
            # Swing arm
            d.rounded_rectangle([c + 0.26 * u, c - 0.32 * u, c + 0.42 * u, c + 0.02 * u],
                                radius=int(0.06 * u), fill=_shade(jacket, 0.95))
            d.ellipse([c + 0.27 * u, c - 0.36 * u, c + 0.40 * u, c - 0.24 * u], fill=_shade(skin, 0.95))
        elif pose == "waving":
            # One arm extended sideways/outward as if signalling
            d.rounded_rectangle([c + 0.24 * u, c - 0.12 * u, c + 0.64 * u, c + 0.08 * u],
                                radius=int(0.06 * u), fill=_shade(jacket, 1.04))
            d.ellipse([c + 0.58 * u, c - 0.10 * u, c + 0.70 * u, c + 0.04 * u], fill=_shade(skin, 1.0))
            d.rounded_rectangle([c - 0.46 * u, c - 0.14 * u, c - 0.22 * u, c + 0.12 * u],
                                radius=int(0.06 * u), fill=_shade(jacket, 0.90))
        else:
            # Standing: subtle foot tips & arms at sides
            d.ellipse([c - 0.20 * u, c - 0.24 * u, c - 0.04 * u, c - 0.06 * u], fill=_shade(pants, 0.85))
            d.ellipse([c + 0.04 * u, c - 0.24 * u, c + 0.20 * u, c - 0.06 * u], fill=_shade(pants, 0.92))

        # Shoulders / torso seen from above
        d.rounded_rectangle([c - sh_w / 2, c - sh_d / 2, c + sh_w / 2, c + sh_d / 2],
                            radius=int(0.14 * u), fill=_shade(jacket, 1.0))
        # Subtle shoulder highlight
        d.rounded_rectangle([c - sh_w * 0.42, c - sh_d * 0.38, c + sh_w * 0.42, c + sh_d * 0.12],
                            radius=int(0.10 * u), fill=_shade(jacket, 1.12))
        # Head (slightly forward of shoulder line)
        d.ellipse([c - head_r, c - head_r - 0.04 * u, c + head_r, c + head_r - 0.04 * u],
                  fill=_shade(hair, 1.0))
        # Subtle crown highlight on head
        d.ellipse([c - head_r * 0.55, c - head_r * 0.65 - 0.04 * u, c + head_r * 0.35, c + head_r * 0.25 - 0.04 * u],
                  fill=_shade(hair, 1.25))

    # Subtle fabric grain inside alpha mask so sprite isn't flat CGI
    arr = np.asarray(img, dtype=np.float32)
    mask = arr[..., 3] > 0
    grain = rng.normal(0.0, 5.5, size=arr.shape[:2])
    for ch in range(3):
        arr[..., ch] = np.where(mask, np.clip(arr[..., ch] + grain, 0, 255), 0)
    img = Image.fromarray(arr.astype(np.uint8), mode="RGBA")
    img = img.rotate(angle_deg, resample=Image.Resampling.BICUBIC, expand=False)
    return img.resize((dim, dim), Image.Resampling.LANCZOS)


def render_distractor_sprite(
    size_px: int,
    kind: str,
    angle_deg: float,
    rng: np.random.Generator,
) -> Image.Image:
    """Render a natural non-human distractor (boulder, log, dark field pack) at similar scale."""
    scale = 4
    dim = max(int(round(size_px * 2.2)), 48)
    s = dim * scale
    c = s / 2.0
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    u = float(size_px * scale)

    if kind == "boulder":
        base = (int(rng.integers(105, 138)), int(rng.integers(102, 132)), int(rng.integers(94, 122)))
        n_v = 9
        angles = np.linspace(0, 2 * np.pi, n_v, endpoint=False) + rng.uniform(-0.15, 0.15, n_v)
        rx = rng.uniform(0.28, 0.42) * u
        ry = rng.uniform(0.22, 0.36) * u
        pts = [(c + np.cos(a) * rx * rng.uniform(0.8, 1.15), c + np.sin(a) * ry * rng.uniform(0.8, 1.15))
               for a in angles]
        d.polygon(pts, fill=_shade(base, 0.92))
        pts_in = [(c + (px - c) * 0.65 - 0.04 * u, c + (py - c) * 0.65 - 0.04 * u) for px, py in pts]
        d.polygon(pts_in, fill=_shade(base, 1.16))
    elif kind == "log":
        base = (int(rng.integers(74, 98)), int(rng.integers(60, 82)), int(rng.integers(44, 62)))
        lw, lh = 0.85 * u, 0.22 * u
        d.rounded_rectangle([c - lw / 2, c - lh / 2, c + lw / 2, c + lh / 2],
                            radius=int(0.08 * u), fill=_shade(base, 0.95))
        d.rounded_rectangle([c - lw * 0.44, c - lh * 0.35, c + lw * 0.44, c + lh * 0.05],
                            radius=int(0.05 * u), fill=_shade(base, 1.15))
    else:  # pack / tarp bundle
        base = (int(rng.integers(58, 86)), int(rng.integers(66, 92)), int(rng.integers(52, 76)))
        pw, ph = 0.48 * u, 0.36 * u
        d.rounded_rectangle([c - pw / 2, c - ph / 2, c + pw / 2, c + ph / 2],
                            radius=int(0.10 * u), fill=_shade(base, 0.96))
        d.rounded_rectangle([c - pw * 0.36, c - ph * 0.28, c + pw * 0.36, c + ph * 0.14],
                            radius=int(0.06 * u), fill=_shade(base, 1.12))

    arr = np.asarray(img, dtype=np.float32)
    mask = arr[..., 3] > 0
    grain = rng.normal(0.0, 7.0, size=arr.shape[:2])
    for ch in range(3):
        arr[..., ch] = np.where(mask, np.clip(arr[..., ch] + grain, 0, 255), 0)
    img = Image.fromarray(arr.astype(np.uint8), mode="RGBA")
    img = img.rotate(angle_deg, resample=Image.Resampling.BICUBIC, expand=False)
    return img.resize((dim, dim), Image.Resampling.LANCZOS)


def composite_sprite(
    canvas: np.ndarray,
    sprite: Image.Image,
    cx_px: float,
    cy_px: float,
    sun_az_deg: float,
    occlude_partial: bool,
    rng: np.random.Generator,
) -> float:
    """Blend sprite onto RGB canvas with directional ground shadow, color adaptation, sensor blur, and optional occlusion.
    Returns mean local RGB contrast around the placed sprite."""
    h_img, w_img = canvas.shape[:2]
    sw, sh = sprite.size
    x0 = int(round(cx_px - sw / 2))
    y0 = int(round(cy_px - sh / 2))
    if x0 < 2 or y0 < 2 or x0 + sw > w_img - 2 or y0 + sh > h_img - 2:
        return 0.0

    # 1. Soft directional cast shadow (multiplicative on background so terrain texture shows through)
    az = np.radians(sun_az_deg)
    dx = int(round(np.sin(az) * max(3.0, sw * 0.18)))
    dy = int(round(-np.cos(az) * max(3.0, sh * 0.18)))
    alpha = np.asarray(sprite, dtype=np.float32)[..., 3] / 255.0
    shadow_img = Image.fromarray((alpha * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=1.6))
    sh_alpha = (np.asarray(shadow_img, dtype=np.float32) / 255.0) * 0.45

    sx0 = int(np.clip(x0 + dx, 0, w_img - sw))
    sy0 = int(np.clip(y0 + dy, 0, h_img - sh))
    bg_sh = canvas[sy0:sy0 + sh, sx0:sx0 + sw].astype(np.float32)
    canvas[sy0:sy0 + sh, sx0:sx0 + sw] = np.clip(bg_sh * (1.0 - sh_alpha[..., None]), 0, 255).astype(np.uint8)

    # 2. Match subtle local color temperature & aerial sensor blur/noise
    patch = canvas[y0:y0 + sh, x0:x0 + sw].astype(np.float32)
    spr_blur = sprite.filter(ImageFilter.GaussianBlur(radius=0.55))
    s_arr = np.asarray(spr_blur, dtype=np.float32)
    a = s_arr[..., 3:4] / 255.0
    bg_mean = patch.mean(axis=(0, 1), keepdims=True)
    # 18% atmospheric/lighting tint blend toward local ground tone
    s_rgb = s_arr[..., :3] * 0.82 + bg_mean * 0.18
    # Match local noise floor
    local_noise = float(np.std(patch - ndimage.gaussian_filter(patch, sigma=(1.0, 1.0, 0))))
    s_rgb += rng.normal(0.0, min(local_noise, 6.0), size=s_rgb.shape)
    s_rgb = np.clip(s_rgb, 0, 255)

    blended = patch * (1.0 - a) + s_rgb * a

    # 3. Optional partial occlusion: overlay soft irregular edge patch from neighboring ground/foliage
    if occlude_partial:
        occ_mask = np.zeros((sh, sw), dtype=np.float32)
        side = int(rng.integers(4))
        if side == 0:
            occ_mask[:, : sw // 2] = 1.0
        elif side == 1:
            occ_mask[:, sw // 2:] = 1.0
        elif side == 2:
            occ_mask[: sh // 2, :] = 1.0
        else:
            occ_mask[sh // 2:, :] = 1.0
        occ_mask = ndimage.gaussian_filter(occ_mask, sigma=2.5)
        # Borrow a nearby darker vegetation/ground sample if available
        ox = int(np.clip(x0 + rng.choice([-sw, sw]), 0, w_img - sw))
        oy = int(np.clip(y0 + rng.choice([-sh, sh]), 0, h_img - sh))
        occ_bg = canvas[oy:oy + sh, ox:ox + sw].astype(np.float32)
        if occ_bg.mean() > patch.mean():
            occ_bg = patch * 0.82
        w_occ = (occ_mask * 0.85)[..., None] * a
        blended = blended * (1.0 - w_occ) + occ_bg * w_occ

    canvas[y0:y0 + sh, x0:x0 + sw] = np.clip(blended, 0, 255).astype(np.uint8)

    # 4. Measure local contrast of placed sprite core vs surrounding ring
    core = a[..., 0] > 0.35
    if not core.any():
        return 0.0
    ring = ndimage.binary_dilation(core, iterations=4) & (~ndimage.binary_dilation(core, iterations=1))
    if not ring.any():
        return 0.0
    after = canvas[y0:y0 + sh, x0:x0 + sw].astype(np.float32)
    return float(np.linalg.norm(after[core].mean(axis=0) - after[ring].mean(axis=0)))


def apply_lighting(canvas: np.ndarray, mode: str) -> np.ndarray:
    """Apply clear vs. dusk_haze atmospheric degradation."""
    if mode == "clear":
        return canvas
    arr = canvas.astype(np.float32)
    # Cool late-afternoon/dusk shift + mild aerial haze veil
    cool = np.array([0.82, 0.86, 0.96], dtype=np.float32)
    haze_color = np.array([156.0, 166.0, 182.0], dtype=np.float32)
    arr = arr * cool * 0.84 + haze_color * 0.22
    return np.clip(arr, 0, 255).astype(np.uint8)


def draw_coord_grid(map_rgb: np.ndarray, image_size: int = 1024, border_px: int = 40) -> Image.Image:
    """Frame the square aerial image with a crisp 0-100 coordinate margin and subtle 10-unit gridlines."""
    out = Image.new("RGB", (image_size, image_size), (24, 28, 34))
    map_px = image_size - 2 * border_px
    inner = Image.fromarray(map_rgb).resize((map_px, map_px), Image.Resampling.LANCZOS)
    out.paste(inner, (border_px, border_px))
    d = ImageDraw.Draw(out, "RGBA")
    font = _font(13)
    cap_font = _font(11)

    # Subtle dual-tone grid lines every 10 map units (10..90)
    for u in range(10, 100, 10):
        px, py = map_to_px(u, u, image_size, border_px)
        d.line([(px, border_px), (px, image_size - border_px)], fill=(0, 0, 0, 55), width=2)
        d.line([(px, border_px), (px, image_size - border_px)], fill=(255, 255, 255, 72), width=1)
        d.line([(border_px, py), (image_size - border_px, py)], fill=(0, 0, 0, 55), width=2)
        d.line([(border_px, py), (image_size - border_px, py)], fill=(255, 255, 255, 72), width=1)

    # Border rectangle
    d.rectangle([border_px, border_px, image_size - border_px, image_size - border_px],
                outline=(210, 218, 228, 220), width=1)

    # Tick marks & numeric labels (0..100 step 10) on all 4 margins
    for u in range(0, 101, 10):
        px, py = map_to_px(u, u, image_size, border_px)
        txt = str(u)
        d.line([(px, border_px - 4), (px, border_px)], fill=(210, 218, 228, 220), width=1)
        d.line([(px, image_size - border_px), (px, image_size - border_px + 4)], fill=(210, 218, 228, 220), width=1)
        d.text((px, border_px - 15), txt, fill=(235, 240, 246, 255), font=font, anchor="mm")
        d.text((px, image_size - border_px + 15), txt, fill=(235, 240, 246, 255), font=font, anchor="mm")

        d.line([(border_px - 4, py), (border_px, py)], fill=(210, 218, 228, 220), width=1)
        d.line([(image_size - border_px, py), (image_size - border_px + 4, py)], fill=(210, 218, 228, 220), width=1)
        d.text((border_px - 17, py), txt, fill=(235, 240, 246, 255), font=font, anchor="mm")
        d.text((image_size - border_px + 17, py), txt, fill=(235, 240, 246, 255), font=font, anchor="mm")

    d.text((image_size / 2, 10), "X (0-100)", fill=(160, 180, 200, 255), font=cap_font, anchor="mm")
    d.text((image_size / 2, image_size - 10), "X (0-100)  |  Y: 0 (top) -> 100 (bottom)",
           fill=(160, 180, 200, 255), font=cap_font, anchor="mm")
    return out.convert("RGB")


def draw_verify_overlay(
    grid_img: Image.Image,
    people: list[dict],
    distractors: list[dict],
    tol_u: float = 6.0,
    image_size: int = 1024,
    border_px: int = 40,
) -> Image.Image:
    """Create a human QC image with green GT circles (radius = strict tol), orange distractor boxes, and zoom insets."""
    inset_h = 148 if people else 0
    canvas = Image.new("RGB", (image_size, image_size + inset_h), (18, 22, 28))
    canvas.paste(grid_img, (0, 0))
    d = ImageDraw.Draw(canvas, "RGBA")
    font = _font(13)
    tol_px = (tol_u / 100.0) * (image_size - 2 * border_px)

    for dis in distractors:
        px, py = map_to_px(dis["x"], dis["y"], image_size, border_px)
        r = max(12, dis["size_px"] * 0.8)
        d.rectangle([px - r, py - r, px + r, py + r], outline=(255, 145, 40, 220), width=2)
        d.text((px, py - r - 8), dis["kind"], fill=(255, 170, 80, 255), font=_font(11), anchor="mm")

    for idx, p in enumerate(people):
        px, py = map_to_px(p["x"], p["y"], image_size, border_px)
        d.ellipse([px - tol_px, py - tol_px, px + tol_px, py + tol_px], outline=(60, 235, 120, 230), width=2)
        d.ellipse([px - 3, py - 3, px + 3, py + 3], fill=(60, 235, 120, 255))
        d.text((px, py - tol_px - 10), f"P{idx + 1} ({p['x']:.0f},{p['y']:.0f})",
               fill=(120, 255, 150, 255), font=font, anchor="mm")

    if people:
        crop_sz = 112
        half = 24
        y_top = image_size + 18
        for idx, p in enumerate(people[:7]):
            px, py = map_to_px(p["x"], p["y"], image_size, border_px)
            x0 = int(np.clip(round(px - half), 0, image_size - 2 * half))
            y0 = int(np.clip(round(py - half), 0, image_size - 2 * half))
            crop = grid_img.crop((x0, y0, x0 + 2 * half, y0 + 2 * half)).resize(
                (crop_sz, crop_sz), Image.Resampling.NEAREST
            )
            ix = 20 + idx * (crop_sz + 14)
            canvas.paste(crop, (ix, y_top))
            d.rectangle([ix, y_top, ix + crop_sz, y_top + crop_sz], outline=(60, 235, 120, 220), width=2)
            d.text((ix + crop_sz / 2, y_top - 9),
                   f"P{idx + 1} {p['pose']} {p['size_px']}px", fill=(220, 235, 245, 255), font=_font(11), anchor="mm")
    return canvas.convert("RGB")
