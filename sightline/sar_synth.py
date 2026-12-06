"""Physically grounded top-down forest fire & distractor compositing plus 0-100 map coordinate grid."""
from __future__ import annotations

import os

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

FONT_PATH = os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans-Bold.ttf")

FIRE_STAGES = ("active", "smoldering")
DISTRACTORS = ("mist", "autumn_patch", "dark_clearing")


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


def _fbm_noise(
    h: int,
    w: int,
    rng: np.random.Generator,
    sigmas: tuple[float, ...] = (2.0, 5.0, 11.0),
) -> np.ndarray:
    """Multi-octave 2D fractal noise normalized to [0, 1] using Gaussian-filtered white noise."""
    acc = np.zeros((h, w), dtype=np.float32)
    weight = 1.0
    for sig in sigmas:
        raw = rng.normal(0.0, 1.0, size=(h, w)).astype(np.float32)
        acc += weight * ndimage.gaussian_filter(raw, sigma=sig)
        weight *= 0.65
    lo, hi = float(acc.min()), float(acc.max())
    return (acc - lo) / (hi - lo + 1e-6)


def composite_fire(
    canvas: np.ndarray,
    cx_px: float,
    cy_px: float,
    core_px: int,
    stage: str,
    wind_deg: float,
    occlude_partial: bool,
    rng: np.random.Generator,
) -> float:
    """Composite a multi-layered early forest fire (burn scar + embers/flames + canopy occlusion + drifting smoke plume).
    Returns local RGB contrast around the ignition core + inner plume."""
    h_img, w_img = canvas.shape[:2]
    rad_plume = int(round(core_px * 5.2))
    half = max(rad_plume, 48)
    x0 = int(round(cx_px - half))
    y0 = int(round(cy_px - half))
    x1 = x0 + 2 * half
    y1 = y0 + 2 * half
    if x0 < 2 or y0 < 2 or x1 > w_img - 2 or y1 > h_img - 2:
        return 0.0

    pw, ph = 2 * half, 2 * half
    patch = canvas[y0:y1, x0:x1].astype(np.float32)
    yy, xx = np.mgrid[0:ph, 0:pw].astype(np.float32)
    lx = xx - (cx_px - x0)
    ly = yy - (cy_px - y0)
    dist = np.hypot(lx, ly)

    fbm1 = _fbm_noise(ph, pw, rng, sigmas=(1.6, 4.0, 9.0))
    fbm2 = _fbm_noise(ph, pw, rng, sigmas=(2.2, 5.5, 12.0))
    fbm3 = _fbm_noise(ph, pw, rng, sigmas=(3.0, 7.0, 14.0))

    # Domain-warped organic coordinates aligned with wind so scars/flames are jagged & asymmetric (never round disks)
    wind = np.radians(wind_deg)
    wx, wy = np.sin(wind), -np.cos(wind)
    along = lx * wx + ly * wy
    perp = -lx * wy + ly * wx
    warp_a = (fbm1 - 0.5) * core_px * 0.95
    warp_p = (fbm3 - 0.5) * core_px * 0.95
    w_along = (along + warp_a) / 1.25
    w_perp = (perp + warp_p) / 0.88
    w_dist = np.hypot(w_along, w_perp)

    # 1. Charred burn scar (ragged organic dark charcoal/ash patch preserving underlying canopy texture)
    scar_r = core_px * (0.68 + 0.45 * (fbm1 - 0.5))
    scar_mask = np.clip((scar_r - w_dist) / max(1.8, core_px * 0.22) + 0.5, 0.0, 1.0)
    scar_mask = ndimage.gaussian_filter(scar_mask, sigma=0.9)
    dark_factor = 1.0 - scar_mask * (0.78 if stage == "active" else 0.72)
    ash_color = np.array([58.0, 54.0, 50.0], dtype=np.float32)
    out = patch * dark_factor[..., None] + ash_color * (scar_mask * 0.22)[..., None]

    # 2. Incandescent flame front / ember pockets
    if stage == "active":
        # Asymmetric ragged flame arc concentrated on the downwind spreading edge of the burn scar
        edge_band = np.exp(-0.5 * ((w_dist - core_px * 0.56) / max(1.6, core_px * 0.20)) ** 2)
        wind_bias = np.clip(0.45 + 0.65 * (along / max(4.0, core_px * 0.7)), 0.15, 1.1)
        tongue = np.clip((fbm2 - 0.36) / 0.28, 0.0, 1.0)
        core_sparks = np.clip((core_px * 0.42 - w_dist) / max(1.5, core_px * 0.2), 0.0, 1.0) * np.clip(
            (fbm1 - 0.52) / 0.26, 0.0, 1.0
        )
        flame = np.clip(edge_band * wind_bias * tongue * 1.35 + core_sparks * 0.8, 0.0, 1.0)
        flame = ndimage.gaussian_filter(flame, sigma=0.6)

        # Warm ambient glow onto immediate surrounding foliage
        glow = np.exp(-((w_dist / max(4.0, core_px * 1.15)) ** 2)) * 0.32
        out = out + np.array([150.0, 58.0, 10.0], dtype=np.float32) * glow[..., None]

        # Color ramp from deep flame orange-red (#dc4e12) to bright amber-yellow (#ffcb47)
        heat = np.clip(flame * 1.2, 0.0, 1.0)
        flame_rgb = np.zeros_like(out)
        flame_rgb[..., 0] = 220.0 + 35.0 * heat
        flame_rgb[..., 1] = 74.0 + 135.0 * (heat ** 1.25)
        flame_rgb[..., 2] = 16.0 + 58.0 * (heat ** 2.0)
        out = out * (1.0 - flame[..., None]) + flame_rgb * flame[..., None]
    else:
        # Smoldering: subtle dull ember specks inside the charred core, no open bright flame ring
        ember_zone = np.clip((core_px * 0.55 - w_dist) / max(1.5, core_px * 0.2), 0.0, 1.0)
        ember = ember_zone * np.clip((fbm2 - 0.54) / 0.24, 0.0, 1.0)
        ember = ndimage.gaussian_filter(ember, sigma=0.6) * 0.72
        ember_rgb = np.array([205.0, 76.0, 18.0], dtype=np.float32)
        out = out * (1.0 - ember[..., None]) + ember_rgb * ember[..., None]
        glow = np.exp(-((w_dist / max(3.5, core_px * 0.85)) ** 2)) * 0.14
        out = out + np.array([110.0, 42.0, 10.0], dtype=np.float32) * glow[..., None]

    # 3. Optional partial canopy occlusion over one edge of the burn core (before smoke rises above)
    if occlude_partial:
        occ = np.zeros((ph, pw), dtype=np.float32)
        side = int(rng.integers(4))
        if side == 0:
            occ[:, : pw // 2] = 1.0
        elif side == 1:
            occ[:, pw // 2 :] = 1.0
        elif side == 2:
            occ[: ph // 2, :] = 1.0
        else:
            occ[ph // 2 :, :] = 1.0
        occ *= np.clip((fbm1 - 0.25) / 0.45, 0.0, 1.0)
        occ = ndimage.gaussian_filter(occ, sigma=2.2)
        core_area = scar_mask > 0.15
        ox = int(np.clip(x0 + rng.choice([-core_px * 2, core_px * 2]), 0, w_img - pw))
        oy = int(np.clip(y0 + rng.choice([-core_px * 2, core_px * 2]), 0, h_img - ph))
        canopy = canvas[oy : oy + ph, ox : ox + pw].astype(np.float32)
        w_occ = (occ * 0.85 * core_area)[..., None]
        out = out * (1.0 - w_occ) + canopy * w_occ

    # 4. Directional drifting smoke plume (billowing cone rising over canopy along wind_deg)
    abs_perp = np.abs(perp + (fbm3 - 0.5) * core_px * 0.65)
    plume_len = core_px * float(rng.uniform(4.2, 5.8))
    half_width = core_px * 0.46 + np.maximum(0.0, along) * 0.36
    in_cone = (along >= -core_px * 0.25) & (along <= plume_len)
    cross_falloff = np.exp(-0.5 * (abs_perp / np.maximum(2.0, half_width)) ** 2)
    t_along = np.clip(along / plume_len, 0.0, 1.0)
    along_falloff = np.where(along < 0, np.exp(-0.5 * (along / max(2.0, core_px * 0.3)) ** 2), (1.0 - t_along) ** 0.78)
    billow = 0.50 + 0.78 * fbm2
    peak_alpha = 0.82 if stage == "smoldering" else 0.76
    smoke_alpha = np.where(in_cone, cross_falloff * along_falloff * billow, 0.0)
    smoke_alpha = np.clip(ndimage.gaussian_filter(smoke_alpha, sigma=1.6) * peak_alpha, 0.0, 0.86)

    # Subtle ground shadow cast by smoke plume opposite/offset from wind
    sh_dx, sh_dy = int(round(max(3.0, core_px * 0.24))), int(round(max(3.0, core_px * 0.24)))
    sh_mask = np.roll(smoke_alpha, shift=(sh_dy, sh_dx), axis=(0, 1)) * 0.30
    out = out * (1.0 - sh_mask[..., None])

    # Smoke color: dense warm-charcoal ash-grey near source, lighter grey-white downwind
    smoke_rgb = np.zeros_like(out)
    base_mix = np.clip(1.0 - t_along * 1.5, 0.0, 1.0)
    smoke_rgb[..., 0] = 216.0 - 24.0 * base_mix
    smoke_rgb[..., 1] = 220.0 - 30.0 * base_mix
    smoke_rgb[..., 2] = 224.0 - 36.0 * base_mix
    out = out * (1.0 - smoke_alpha[..., None]) + smoke_rgb * smoke_alpha[..., None]

    # Subtle local sensor noise match
    local_noise = float(np.std(patch - ndimage.gaussian_filter(patch, sigma=(1.0, 1.0, 0))))
    active_mask = (scar_mask > 0.1) | (smoke_alpha > 0.08)
    out += np.where(active_mask[..., None], rng.normal(0.0, min(local_noise, 4.0), size=out.shape), 0.0)

    canvas[y0:y1, x0:x1] = np.clip(out, 0, 255).astype(np.uint8)

    # Measure visual contrast of ignition core + inner smoke vs surrounding undisturbed forest ring
    core_region = dist <= max(6.0, core_px * 1.1)
    ring_region = (dist > max(10.0, core_px * 2.2)) & (dist <= max(16.0, core_px * 3.2)) & (smoke_alpha < 0.08)
    if not core_region.any() or not ring_region.any():
        return 0.0
    after = canvas[y0:y1, x0:x1].astype(np.float32)
    return float(np.linalg.norm(after[core_region].mean(axis=0) - after[ring_region].mean(axis=0)))


def composite_distractor(
    canvas: np.ndarray,
    cx_px: float,
    cy_px: float,
    size_px: int,
    kind: str,
    wind_deg: float,
    rng: np.random.Generator,
) -> None:
    """Composite a wildfire false-positive distractor: morning mist wisp, autumn foliage patch, or dark clearing."""
    h_img, w_img = canvas.shape[:2]
    half = max(int(round(size_px * 2.8)), 36)
    x0 = int(round(cx_px - half))
    y0 = int(round(cy_px - half))
    x1 = x0 + 2 * half
    y1 = y0 + 2 * half
    if x0 < 2 or y0 < 2 or x1 > w_img - 2 or y1 > h_img - 2:
        return

    pw, ph = 2 * half, 2 * half
    patch = canvas[y0:y1, x0:x1].astype(np.float32)
    yy, xx = np.mgrid[0:ph, 0:pw].astype(np.float32)
    lx = xx - (cx_px - x0)
    ly = yy - (cy_px - y0)
    fbm = _fbm_noise(ph, pw, rng, sigmas=(2.2, 5.5, 11.0))

    if kind == "mist":
        # Elongated low fog/cloud wisp: soft, diffuse, NO dark burn core, NO point source
        ang = np.radians(wind_deg + float(rng.uniform(-25, 25)))
        rx = lx * np.cos(ang) + ly * np.sin(ang)
        ry = -lx * np.sin(ang) + ly * np.cos(ang)
        ell = np.hypot(rx / max(6.0, size_px * 1.9), ry / max(5.0, size_px * 0.95))
        alpha = np.exp(-0.7 * (ell ** 2)) * np.clip(fbm * 1.1, 0.0, 1.0)
        alpha = np.clip(ndimage.gaussian_filter(alpha, sigma=2.5) * 0.56, 0.0, 0.62)
        mist_rgb = np.array([224.0, 230.0, 236.0], dtype=np.float32)
        out = patch * (1.0 - alpha[..., None]) + mist_rgb * alpha[..., None]
    elif kind == "autumn_patch":
        # Jagged, domain-warped rust/ochre autumn tree crown: warm orange tone, NO char, NO smoke
        fbm_w = _fbm_noise(ph, pw, rng, sigmas=(2.0, 5.0, 10.0))
        ang = np.radians(float(rng.uniform(0, 360)))
        rx = (lx * np.cos(ang) + ly * np.sin(ang)) + (fbm - 0.5) * size_px * 1.1
        ry = (-lx * np.sin(ang) + ly * np.cos(ang)) + (fbm_w - 0.5) * size_px * 1.1
        dist = np.hypot(rx / 1.2, ry / 0.85)
        rad = size_px * (0.9 + 0.55 * (fbm - 0.5))
        m = np.clip((rad - dist) / max(2.2, size_px * 0.30) + 0.5, 0.0, 1.0)
        m = ndimage.gaussian_filter(m, sigma=1.2) * 0.58
        rust = np.array(
            [float(rng.uniform(160, 188)), float(rng.uniform(98, 124)), float(rng.uniform(46, 66))],
            dtype=np.float32,
        )
        lum_mod = np.clip(patch.mean(axis=-1, keepdims=True) / (patch.mean() + 1e-5), 0.60, 1.40)
        out = patch * (1.0 - m[..., None]) + (rust * lum_mod) * m[..., None]
    else:  # dark_clearing (jagged shadowed pond / canopy shadow: dark, NO smoke, NO glow)
        fbm_w = _fbm_noise(ph, pw, rng, sigmas=(2.0, 5.0, 10.0))
        ang = np.radians(float(rng.uniform(0, 360)))
        rx = (lx * np.cos(ang) + ly * np.sin(ang)) + (fbm - 0.5) * size_px * 1.15
        ry = (-lx * np.sin(ang) + ly * np.cos(ang)) + (fbm_w - 0.5) * size_px * 1.15
        dist = np.hypot(rx / 1.25, ry / 0.85)
        rad = size_px * (0.85 + 0.55 * (fbm - 0.5))
        m = np.clip((rad - dist) / max(2.2, size_px * 0.30) + 0.5, 0.0, 1.0)
        m = ndimage.gaussian_filter(m, sigma=1.3) * 0.52
        out = patch * (1.0 - m[..., None])

    canvas[y0:y1, x0:x1] = np.clip(out, 0, 255).astype(np.uint8)


def apply_lighting(canvas: np.ndarray, mode: str) -> np.ndarray:
    """Apply clear vs. dusk_haze atmospheric degradation."""
    if mode == "clear":
        return canvas
    arr = canvas.astype(np.float32)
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

    for u in range(10, 100, 10):
        px, py = map_to_px(u, u, image_size, border_px)
        d.line([(px, border_px), (px, image_size - border_px)], fill=(0, 0, 0, 55), width=2)
        d.line([(px, border_px), (px, image_size - border_px)], fill=(255, 255, 255, 72), width=1)
        d.line([(border_px, py), (image_size - border_px, py)], fill=(0, 0, 0, 55), width=2)
        d.line([(border_px, py), (image_size - border_px, py)], fill=(255, 255, 255, 72), width=1)

    d.rectangle([border_px, border_px, image_size - border_px, image_size - border_px],
                outline=(210, 218, 228, 220), width=1)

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
    fires: list[dict],
    distractors: list[dict],
    tol_u: float = 6.0,
    image_size: int = 1024,
    border_px: int = 40,
) -> Image.Image:
    """Create a human QC image with green GT circles (radius = strict tol), orange distractor boxes, and zoom insets."""
    inset_h = 148 if fires else 0
    canvas = Image.new("RGB", (image_size, image_size + inset_h), (18, 22, 28))
    canvas.paste(grid_img, (0, 0))
    d = ImageDraw.Draw(canvas, "RGBA")
    font = _font(13)
    tol_px = (tol_u / 100.0) * (image_size - 2 * border_px)

    for dis in distractors:
        px, py = map_to_px(dis["x"], dis["y"], image_size, border_px)
        r = max(16, dis["size_px"] * 1.1)
        d.rectangle([px - r, py - r, px + r, py + r], outline=(255, 145, 40, 220), width=2)
        d.text((px, py - r - 8), dis["kind"], fill=(255, 170, 80, 255), font=_font(11), anchor="mm")

    for idx, f in enumerate(fires):
        px, py = map_to_px(f["x"], f["y"], image_size, border_px)
        d.ellipse([px - tol_px, py - tol_px, px + tol_px, py + tol_px], outline=(60, 235, 120, 230), width=2)
        d.ellipse([px - 3, py - 3, px + 3, py + 3], fill=(60, 235, 120, 255))
        d.text((px, py - tol_px - 10), f"F{idx + 1} ({f['x']:.0f},{f['y']:.0f})",
               fill=(120, 255, 150, 255), font=font, anchor="mm")

    if fires:
        crop_sz = 112
        half = 36
        y_top = image_size + 18
        for idx, f in enumerate(fires[:7]):
            px, py = map_to_px(f["x"], f["y"], image_size, border_px)
            x0 = int(np.clip(round(px - half), 0, image_size - 2 * half))
            y0 = int(np.clip(round(py - half), 0, image_size - 2 * half))
            crop = grid_img.crop((x0, y0, x0 + 2 * half, y0 + 2 * half)).resize(
                (crop_sz, crop_sz), Image.Resampling.NEAREST
            )
            ix = 20 + idx * (crop_sz + 14)
            canvas.paste(crop, (ix, y_top))
            d.rectangle([ix, y_top, ix + crop_sz, y_top + crop_sz], outline=(60, 235, 120, 220), width=2)
            d.text((ix + crop_sz / 2, y_top - 9),
                   f"F{idx + 1} {f['stage']} {f['size_px']}px", fill=(220, 235, 245, 255), font=_font(11), anchor="mm")
    return canvas.convert("RGB")
