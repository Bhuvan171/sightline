"""Rendering: oblique drone-style views (pyrender, EGL), top-down maps, marker overlay, and Solver C.

The rendered mesh is exactly the triangulated grid the solvers use. Shading is a sun hillshade baked into the
aerial-photo texture and rendered unlit, so relief reads the same way in every view.
"""
from __future__ import annotations

import os

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

from dataclasses import dataclass, field

import matplotlib
import numpy as np
import pyrender
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from sightline.terrain import Patch, grid_mesh, height_at

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SKY = np.array([200, 214, 230], np.uint8)
COLORS = {"target": (255, 210, 0), "drone": (225, 30, 30), "relay": (0, 175, 255), "team": (255, 120, 0),
          "base": (175, 70, 230)}
FONT_PATH = os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans-Bold.ttf")


def font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_PATH, size)


@dataclass
class Cam:
    pos: np.ndarray
    look_at: np.ndarray
    hfov_deg: float = 60.0
    width: int = 1024
    height: int = 768

    @property
    def yfov(self) -> float:
        return float(2 * np.arctan(np.tan(np.radians(self.hfov_deg) / 2) * self.height / self.width))

    @property
    def focal(self) -> float:
        return float((self.height / 2) / np.tan(self.yfov / 2))

    def pose(self) -> np.ndarray:
        """Camera-to-world matrix (OpenGL: camera looks down -Z, +Y up)."""
        f = np.asarray(self.look_at, float) - np.asarray(self.pos, float)
        f /= np.linalg.norm(f)
        up = np.array([0.0, 0.0, 1.0]) if abs(f[2]) < 0.999 else np.array([0.0, 1.0, 0.0])
        r = np.cross(f, up)
        r /= np.linalg.norm(r)
        u = np.cross(r, f)
        m = np.eye(4)
        m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = r, u, -f, self.pos
        return m

    def to_dict(self) -> dict:
        return dict(pos=[float(v) for v in self.pos], look_at=[float(v) for v in self.look_at],
                    hfov_deg=self.hfov_deg, width=self.width, height=self.height)


def project(cam: Cam, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Continuous pixel coords (u right, v down; pixel j spans [j, j+1)) and depth along the view axis."""
    m = cam.pose()
    pc = (np.atleast_2d(pts) - m[:3, 3]) @ m[:3, :3]
    depth = -pc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = cam.width / 2 + cam.focal * pc[:, 0] / depth
        v = cam.height / 2 - cam.focal * pc[:, 1] / depth
    return np.stack([u, v], 1), depth


def hillshade(z: np.ndarray, cell: float, az: float = 315.0, el: float = 40.0) -> np.ndarray:
    """Lambertian sun shading in [0, 1]; az clockwise from north; row 0 = south."""
    gy, gx = np.gradient(z.astype(np.float64), cell)
    n = np.stack([-gx, -gy, np.ones_like(gx)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    a, e = np.radians(az), np.radians(el)
    sun = np.array([np.cos(e) * np.sin(a), np.cos(e) * np.cos(a), np.sin(e)])
    return np.clip(n @ sun, 0, 1)


def shaded_texture(p: Patch, sun_az: float = 315.0, sun_el: float = 40.0) -> np.ndarray:
    """Aerial photo x hillshade, NORTH-UP (row 0 = north) uint8, ready to use as a texture or map."""
    shade = hillshade(p.dsm, p.cell, sun_az, sun_el)
    if p.rgb is None:
        rgb = np.full(p.dsm.shape + (3,), (120, 135, 100), np.uint8)
    else:
        rgb = p.rgb
    if shade.shape != rgb.shape[:2]:
        shade = np.asarray(Image.fromarray(shade.astype(np.float32), mode="F")
                           .resize((rgb.shape[1], rgb.shape[0]), Image.BILINEAR))
    tex = rgb.astype(np.float32) * (0.35 + 0.85 * shade[..., None])
    return np.ascontiguousarray(np.clip(tex, 0, 255).astype(np.uint8)[::-1])


def add_haze(rgb: np.ndarray, depth: np.ndarray, haze_m: float, strength: float = 0.35) -> np.ndarray:
    f = strength * (1 - np.exp(-depth / haze_m))
    f[depth == 0] = 1.0
    out = rgb.astype(np.float32) * (1 - f[..., None]) + SKY.astype(np.float32) * f[..., None]
    return out.clip(0, 255).astype(np.uint8)


class Renderer:
    def __init__(self, patch: Patch, sun_az: float = 315.0, sun_el: float = 40.0, width: int = 1024,
                 height: int = 768):
        self.patch = patch
        verts, faces, uv = grid_mesh(patch.dsm, patch.cell)
        self.tex = shaded_texture(patch, sun_az, sun_el)        # north-up, reused by render_topdown
        tex = pyrender.Texture(source=self.tex, source_channels="RGB")
        mat = pyrender.MetallicRoughnessMaterial(baseColorTexture=tex, metallicFactor=0.0, roughnessFactor=1.0)
        prim = pyrender.Primitive(positions=verts, indices=faces, texcoord_0=uv, material=mat)
        self.scene = pyrender.Scene(bg_color=np.append(SKY / 255.0, 1.0), ambient_light=np.ones(3))
        self.scene.add(pyrender.Mesh([prim]))
        ext = max(patch.extent_m)
        self.camera = pyrender.PerspectiveCamera(yfov=1.0, znear=1.0, zfar=ext * 6)
        self.cam_node = self.scene.add(self.camera, pose=np.eye(4))
        self.r = pyrender.OffscreenRenderer(width, height)
        self.haze_m = ext

    def render(self, cam: Cam, haze: bool = False) -> tuple[np.ndarray, np.ndarray]:
        if (self.r.viewport_width, self.r.viewport_height) != (cam.width, cam.height):
            self.r.viewport_width, self.r.viewport_height = cam.width, cam.height
        self.camera.yfov = cam.yfov
        self.camera.aspectRatio = cam.width / cam.height
        self.scene.set_pose(self.cam_node, cam.pose())
        rgb, depth = self.r.render(self.scene, flags=pyrender.RenderFlags.FLAT)
        if haze:
            rgb = add_haze(rgb, depth, self.haze_m)
        return rgb, depth

    def drone_sees(self, drone_xyz, tgt_xyz, tol: float | None = None) -> bool:
        """Solver C: render depth from the drone looking straight at the target (0.5 deg view); the target is
        visible if nothing in front of it covers the centre pixel."""
        drone, tgt = np.asarray(drone_xyz, float), np.asarray(tgt_xyz, float)
        dist = float(np.linalg.norm(tgt - drone))
        if tol is None:
            tol = 0.3 + 4 * dist ** 2 / (self.camera.znear * 2 ** 24)    # depth-buffer resolution
        _, depth = self.render(Cam(pos=drone, look_at=tgt, hfov_deg=0.5, width=129, height=129))
        d = float(depth[64, 64])
        return d == 0.0 or d > dist - tol


def fit_camera(look_at, az_deg: float, pitch_deg: float, pts: np.ndarray, hfov: float = 60.0, w: int = 1024,
               h: int = 768, margin_px: int = 24, top_extra_px: int = 70, side_px: int = 90) -> Cam:
    """Camera on azimuth `az_deg` (compass, seen from look_at) and `pitch_deg` down, at the smallest distance
    that keeps every point inside the frame (extra room at the top for label heads, `side_px` at the sides
    for the drone's label box)."""
    a, p = np.radians(az_deg), np.radians(pitch_deg)
    dvec = np.array([np.cos(p) * np.sin(a), np.cos(p) * np.cos(a), np.sin(p)])
    look_at = np.asarray(look_at, float)

    def ok(dist):
        cam = Cam(pos=look_at + dist * dvec, look_at=look_at, hfov_deg=hfov, width=w, height=h)
        uv, d = project(cam, pts)
        return bool((d > 1).all() and (uv[:, 0] >= side_px).all() and (uv[:, 0] <= w - side_px).all()
                    and (uv[:, 1] >= margin_px + top_extra_px).all() and (uv[:, 1] <= h - margin_px).all())

    lo, hi = 1.0, 1e3
    while not ok(hi):
        hi *= 2
        if hi > 1e7:
            raise ValueError("cannot frame points")
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if ok(mid) else (mid, hi)
    return Cam(pos=look_at + hi * dvec, look_at=look_at, hfov_deg=hfov, width=w, height=h)


def _visible_samples(cam, depth, pts):
    uv, d = project(cam, pts)
    h, w = depth.shape
    u, v = np.floor(uv[:, 0]).astype(int), np.floor(uv[:, 1]).astype(int)
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h) & (d > 0)
    vis = np.zeros(len(pts), bool)
    db = depth[v[inside], u[inside]]
    vis[inside] = (db == 0) | (d[inside] <= db + 0.5 + 0.003 * d[inside])
    return uv, vis


def _polyline(draw, uv, vis, color, width, dashed=False):
    for i in range(len(uv) - 1):
        if vis[i] and vis[i + 1] and (not dashed or (i // 3) % 2 == 0):
            draw.line([tuple(uv[i]), tuple(uv[i + 1])], fill=color, width=width)


def draw_overlay(rgb: np.ndarray, depth: np.ndarray, cam: Cam, markers: list[dict], stem_px: int = 50,
                 head_r: int = 14) -> tuple[Image.Image, list[tuple]]:
    """Draw markers. Ground markers: depth-tested stem `stem_px` tall + always-drawn label head.
    Drone: icon + label at top_xyz, dashed depth-tested drop line to ground_xyz. Returns (image, label boxes)."""
    img = Image.fromarray(rgb).convert("RGB")
    draw = ImageDraw.Draw(img)
    f_head, f_lab = font(17), font(16)
    boxes = []
    for m in markers:
        color = COLORS[m["kind"]]
        g = np.asarray(m["ground_xyz"], float)
        if m["kind"] == "drone":
            top = np.asarray(m["top_xyz"], float)
            line = g + np.linspace(0.3, 1, 80)[:, None] * (top - g)
            uv, vis = _visible_samples(cam, depth, line)
            _polyline(draw, uv, vis, (20, 20, 20), 4, dashed=True)
            _polyline(draw, uv, vis, (255, 255, 255), 2, dashed=True)
            guv, gvis = _visible_samples(cam, depth, (g + [0, 0, 0.3])[None])
            if gvis[0]:
                x, y = guv[0]
                draw.line([(x - 6, y), (x + 6, y)], fill=color, width=3)
                draw.line([(x, y - 4), (x, y + 4)], fill=color, width=3)
            tuv, _ = project(cam, top[None])
            x, y = float(tuv[0, 0]), float(tuv[0, 1])
            for dx, dy in ((-9, -9), (9, -9), (-9, 9), (9, 9)):
                draw.line([(x, y), (x + dx, y + dy)], fill=(20, 20, 20), width=5)
                draw.ellipse([x + dx - 5, y + dy - 5, x + dx + 5, y + dy + 5], fill=color, outline=(20, 20, 20))
            draw.ellipse([x - 4, y - 4, x + 4, y + 4], fill=(20, 20, 20))
            text = m.get("label", "DRONE")
            tb = draw.textbbox((0, 0), text, font=f_lab)
            bx0, by0 = x + 17, y - (tb[3] - tb[1]) / 2 - 4
            bx1, by1 = bx0 + tb[2] - tb[0] + 10, by0 + tb[3] - tb[1] + 8
            draw.rounded_rectangle([bx0, by0, bx1, by1], 4, fill=color, outline=(20, 20, 20))
            draw.text((bx0 + 5 - tb[0], by0 + 4 - tb[1]), text, font=f_lab, fill=(255, 255, 255))
            boxes.append((min(x - 15, bx0), min(y - 15, by0), max(x + 15, bx1), max(y + 15, by1)))
            continue
        uvg, dg = project(cam, g[None])
        stem_h = stem_px * float(dg[0]) / cam.focal
        line = g + np.linspace(0.3, stem_h, 80)[:, None] * np.array([0, 0, 1.0])
        uv, vis = _visible_samples(cam, depth, line)
        _polyline(draw, uv, vis, (20, 20, 20), 5)
        _polyline(draw, uv, vis, color, 3)
        if vis[0]:
            x, y = uv[0]
            draw.ellipse([x - 4, y - 4, x + 4, y + 4], fill=color, outline=(20, 20, 20))
        x, y = uv[-1]
        draw.ellipse([x - head_r, y - head_r, x + head_r, y + head_r], fill=(255, 255, 255), outline=color, width=4)
        draw.ellipse([x - head_r - 1, y - head_r - 1, x + head_r + 1, y + head_r + 1], outline=(20, 20, 20))
        draw.text((x, y), m["label"], font=f_head, fill=(15, 15, 15), anchor="mm")
        boxes.append((x - head_r - 1, y - head_r - 1, x + head_r + 1, y + head_r + 1))
    return img, boxes


def render_topdown(p: Patch, markers: list[dict], center_xy, half_size_m: float, size: int = 1024,
                   contour_m: float = 10.0, tex: np.ndarray | None = None) -> Image.Image:
    """North-up map: aerial photo x hillshade, contour lines every `contour_m`, labelled markers.
    Pass `tex` (Renderer.tex) to reuse the shaded texture."""
    if tex is None:
        tex = shaded_texture(p)                   # north-up, covers the patch extent
    ext_w, ext_h = p.extent_m
    cx, cy = center_xy
    x0, x1 = cx - half_size_m, cx + half_size_m
    y0, y1 = cy - half_size_m, cy + half_size_m
    sx, sy = tex.shape[1] / ext_w, tex.shape[0] / ext_h
    # local x of a texture column j is j / sx - cell / 2; north-up rows: row 0 at y = ext_h - cell / 2
    c0, c1 = int(max(0, (x0 + p.cell / 2) * sx)), int(min(tex.shape[1], (x1 + p.cell / 2) * sx))
    r0 = int(max(0, (ext_h - p.cell / 2 - y1) * sy))
    r1 = int(min(tex.shape[0], (ext_h - p.cell / 2 - y0) * sy))
    crop = tex[r0:r1, c0:c1]
    fig = plt.figure(figsize=(size / 100, size / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(crop, extent=(x0, x1, y0, y1), origin="upper", interpolation="bilinear")
    ix0, ix1 = int(max(0, np.floor(x0 / p.cell))), int(min(p.dtm.shape[1], np.ceil(x1 / p.cell) + 1))
    iy0, iy1 = int(max(0, np.floor(y0 / p.cell))), int(min(p.dtm.shape[0], np.ceil(y1 / p.cell) + 1))
    zc = ndimage.gaussian_filter(p.dtm[iy0:iy1, ix0:ix1], 2)
    levels = np.arange(np.floor(zc.min() / contour_m) * contour_m, zc.max() + contour_m, contour_m)
    if len(levels) > 1:
        ax.contour(np.arange(ix0, ix1) * p.cell, np.arange(iy0, iy1) * p.cell, zc, levels=levels,
                   colors="k", linewidths=0.6, alpha=0.55)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.axis("off")
    fig.canvas.draw()
    img = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    plt.close(fig)
    draw = ImageDraw.Draw(img)

    def px(x, y):
        return (x - x0) / (x1 - x0) * size, (y1 - y) / (y1 - y0) * size

    for m in markers:
        color = COLORS[m["kind"]]
        x, y = px(*m["ground_xyz"][:2])
        if m["kind"] == "drone":
            for dx, dy in ((-9, -9), (9, -9), (-9, 9), (9, 9)):
                draw.line([(x, y), (x + dx, y + dy)], fill=(20, 20, 20), width=5)
                draw.ellipse([x + dx - 5, y + dy - 5, x + dx + 5, y + dy + 5], fill=color, outline=(20, 20, 20))
            text = m.get("label", "DRONE")
            tb = draw.textbbox((x + 17, y - 10), text, font=font(16))
            draw.rounded_rectangle([tb[0] - 5, tb[1] - 4, tb[2] + 5, tb[3] + 4], 4, fill=color, outline=(20, 20, 20))
            draw.text((x + 17, y - 10), text, font=font(16), fill=(255, 255, 255))
        else:
            draw.ellipse([x - 14, y - 14, x + 14, y + 14], fill=(255, 255, 255), outline=color, width=4)
            draw.text((x, y), m["label"], font=font(17), fill=(15, 15, 15), anchor="mm")
    return img
