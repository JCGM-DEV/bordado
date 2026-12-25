"""Image and SVG preprocessing, K-Means color quantization, and polygon extraction."""

from __future__ import annotations

import base64
import io
import math
import re
import xml.etree.ElementTree as ET
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps
from shapely.geometry import MultiPolygon, Polygon
from shapely.ops import unary_union
from shapely.validation import make_valid
from sklearn.cluster import KMeans
from svgpathtools import parse_path

from backend.palette import match_nearest_janome_thread

# Minimum physical area (mm^2) to keep a stitchable polygon or hole
MIN_AREA_MM2 = 0.25

# Common CSS color table for SVG parsing
_CSS_COLORS: dict[str, tuple[int, int, int]] = {
    "black": (0, 0, 0),
    "white": (255, 255, 255),
    "red": (255, 0, 0),
    "green": (0, 128, 0),
    "lime": (0, 255, 0),
    "blue": (0, 0, 255),
    "yellow": (255, 255, 0),
    "cyan": (0, 255, 255),
    "aqua": (0, 255, 255),
    "magenta": (255, 0, 255),
    "fuchsia": (255, 0, 255),
    "orange": (255, 165, 0),
    "purple": (128, 0, 128),
    "pink": (255, 192, 203),
    "brown": (165, 42, 42),
    "gray": (128, 128, 128),
    "grey": (128, 128, 128),
    "silver": (192, 192, 192),
    "navy": (0, 0, 128),
    "teal": (0, 128, 128),
    "olive": (128, 128, 0),
    "maroon": (128, 0, 0),
    "gold": (255, 215, 0),
    "coral": (255, 127, 80),
    "indigo": (75, 0, 130),
    "violet": (238, 130, 238),
    "beige": (245, 245, 220),
    "ivory": (255, 255, 240),
    "tan": (210, 180, 140),
    "crimson": (220, 20, 60),
    "turquoise": (64, 224, 208),
}


def _parse_svg_length(value: str | None, default: float = 0.0) -> float:
    if not value:
        return default
    cleaned = value.strip().lower()
    m = re.match(r"^([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*([a-z%]*)$", cleaned)
    if not m:
        return default
    num = float(m.group(1))
    unit = m.group(2)
    factors = {
        "": 1.0,
        "px": 1.0,
        "pt": 96.0 / 72.0,
        "pc": 16.0,
        "mm": 96.0 / 25.4,
        "cm": 96.0 / 2.54,
        "in": 96.0,
    }
    return num * factors.get(unit, 1.0)


def _parse_svg_color(color_str: str | None) -> tuple[int, int, int] | None:
    if not color_str:
        return None
    s = color_str.strip().lower()
    if s in ("none", "transparent"):
        return None
    if s in _CSS_COLORS:
        return _CSS_COLORS[s]
    if s.startswith("#"):
        hex_part = s[1:]
        if len(hex_part) == 3:
            return tuple(int(c * 2, 16) for c in hex_part)  # type: ignore[return-value]
        if len(hex_part) == 4:
            return tuple(int(c * 2, 16) for c in hex_part[:3])  # type: ignore[return-value]
        if len(hex_part) in (6, 8):
            return (
                int(hex_part[0:2], 16),
                int(hex_part[2:4], 16),
                int(hex_part[4:6], 16),
            )
    m = re.match(r"rgb\(\s*([\d.]+%?)\s*,\s*([\d.]+%?)\s*,\s*([\d.]+%?)\s*\)", s)
    if m:
        vals: list[int] = []
        for g in m.groups():
            if g.endswith("%"):
                vals.append(int(round(float(g[:-1]) * 2.55)))
            else:
                vals.append(int(round(float(g))))
        return (
            max(0, min(255, vals[0])),
            max(0, min(255, vals[1])),
            max(0, min(255, vals[2])),
        )
    return None


def _parse_style_attr(style_str: str | None) -> dict[str, str]:
    out: dict[str, str] = {}
    if not style_str:
        return out
    for part in style_str.split(";"):
        if ":" in part:
            k, v = part.split(":", 1)
            out[k.strip().lower()] = v.strip()
    return out


def _parse_transform(transform_str: str | None) -> np.ndarray:
    """Parse an SVG transform attribute into a 3x3 affine transformation matrix."""
    mat = np.eye(3, dtype=np.float64)
    if not transform_str:
        return mat

    pattern = re.compile(r"([a-zA-Z]+)\s*\(([^)]*)\)")
    for name, args_str in pattern.findall(transform_str):
        nums = [
            float(x)
            for x in re.split(r"[\s,]+", args_str.strip())
            if x.strip()
        ]
        t = np.eye(3, dtype=np.float64)
        lname = name.lower()
        if lname == "translate" and len(nums) >= 1:
            tx = nums[0]
            ty = nums[1] if len(nums) > 1 else 0.0
            t[0, 2] = tx
            t[1, 2] = ty
        elif lname == "scale" and len(nums) >= 1:
            sx = nums[0]
            sy = nums[1] if len(nums) > 1 else sx
            t[0, 0] = sx
            t[1, 1] = sy
        elif lname == "rotate" and len(nums) >= 1:
            ang = math.radians(nums[0])
            c, s = math.cos(ang), math.sin(ang)
            if len(nums) >= 3:
                cx, cy = nums[1], nums[2]
                t1 = np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1]], dtype=np.float64)
                r = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)
                t2 = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], dtype=np.float64)
                t = t1 @ r @ t2
            else:
                t = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)
        elif lname == "skewx" and len(nums) >= 1:
            t[0, 1] = math.tan(math.radians(nums[0]))
        elif lname == "skewy" and len(nums) >= 1:
            t[1, 0] = math.tan(math.radians(nums[0]))
        elif lname == "matrix" and len(nums) >= 6:
            a, b, c, d, e, f = nums[:6]
            t = np.array([[a, c, e], [b, d, f], [0, 0, 1]], dtype=np.float64)
        mat = mat @ t
    return mat


def _apply_matrix(points: np.ndarray, mat: np.ndarray) -> np.ndarray:
    if len(points) == 0:
        return points
    ones = np.ones((len(points), 1), dtype=np.float64)
    hom = np.hstack([points, ones])
    transformed = hom @ mat.T
    return transformed[:, :2]


def _sample_svg_path_d(d_attr: str, samples_per_unit: float = 1.0) -> list[tuple[np.ndarray, bool]]:
    """Sample an SVG path string into a list of (Nx2 points, is_closed) subpaths."""
    if not d_attr.strip():
        return []
    path = parse_path(d_attr)
    subpaths = path.continuous_subpaths()
    result: list[tuple[np.ndarray, bool]] = []
    for sub in subpaths:
        if len(sub) == 0:
            continue
        pts: list[tuple[float, float]] = []
        for seg in sub:
            seg_len = max(1e-3, float(seg.length()))
            n_steps = max(2, min(256, int(math.ceil(seg_len * samples_per_unit))))
            for i in range(n_steps):
                t = i / n_steps
                p = seg.point(t)
                pts.append((float(p.real), float(p.imag)))
        end_p = sub[-1].point(1.0)
        pts.append((float(end_p.real), float(end_p.imag)))
        arr = np.array(pts, dtype=np.float64)
        is_closed = bool(sub.isclosed()) or (np.linalg.norm(arr[0] - arr[-1]) < 1e-2)
        result.append((arr, is_closed))
    return result


def _sample_basic_shape(tag: str, attrib: dict[str, str]) -> list[tuple[np.ndarray, bool]]:
    """Convert basic SVG elements (rect, circle, ellipse, polygon, polyline, line) to point rings."""
    if tag == "rect":
        x = _parse_svg_length(attrib.get("x"), 0.0)
        y = _parse_svg_length(attrib.get("y"), 0.0)
        w = _parse_svg_length(attrib.get("width"), 0.0)
        h = _parse_svg_length(attrib.get("height"), 0.0)
        if w <= 0 or h <= 0:
            return []
        rx = _parse_svg_length(attrib.get("rx"), 0.0)
        ry = _parse_svg_length(attrib.get("ry"), rx)
        if rx <= 0 and ry > 0:
            rx = ry
        rx = min(rx, w * 0.5)
        ry = min(ry, h * 0.5)
        if rx > 0 and ry > 0:
            pts: list[tuple[float, float]] = []
            corners = [
                (x + w - rx, y + ry, -math.pi / 2, 0.0),
                (x + w - rx, y + h - ry, 0.0, math.pi / 2),
                (x + rx, y + h - ry, math.pi / 2, math.pi),
                (x + rx, y + ry, math.pi, 3 * math.pi / 2),
            ]
            for cx, cy, a0, a1 in corners:
                for a in np.linspace(a0, a1, 12):
                    pts.append((cx + rx * math.cos(a), cy + ry * math.sin(a)))
            return [(np.array(pts, dtype=np.float64), True)]
        arr = np.array(
            [[x, y], [x + w, y], [x + w, y + h], [x, y + h]],
            dtype=np.float64,
        )
        return [(arr, True)]

    if tag == "circle":
        cx = _parse_svg_length(attrib.get("cx"), 0.0)
        cy = _parse_svg_length(attrib.get("cy"), 0.0)
        r = _parse_svg_length(attrib.get("r"), 0.0)
        if r <= 0:
            return []
        angles = np.linspace(0, 2 * math.pi, 72, endpoint=False)
        arr = np.column_stack([cx + r * np.cos(angles), cy + r * np.sin(angles)])
        return [(arr, True)]

    if tag == "ellipse":
        cx = _parse_svg_length(attrib.get("cx"), 0.0)
        cy = _parse_svg_length(attrib.get("cy"), 0.0)
        rx = _parse_svg_length(attrib.get("rx"), 0.0)
        ry = _parse_svg_length(attrib.get("ry"), 0.0)
        if rx <= 0 or ry <= 0:
            return []
        angles = np.linspace(0, 2 * math.pi, 72, endpoint=False)
        arr = np.column_stack([cx + rx * np.cos(angles), cy + ry * np.sin(angles)])
        return [(arr, True)]

    if tag in ("polygon", "polyline"):
        raw = attrib.get("points", "").strip()
        if not raw:
            return []
        nums = [float(x) for x in re.split(r"[\s,]+", raw) if x]
        if len(nums) < 4:
            return []
        pts = np.array(
            [(nums[i], nums[i + 1]) for i in range(0, len(nums) - 1, 2)],
            dtype=np.float64,
        )
        return [(pts, tag == "polygon")]

    if tag == "line":
        x1 = _parse_svg_length(attrib.get("x1"), 0.0)
        y1 = _parse_svg_length(attrib.get("y1"), 0.0)
        x2 = _parse_svg_length(attrib.get("x2"), 0.0)
        y2 = _parse_svg_length(attrib.get("y2"), 0.0)
        return [(np.array([[x1, y1], [x2, y2]], dtype=np.float64), False)]

    return []


def _rasterize_svg(svg_bytes: bytes, target_width_mm: float) -> tuple[np.ndarray, float, float]:
    """Parse an SVG and render crisp non-antialiased RGBA layers preserving holes and aspect ratio."""
    root = ET.fromstring(svg_bytes.decode("utf-8", errors="replace"))

    viewbox_attr = root.attrib.get("viewBox") or root.attrib.get("viewbox")
    vb_x, vb_y, vb_w, vb_h = 0.0, 0.0, 0.0, 0.0
    if viewbox_attr:
        parts = [float(p) for p in re.split(r"[\s,]+", viewbox_attr.strip()) if p]
        if len(parts) == 4:
            vb_x, vb_y, vb_w, vb_h = parts

    raw_w = _parse_svg_length(root.attrib.get("width"), vb_w if vb_w > 0 else 500.0)
    raw_h = _parse_svg_length(root.attrib.get("height"), vb_h if vb_h > 0 else 500.0)
    if vb_w <= 0 or vb_h <= 0:
        vb_x, vb_y, vb_w, vb_h = 0.0, 0.0, raw_w, raw_h

    draw_items: list[dict[str, Any]] = []

    def _local_tag(elem: ET.Element) -> str:
        return elem.tag.split("}")[-1].lower()

    def _traverse(
        elem: ET.Element,
        parent_mat: np.ndarray,
        inherited_style: dict[str, str],
    ) -> None:
        tag = _local_tag(elem)
        if tag in ("defs", "clippath", "mask", "title", "desc", "metadata", "style"):
            return

        style = dict(inherited_style)
        for attr_key in ("fill", "stroke", "stroke-width", "fill-opacity", "opacity", "display", "visibility"):
            if attr_key in elem.attrib:
                style[attr_key] = elem.attrib[attr_key]
        style.update(_parse_style_attr(elem.attrib.get("style")))

        if style.get("display", "").lower() == "none" or style.get("visibility", "").lower() == "hidden":
            return

        mat = parent_mat @ _parse_transform(elem.attrib.get("transform"))

        subpaths: list[tuple[np.ndarray, bool]] = []
        if tag == "path":
            d = elem.attrib.get("d", "")
            subpaths = _sample_svg_path_d(d, samples_per_unit=1.0)
        elif tag in ("rect", "circle", "ellipse", "polygon", "polyline", "line"):
            subpaths = _sample_basic_shape(tag, elem.attrib)

        if subpaths:
            fill_val = style.get("fill", "black")
            stroke_val = style.get("stroke", "none")
            fill_rgb = _parse_svg_color(fill_val)
            stroke_rgb = _parse_svg_color(stroke_val)
            stroke_w = _parse_svg_length(style.get("stroke-width"), 1.0)
            opacity = float(style.get("opacity", "1.0"))
            fill_opacity = float(style.get("fill-opacity", "1.0")) * opacity

            if fill_opacity > 0.1 and (fill_rgb is not None or stroke_rgb is not None):
                transformed_subs = [(_apply_matrix(pts, mat), closed) for pts, closed in subpaths]
                draw_items.append(
                    {
                        "subpaths": transformed_subs,
                        "fill_rgb": fill_rgb,
                        "stroke_rgb": stroke_rgb,
                        "stroke_w": stroke_w,
                    }
                )

        for child in elem:
            _traverse(child, mat, style)

    _traverse(root, np.eye(3, dtype=np.float64), {})

    # Determine bounding box fallback if viewBox was not set properly
    if vb_w <= 0 or vb_h <= 0:
        all_pts = [pts for item in draw_items for pts, _ in item["subpaths"] if len(pts) > 0]
        if all_pts:
            stacked = np.vstack(all_pts)
            min_x, min_y = stacked.min(axis=0)
            max_x, max_y = stacked.max(axis=0)
            vb_x, vb_y = float(min_x), float(min_y)
            vb_w = max(1.0, float(max_x - min_x))
            vb_h = max(1.0, float(max_y - min_y))
        else:
            vb_x, vb_y, vb_w, vb_h = 0.0, 0.0, 100.0, 100.0

    aspect = vb_h / vb_w
    target_height_mm = target_width_mm * aspect

    # Compute crisp super-resolution working canvas (>= 12.5 px/mm, e.g. 1000 px at 80 mm)
    longest_mm = max(target_width_mm, target_height_mm)
    px_per_mm = min(2400.0 / max(1.0, longest_mm), max(12.5, 1000.0 / max(1.0, longest_mm)))
    width_px = max(64, int(round(target_width_mm * px_per_mm)))
    height_px = max(64, int(round(target_height_mm * px_per_mm)))

    canvas = np.zeros((height_px, width_px, 4), dtype=np.uint8)
    sx = width_px / vb_w
    sy = height_px / vb_h

    for item in draw_items:
        scaled_polys: list[np.ndarray] = []
        for pts, _ in item["subpaths"]:
            if len(pts) < 2:
                continue
            px_pts = np.column_stack([
                np.round((pts[:, 0] - vb_x) * sx).astype(np.int32),
                np.round((pts[:, 1] - vb_y) * sy).astype(np.int32),
            ])
            scaled_polys.append(px_pts)

        if not scaled_polys:
            continue

        if item["fill_rgb"] is not None:
            closed_polys = [p for p in scaled_polys if len(p) >= 3]
            if closed_polys:
                # cv2.fillPoly handles multiple subpaths with even-odd / hole rules automatically
                r, g, b = item["fill_rgb"]
                cv2.fillPoly(canvas, closed_polys, color=(r, g, b, 255), lineType=cv2.LINE_8)

        if item["stroke_rgb"] is not None and item["stroke_w"] > 0:
            r, g, b = item["stroke_rgb"]
            thickness = max(1, int(round(item["stroke_w"] * (sx + sy) * 0.5)))
            for p, (_, closed) in zip(scaled_polys, item["subpaths"]):
                cv2.polylines(canvas, [p], isClosed=closed, color=(r, g, b, 255), thickness=thickness, lineType=cv2.LINE_8)

    return canvas, target_width_mm, target_height_mm


def _load_raster(image_bytes: bytes, target_width_mm: float) -> tuple[np.ndarray, float, float]:
    """Load PNG/JPG/WEBP into super-resolution RGBA (>= 12.5 px/mm) using AREA/CUBIC interpolation."""
    img = Image.open(io.BytesIO(image_bytes))
    img = ImageOps.exif_transpose(img).convert("RGBA")
    src_w, src_h = img.size
    if src_w <= 0 or src_h <= 0:
        raise ValueError("La imagen está vacía o tiene dimensiones inválidas.")

    aspect = src_h / src_w
    target_height_mm = target_width_mm * aspect
    longest_mm = max(target_width_mm, target_height_mm)
    px_per_mm = min(2400.0 / max(1.0, longest_mm), max(12.5, 1000.0 / max(1.0, longest_mm)))
    width_px = max(64, int(round(target_width_mm * px_per_mm)))
    height_px = max(64, int(round(target_height_mm * px_per_mm)))

    src_rgba = np.array(img, dtype=np.uint8)
    # Use INTER_AREA when downscaling and INTER_CUBIC when upscaling to avoid Lanczos ringing halos
    interp = cv2.INTER_AREA if (width_px < src_w or height_px < src_h) else cv2.INTER_CUBIC
    resized = cv2.resize(src_rgba, (width_px, height_px), interpolation=interp)
    return resized, target_width_mm, target_height_mm


def load_source_to_rgba(
    file_bytes: bytes,
    filename: str,
    target_width_mm: float,
) -> tuple[np.ndarray, float, float, str]:
    """Load raster or SVG bytes into an RGBA NumPy array and physical dimensions in mm."""
    lower_name = (filename or "").lower()
    is_svg = lower_name.endswith(".svg") or b"<svg" in file_bytes[:1024].lower()
    if is_svg:
        rgba, w_mm, h_mm = _rasterize_svg(file_bytes, target_width_mm)
        return rgba, w_mm, h_mm, "svg"
    rgba, w_mm, h_mm = _load_raster(file_bytes, target_width_mm)
    return rgba, w_mm, h_mm, "raster"


def _compute_foreground_mask(rgba: np.ndarray, remove_white_bg: bool) -> np.ndarray:
    """Return boolean mask of valid foreground pixels, removing only perimeter-connected white/transparent bg."""
    alpha = rgba[:, :, 3]
    fg = alpha >= 128

    if remove_white_bg:
        rgb = rgba[:, :, :3].astype(np.int16)
        r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
        c_max = np.maximum(np.maximum(r, g), b)
        c_min = np.minimum(np.minimum(r, g), b)
        sat = c_max - c_min
        lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
        is_white_or_transp = (~fg) | ((lum >= 235.0) & (sat <= 26))

        # Flood-fill from a 1px border around the entire image (4-connected) so only exterior-connected
        # white/transparent regions are removed, preserving interior whites (shields, castles, eyes).
        h, w = fg.shape
        padded = np.pad(
            (is_white_or_transp.astype(np.uint8) * 255),
            ((1, 1), (1, 1)),
            mode="constant",
            constant_values=255,
        )
        ff_mask = np.zeros((h + 4, w + 4), dtype=np.uint8)
        cv2.floodFill(padded, ff_mask, (0, 0), 128, flags=4)
        ext_bg = padded[1:-1, 1:-1] == 128
        # Second pass: peel exterior-connected soft gray drop-shadow halos (180 <= lum < 242) without entering pure white interiors (>= 242)
        shadow_cand = ext_bg | ((lum >= 180.0) & (lum < 242.0) & (sat <= 26))
        padded_s = np.pad(
            (shadow_cand.astype(np.uint8) * 255),
            ((1, 1), (1, 1)),
            mode="constant",
            constant_values=255,
        )
        ff_s = np.zeros((h + 4, w + 4), dtype=np.uint8)
        cv2.floodFill(padded_s, ff_s, (0, 0), 128, flags=4)
        ext_bg = padded_s[1:-1, 1:-1] == 128
        fg = fg & (~ext_bg)

    return fg


def _encode_preview_png_data_url(rgba: np.ndarray) -> str:
    """Encode an RGBA image into a base64 PNG data URL for frontend preview."""
    pil_img = Image.fromarray(rgba, mode="RGBA")
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _smooth_ring_preserving_corners(
    ring: list[tuple[float, float]],
    mm_per_px: float,
    passes: int = 3,
    corner_angle_deg: float = 100.0,
) -> list[tuple[float, float]]:
    """Vectorize and smooth a raster contour ring with corner-preserving Chaikin subdivision.

    Uses resolution-proportional RDP pre-decimation to eliminate 1-px pixel staircases,
    detects sharp corners (< corner_angle_deg) so they remain crisp, and applies
    pixel-scale-bounded Chaikin passes (keeping long straight segments straight and
    preventing shrinkage/bowing) with a topology validity guard for thin slivers.
    """
    pts = list(ring[:-1]) if (len(ring) >= 2 and ring[0] == ring[-1]) else list(ring)
    if len(pts) < 4:
        return list(ring)

    mm_px = max(1e-4, float(mm_per_px))
    n_passes = max(1, min(4, int(passes)))

    def _interior_angle_deg(
        p_prev: tuple[float, float],
        p_curr: tuple[float, float],
        p_next: tuple[float, float],
    ) -> float:
        ax, ay = p_prev[0] - p_curr[0], p_prev[1] - p_curr[1]
        bx, by = p_next[0] - p_curr[0], p_next[1] - p_curr[1]
        la = math.hypot(ax, ay)
        lb = math.hypot(bx, by)
        if la < 1e-9 or lb < 1e-9:
            return 180.0
        cos_v = max(-1.0, min(1.0, (ax * bx + ay * by) / (la * lb)))
        return math.degrees(math.acos(cos_v))

    def _bounded_chaikin_chain(
        chain: list[tuple[float, float]],
        closed: bool,
        max_cut_mm: float,
    ) -> list[tuple[float, float]]:
        cur = list(chain)
        if len(cur) < 3:
            return cur
        for p_idx in range(n_passes):
            cut_cap = max_cut_mm * (0.5 ** p_idx)
            m = len(cur)
            if closed:
                nxt: list[tuple[float, float]] = []
                for i in range(m):
                    p0 = cur[i]
                    p1 = cur[(i + 1) % m]
                    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
                    elen = math.hypot(dx, dy)
                    if elen < 1e-9:
                        continue
                    t = min(0.25, cut_cap / elen)
                    nxt.append((p0[0] + t * dx, p0[1] + t * dy))
                    nxt.append((p1[0] - t * dx, p1[1] - t * dy))
                cur = nxt
            else:
                nxt = [cur[0]]
                for i in range(m - 1):
                    p0 = cur[i]
                    p1 = cur[i + 1]
                    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
                    elen = math.hypot(dx, dy)
                    if elen < 1e-9:
                        continue
                    t = min(0.25, cut_cap / elen)
                    if i > 0:
                        nxt.append((p0[0] + t * dx, p0[1] + t * dy))
                    if i < m - 2:
                        nxt.append((p1[0] - t * dx, p1[1] - t * dy))
                nxt.append(cur[-1])
                cur = nxt
        return cur

    arr = np.asarray(pts, dtype=np.float32).reshape(-1, 1, 2)
    eps_post = max(0.012, min(0.032, 0.20 * mm_px))
    max_cut_mm = 2.0 * mm_px

    # Try primary resolution-proportional tolerance first; fall back to finer tolerance if a thin sliver self-intersects
    for eps_factor in (0.75, 0.35):
        eps_pre = max(0.015, eps_factor * mm_px)
        approx = cv2.approxPolyDP(arr, eps_pre, closed=True)
        if len(approx) < 3:
            continue

        verts: list[tuple[float, float]] = [(float(p[0][0]), float(p[0][1])) for p in approx]
        n = len(verts)

        # Detect sharp corners (< corner_angle_deg) + 1-px beveled sharp corners
        is_corner = [
            _interior_angle_deg(verts[(i - 1) % n], verts[i], verts[(i + 1) % n]) < corner_angle_deg
            for i in range(n)
        ]
        edge_lens = [
            math.hypot(verts[(i + 1) % n][0] - verts[i][0], verts[(i + 1) % n][1] - verts[i][1])
            for i in range(n)
        ]
        bevel_max = 2.2 * mm_px
        long_min = 3.0 * mm_px
        if n >= 4:
            for i in range(n):
                j = (i + 1) % n
                if edge_lens[i] <= bevel_max and edge_lens[(i - 1) % n] >= long_min and edge_lens[j] >= long_min:
                    p_prev = verts[(i - 1) % n]
                    p_i = verts[i]
                    p_j = verts[j]
                    p_next = verts[(j + 1) % n]
                    ax, ay = p_prev[0] - p_i[0], p_prev[1] - p_i[1]
                    bx, by = p_next[0] - p_j[0], p_next[1] - p_j[1]
                    la, lb = math.hypot(ax, ay), math.hypot(bx, by)
                    if la > 1e-9 and lb > 1e-9:
                        cos_v = max(-1.0, min(1.0, (ax * bx + ay * by) / (la * lb)))
                        if math.degrees(math.acos(cos_v)) < corner_angle_deg:
                            is_corner[i] = True
                            is_corner[j] = True

        corner_indices = [i for i, flag in enumerate(is_corner) if flag]
        if not corner_indices:
            smoothed_pts = _bounded_chaikin_chain(verts, closed=True, max_cut_mm=max_cut_mm)
        else:
            smoothed_pts = []
            num_c = len(corner_indices)
            for ci in range(num_c):
                start_i = corner_indices[ci]
                end_i = corner_indices[(ci + 1) % num_c]
                chain: list[tuple[float, float]] = [verts[start_i]]
                k = (start_i + 1) % n
                while k != end_i:
                    chain.append(verts[k])
                    k = (k + 1) % n
                chain.append(verts[end_i])
                smoothed_pts.extend(
                    _bounded_chaikin_chain(chain, closed=False, max_cut_mm=max_cut_mm)[:-1]
                )

        if len(smoothed_pts) < 3:
            continue

        s_arr = np.asarray(smoothed_pts, dtype=np.float32).reshape(-1, 1, 2)
        final_approx = cv2.approxPolyDP(s_arr, eps_post, closed=True)
        cand = [(float(p[0][0]), float(p[0][1])) for p in final_approx] if len(final_approx) >= 3 else smoothed_pts
        if cand[0] != cand[-1]:
            cand.append(cand[0])
        if Polygon(cand).is_valid:
            return cand

    return list(ring)


def _extract_shapely_polygons(
    mask: np.ndarray,
    mm_per_px_x: float,
    mm_per_px_y: float,
    width_mm: float,
    height_mm: float,
    min_area_mm2: float = 0.6,
) -> list[Polygon]:
    """Clean a binary color mask morphologically and extract valid Shapely polygons with internal holes."""
    if not np.any(mask):
        return []

    # Minimal 3x3 morphological close to seal 1px anti-aliasing gaps without closing letter holes
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    mask_u8 = (mask.astype(np.uint8)) * 255
    cleaned = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, kernel)

    # Remove small connected components (< adaptive min_area_mm2)
    min_area_px = min_area_mm2 / (mm_per_px_x * mm_per_px_y)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    filtered = np.zeros_like(cleaned)
    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_AREA] >= min_area_px:
            filtered[labels == lbl] = 255

    if not np.any(filtered):
        return []

    # Pad by 1px so shapes touching the image border form clean closed contours
    padded = np.pad(filtered, ((1, 1), (1, 1)), mode="constant", constant_values=0)
    contours, hierarchy = cv2.findContours(padded, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hierarchy is None or len(contours) == 0:
        return []

    hier = hierarchy[0]
    half_w = width_mm * 0.5
    half_h = height_mm * 0.5
    mm_per_px = 0.5 * (mm_per_px_x + mm_per_px_y)

    def _cnt_to_mm_ring(cnt: np.ndarray) -> list[tuple[float, float]]:
        pts = cnt.reshape(-1, 2).astype(np.float64) - 1.0  # remove 1px pad
        xs = pts[:, 0] * mm_per_px_x - half_w
        ys = pts[:, 1] * mm_per_px_y - half_h
        ring = list(zip(xs.tolist(), ys.tolist()))
        if len(ring) >= 3 and ring[0] != ring[-1]:
            ring.append(ring[0])
        return ring

    polygons: list[Polygon] = []
    for idx, cnt in enumerate(contours):
        parent_idx = int(hier[idx][3])
        if parent_idx != -1:
            continue  # only process top-level outer shells here

        if len(cnt) < 3 or cv2.contourArea(cnt) < min_area_px:
            continue

        shell = _cnt_to_mm_ring(cnt)
        if len(shell) < 4:
            continue

        smooth_shell = _smooth_ring_preserving_corners(shell, mm_per_px=mm_per_px)
        shell_geom = Polygon(smooth_shell)
        if not shell_geom.is_valid:
            shell_geom = make_valid(shell_geom)
        if shell_geom.is_empty or shell_geom.area < min_area_mm2 * 0.5:
            shell_geom = Polygon(shell)
            if not shell_geom.is_valid:
                shell_geom = make_valid(shell_geom)

        holes: list[list[tuple[float, float]]] = []
        child_idx = int(hier[idx][2])
        while child_idx != -1:
            hole_cnt = contours[child_idx]
            if len(hole_cnt) >= 3 and cv2.contourArea(hole_cnt) >= min_area_px:
                hole_ring = _cnt_to_mm_ring(hole_cnt)
                if len(hole_ring) >= 4:
                    holes.append(hole_ring)
            child_idx = int(hier[child_idx][0])  # next sibling hole

        if holes:
            hole_geoms = []
            for h_ring in holes:
                smooth_h = _smooth_ring_preserving_corners(h_ring, mm_per_px=mm_per_px)
                hg = Polygon(smooth_h)
                if not hg.is_valid:
                    hg = make_valid(hg)
                if hg.is_empty or hg.area < min_area_mm2 * 0.4:
                    hg = Polygon(h_ring)
                    if not hg.is_valid:
                        hg = make_valid(hg)
                if not hg.is_empty:
                    hole_geoms.append(hg)
            poly = shell_geom.difference(unary_union(hole_geoms)) if hole_geoms else shell_geom
        else:
            poly = shell_geom
        if not poly.is_valid:
            poly = make_valid(poly)

        for final_p in _flatten_polygons(poly):
            if final_p.area >= min_area_mm2:
                polygons.append(final_p)

    return polygons


def _flatten_polygons(geom: Any) -> list[Polygon]:
    """Extract only valid non-empty Polygon instances from any Shapely geometry."""
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom] if geom.area > 0 else []
    if isinstance(geom, MultiPolygon) or hasattr(geom, "geoms"):
        out: list[Polygon] = []
        for g in geom.geoms:
            out.extend(_flatten_polygons(g))
        return out
    return []


def _cv_lab_to_std_lab(lab: np.ndarray) -> np.ndarray:
    """Convert OpenCV 8-bit-scaled CIELAB (L in 0..255, a/b shifted +128) to standard CIELAB."""
    out = np.empty_like(lab, dtype=np.float32)
    out[..., 0] = lab[..., 0] * (100.0 / 255.0)
    out[..., 1] = lab[..., 1] - 128.0
    out[..., 2] = lab[..., 2] - 128.0
    return out


def _assign_nearest_centers(fg_lab: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Assign foreground Lab pixels to nearest center in chunks to avoid giant temporary allocations."""
    n = len(fg_lab)
    labels = np.empty(n, dtype=np.int32)
    chunk = 200_000
    for start in range(0, n, chunk):
        sl = fg_lab[start : start + chunk]
        dists = np.sum((sl[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        labels[start : start + chunk] = np.argmin(dists, axis=1)
    return labels


def _auto_detect_lab_centers(
    quant_rgb: np.ndarray,
    lab_img: np.ndarray,
    fg_mask: np.ndarray,
    source_type: str,
    max_colors: int = 12,
) -> np.ndarray:
    """Automatically detect distinct embroidery thread colors in CIELAB while ignoring anti-aliasing fringes."""
    # Prefer flat interior non-edge pixels on rasters so resize/JPEG/anti-aliasing transitions do not create ghost threads
    sample_mask = fg_mask
    if source_type == "raster":
        fg_u8 = fg_mask.astype(np.uint8) * 255
        eroded = cv2.erode(fg_u8, np.ones((5, 5), dtype=np.uint8), iterations=1) > 0
        blurred = cv2.GaussianBlur(quant_rgb, (5, 5), 0)
        grad = np.max(np.abs(quant_rgb.astype(np.int16) - blurred.astype(np.int16)), axis=2)
        flat_interior = eroded & (grad <= 12)
        if int(np.count_nonzero(flat_interior)) >= max(200, int(0.10 * np.count_nonzero(fg_mask))):
            sample_mask = flat_interior

    interior_lab = lab_img[sample_mask]
    interior_rgb = quant_rgb[sample_mask]
    n_int = len(interior_lab)

    if n_int > 35_000:
        rng = np.random.default_rng(42)
        idx = rng.choice(n_int, size=35_000, replace=False)
        sample_lab = interior_lab[idx]
        sample_rgb = interior_rgb[idx]
    else:
        sample_lab = interior_lab
        sample_rgb = interior_rgb

    # Coarse quantization check: if image already has very few unique colors (e.g. flat SVG or 1-color logo)
    unique_coarse = np.unique(np.round(sample_lab / 4.0).astype(np.int16), axis=0)
    k_probe = max(1, min(max_colors, 10, len(unique_coarse)))

    if k_probe == 1:
        return np.mean(sample_lab, axis=0, keepdims=True).astype(np.float32)

    km = KMeans(n_clusters=k_probe, random_state=42, n_init=3)
    km.fit(sample_lab)
    raw_labels = km.labels_
    raw_centers = km.cluster_centers_.astype(np.float32)
    counts = np.bincount(raw_labels, minlength=k_probe)
    total = float(max(1, len(sample_lab)))

    # Evaluate clusters from largest to smallest and merge perceptual / same-hue shading twins
    order = np.argsort(-counts)
    kept: list[dict[str, Any]] = []

    for cid in order:
        cnt = int(counts[cid])
        if cnt == 0:
            continue
        share = cnt / total
        c_lab = raw_centers[cid]
        c_std = _cv_lab_to_std_lab(c_lab)
        c_rgb_mean = np.mean(sample_rgb[raw_labels == cid], axis=0)
        c_rgb = tuple(int(np.clip(round(v), 0, 255)) for v in c_rgb_mean)
        thread = match_nearest_janome_thread(c_rgb)

        # Compute perceptual distance to every already-kept thread cluster
        merged_into: dict[str, Any] | None = None
        min_de = float("inf")
        c_chroma = float(math.hypot(c_std[1], c_std[2]))
        c_hue = math.degrees(math.atan2(c_std[2], c_std[1]))

        for k_item in kept:
            k_std = k_item["std_lab"]
            de = float(np.linalg.norm(c_std - k_std))
            if de < min_de:
                min_de = de

            if k_item["thread_code"] == thread["code"]:
                merged_into = k_item
                break

            k_chroma = float(math.hypot(k_std[1], k_std[2]))
            k_hue = math.degrees(math.atan2(k_std[2], k_std[1]))
            hue_diff = abs((c_hue - k_hue + 180.0) % 360.0 - 180.0)
            both_chromatic = c_chroma >= 14.0 and k_chroma >= 14.0
            both_achromatic = c_chroma < 14.0 and k_chroma < 14.0

            # Merge shading/highlight variations of the same thread color (e.g. gold highlights + mid gold)
            same_shade = (
                de < 15.0
                or (both_chromatic and hue_diff <= 28.0 and de < 28.0)
                or (both_achromatic and abs(float(c_std[0] - k_std[0])) < 24.0)
            )
            if same_shade:
                merged_into = k_item
                break

        if merged_into is not None:
            # Weighted merge into dominant cluster so center stays anchored to the main tone
            w_old = merged_into["count"]
            w_new = w_old + cnt
            merged_into["lab"] = (merged_into["lab"] * w_old + c_lab * cnt) / w_new
            merged_into["std_lab"] = _cv_lab_to_std_lab(merged_into["lab"])
            merged_into["count"] = w_new
            continue

        # Ignore tiny anti-aliasing/noise slivers unless they are crisp high-contrast non-blend details
        if kept and (share < 0.006 and not (share >= 0.002 and min_de >= 30.0)):
            continue
        if len(kept) >= 2 and share < 0.025:
            # Drop small clusters whose color is a linear blend (anti-aliasing/bicubic fringe) between two kept threads
            is_blend = False
            for i_a in range(len(kept)):
                pa = kept[i_a]["std_lab"]
                for i_b in range(i_a + 1, len(kept)):
                    pb = kept[i_b]["std_lab"]
                    ab = pb - pa
                    ab2 = float(np.dot(ab, ab))
                    if ab2 < 1e-3:
                        continue
                    t = float(np.dot(c_std - pa, ab) / ab2)
                    if 0.08 <= t <= 0.92:
                        proj = pa + t * ab
                        if float(np.linalg.norm(c_std - proj)) < 15.0:
                            is_blend = True
                            break
                if is_blend:
                    break
            if is_blend:
                continue

        kept.append(
            {
                "lab": c_lab.copy(),
                "std_lab": c_std,
                "count": cnt,
                "thread_code": thread["code"],
            }
        )
        if len(kept) >= max_colors:
            break

    if not kept:
        return raw_centers[:1]

    return np.vstack([k_item["lab"] for k_item in kept]).astype(np.float32)


def analyze_and_quantize(
    file_bytes: bytes,
    filename: str,
    target_width_mm: float = 80.0,
    num_colors: int = 4,
    remove_white_bg: bool = True,
    auto_colors: bool = False,
) -> dict[str, Any]:
    """Preprocess image/SVG, quantize colors (auto or K-Means), match Janome threads, and extract polygons."""
    target_width_mm = max(10.0, min(300.0, float(target_width_mm)))
    num_colors = max(1, min(12, int(num_colors)))

    rgba, width_mm, height_mm, source_type = load_source_to_rgba(
        file_bytes, filename, target_width_mm
    )
    h_px, w_px = rgba.shape[:2]
    mm_per_px_x = width_mm / w_px
    mm_per_px_y = height_mm / h_px
    px_area_mm2 = mm_per_px_x * mm_per_px_y

    fg_mask = _compute_foreground_mask(rgba, remove_white_bg=remove_white_bg)
    fg_coords = np.argwhere(fg_mask)
    if len(fg_coords) == 0:
        raise ValueError(
            "No se detectaron píxeles bordables tras eliminar el fondo. "
            "Prueba desactivando 'Quitar fondo blanco automáticamente'."
        )

    # Edge-preserving bilateral filter on raster images to suppress compression noise / halos before quantization
    rgb_src = rgba[:, :, :3]
    if source_type == "raster":
        quant_rgb = cv2.bilateralFilter(rgb_src, d=5, sigmaColor=28, sigmaSpace=28)
    else:
        quant_rgb = rgb_src

    # Quantize in perceptual CIELAB color space
    lab_img = cv2.cvtColor(quant_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    fg_lab = lab_img[fg_mask]

    if auto_colors:
        lab_centers = _auto_detect_lab_centers(
            quant_rgb=quant_rgb,
            lab_img=lab_img,
            fg_mask=fg_mask,
            source_type=source_type,
            max_colors=12,
        )
        effective_k = len(lab_centers)
    else:
        # Sample up to 60,000 pixels for fast, deterministic K-Means
        if len(fg_lab) > 60000:
            rng = np.random.default_rng(42)
            sample_idx = rng.choice(len(fg_lab), size=60000, replace=False)
            sample_pixels = fg_lab[sample_idx]
        else:
            sample_pixels = fg_lab

        unique_colors = np.unique(np.round(sample_pixels).astype(np.uint8), axis=0)
        effective_k = max(1, min(num_colors, len(unique_colors)))

        if effective_k == 1:
            lab_centers = np.mean(sample_pixels, axis=0, keepdims=True).astype(np.float32)
        else:
            kmeans = KMeans(n_clusters=effective_k, random_state=42, n_init=5)
            kmeans.fit(sample_pixels)
            lab_centers = kmeans.cluster_centers_.astype(np.float32)

    # Assign all foreground pixels to their nearest centroid in CIELAB (chunked to keep RAM low)
    fg_labels = _assign_nearest_centers(fg_lab, lab_centers)

    full_labels = np.full((h_px, w_px), -1, dtype=np.int32)
    full_labels[fg_mask] = fg_labels

    # Spatial 3x3 mode filter on border pixels to absorb anti-aliasing fringes without erasing 1px outlines
    if effective_k > 1:
        is_fg_f = fg_mask.astype(np.float32)
        fg_neighbor_count = cv2.boxFilter(is_fg_f, -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
        counts = np.stack(
            [
                cv2.boxFilter((full_labels == c).astype(np.float32), -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
                for c in range(effective_k)
            ],
            axis=0,
        )
        mode_labels = np.argmax(counts, axis=0)
        mode_count = np.max(counts, axis=0)
        safe_lbl = np.maximum(full_labels, 0)
        own_count = np.take_along_axis(counts, safe_lbl[None, :, :], axis=0)[0]
        is_border = fg_mask & (own_count < fg_neighbor_count - 0.5)
        absorb_mask = is_border & (own_count <= 2.5) & (mode_count >= 4.0)
        full_labels[absorb_mask] = mode_labels[absorb_mask]

    # Build quantized RGBA preview (foreground pixels colored with matched Janome thread RGB)
    quantized_rgba = np.zeros_like(rgba)

    # Group clusters that map to the exact same Janome thread code
    merged_by_code: dict[str, dict[str, Any]] = {}
    for cid in range(effective_k):
        c_mask = full_labels == cid
        pixel_count = int(np.count_nonzero(c_mask))
        if pixel_count == 0:
            continue

        c_pixels = quant_rgb[c_mask]
        sample_rgb = np.median(c_pixels, axis=0) if len(c_pixels) else np.mean(c_pixels, axis=0)
        c_rgb = tuple(int(np.clip(round(v), 0, 255)) for v in sample_rgb)
        thread = match_nearest_janome_thread(c_rgb)
        code = thread["code"]

        if code in merged_by_code:
            merged_by_code[code]["mask"] |= c_mask
            merged_by_code[code]["pixel_count"] += pixel_count
        else:
            is_white_candidate = (
                c_rgb[0] >= 235
                and c_rgb[1] >= 235
                and c_rgb[2] >= 235
                and (max(c_rgb) - min(c_rgb)) <= 25
            )
            merged_by_code[code] = {
                "mask": c_mask,
                "pixel_count": pixel_count,
                "thread": thread,
                "is_background_candidate": is_white_candidate,
            }

    total_fg_pixels = max(1, len(fg_lab))
    color_layers: list[dict[str, Any]] = []

    # Order layers from largest area to smallest area (natural embroidery layering: background fills first, details last)
    sorted_groups = sorted(
        merged_by_code.values(),
        key=lambda item: item["pixel_count"],
        reverse=True,
    )

    for idx, item in enumerate(sorted_groups):
        mask = item["mask"]
        thread = item["thread"]
        tr, tg, tb = thread["rgb"]
        quantized_rgba[mask] = (tr, tg, tb, 255)

        lum = 0.2126 * tr + 0.7152 * tg + 0.0722 * tb
        is_detail_layer = (lum < 85.0) or ((item["pixel_count"] / total_fg_pixels) < 0.08)
        layer_min_area = 0.35 if is_detail_layer else 0.6

        polygons = _extract_shapely_polygons(
            mask,
            mm_per_px_x=mm_per_px_x,
            mm_per_px_y=mm_per_px_y,
            width_mm=width_mm,
            height_mm=height_mm,
            min_area_mm2=layer_min_area,
        )
        poly_area_mm2 = sum(p.area for p in polygons)
        if poly_area_mm2 < layer_min_area:
            continue

        color_id = f"color_{idx}_{thread['code']}"
        color_layers.append(
            {
                "id": color_id,
                "thread": thread,
                "pixel_count": item["pixel_count"],
                "area_mm2": round(poly_area_mm2, 2),
                "percentage": round((item["pixel_count"] / total_fg_pixels) * 100.0, 1),
                "is_background_candidate": item["is_background_candidate"],
                "active": True,
                "polygon_count": len(polygons),
                "polygons": polygons,
            }
        )

    if not color_layers:
        raise ValueError(
            "Todas las regiones detectadas eran demasiado pequeñas o quedaron filtradas por el limpiado morfológico. "
            "Aumenta el tamaño del diseño o revisa la imagen."
        )

    preview_data_url = _encode_preview_png_data_url(quantized_rgba)
    source_preview_url = _encode_preview_png_data_url(rgba)

    return {
        "source_type": source_type,
        "width_mm": round(width_mm, 2),
        "height_mm": round(height_mm, 2),
        "width_px": w_px,
        "height_px": h_px,
        "px_area_mm2": px_area_mm2,
        "auto_colors": auto_colors,
        "detected_colors": len(color_layers),
        "preview_data_url": preview_data_url,
        "source_preview_url": source_preview_url,
        "color_layers": color_layers,
    }
