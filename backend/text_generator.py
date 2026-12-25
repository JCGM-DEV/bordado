"""Typography & Monogram vector/polygon generator using Ubuntu system TTF/OTF fonts."""

from __future__ import annotations

import hashlib
import io
import math
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from shapely.affinity import rotate, scale, translate
from shapely.geometry import MultiPolygon, Polygon
from shapely.validation import make_valid

from backend.image_processor import MIN_AREA_MM2, _encode_preview_png_data_url, _flatten_polygons
from backend.palette import JANOME_ELNA_PALETTE

FONT_SEARCH_DIRS = [
    Path("/usr/share/fonts"),
    Path("/usr/local/share/fonts"),
    Path.home() / ".local" / "share" / "fonts",
]

CUSTOM_FONTS_DIR = Path(__file__).resolve().parent / "custom_fonts"
MAX_CUSTOM_FONT_BYTES = 15 * 1024 * 1024

# Curated embroidery-friendly fonts present on standard Ubuntu desktops
_CURATED_SPECS: list[tuple[str, str, str, str]] = [
    ("chancery", "URW Chancery L (Caligráfica / Script)", "Script / Caligráfica", "/usr/share/fonts/opentype/urw-base35/Z003-MediumItalic.otf"),
    ("palladio_bold", "Palladio Bold (Monograma Romano)", "Monograma / Clásica", "/usr/share/fonts/opentype/urw-base35/P052-Bold.otf"),
    ("bookman_demi", "Bookman Demi (Serif Ancha)", "Monograma / Clásica", "/usr/share/fonts/opentype/urw-base35/URWBookman-Demi.otf"),
    ("century_bold", "Century Schoolbook Bold (Colegial)", "Serif / Colegial", "/usr/share/fonts/opentype/urw-base35/C059-Bold.otf"),
    ("gothic_demi", "URW Gothic Demi (Bloque Geométrico)", "Sans-Serif / Moderna", "/usr/share/fonts/opentype/urw-base35/URWGothic-Demi.otf"),
    ("lato_black", "Lato Black (Sans-Serif Gruesa)", "Sans-Serif / Moderna", "/usr/share/fonts/truetype/lato/Lato-Black.ttf"),
    ("lato_bold", "Lato Bold (Sans-Serif Limpia)", "Sans-Serif / Moderna", "/usr/share/fonts/truetype/lato/Lato-Bold.ttf"),
    ("lib_serif_bold", "Liberation Serif Bold (Clásica)", "Serif / Colegial", "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf"),
    ("lib_sans_bold", "Liberation Sans Bold (Estándar)", "Sans-Serif / Moderna", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
    ("dejavu_serif_bold", "DejaVu Serif Bold", "Serif / Colegial", "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"),
    ("dejavu_sans_bold", "DejaVu Sans Bold", "Sans-Serif / Moderna", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ("ubuntu", "Ubuntu Regular", "Sans-Serif / Moderna", "/usr/share/fonts/truetype/ubuntu/Ubuntu[wdth,wght].ttf"),
]

_EXCLUDED_FONT_KEYWORDS = (
    "fontawesome",
    "opens___",
    "standardsymbols",
    "d050000l",
    "fallback",
    "emoji",
    "symbol",
    "cjk",
    "noto",
    "dingbat",
    "math",
)

_FONT_CACHE: list[dict[str, Any]] | None = None
_FONT_BY_ID: dict[str, dict[str, Any]] = {}


def _classify_font_category(name: str) -> str:
    low = name.lower()
    if any(k in low for k in ("italic", "oblique", "chancery", "script", "z003")):
        return "Script / Itálica"
    if any(k in low for k in ("serif", "roman", "palladio", "bookman", "century", "c059", "p052")):
        return "Serif / Monograma"
    if any(k in low for k in ("mono", "courier")):
        return "Monoespaciada"
    return "Sans-Serif / Sistema"


def save_custom_font(file_bytes: bytes, filename: str) -> dict[str, Any]:
    """Validate and save a user-uploaded .TTF/.OTF font file, refreshing the font cache."""
    global _FONT_CACHE
    raw_name = Path(filename or "").name
    ext = Path(raw_name).suffix.lower()
    if ext not in (".ttf", ".otf"):
        raise ValueError("Solo se admiten fuentes con extensión .TTF o .OTF.")
    if not file_bytes or len(file_bytes) > MAX_CUSTOM_FONT_BYTES:
        raise ValueError("El archivo de fuente está vacío o supera el límite de 15 MB.")

    try:
        ImageFont.truetype(io.BytesIO(file_bytes), 32)
    except Exception as exc:
        raise ValueError(f"El archivo no es una fuente TTF/OTF válida: {exc}") from exc

    CUSTOM_FONTS_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^a-zA-Z0-9._-]+", "_", raw_name).strip("_")
    if not safe_name.lower().endswith((".ttf", ".otf")):
        safe_name = f"{safe_name or 'fuente'}{ext}"
    dest = CUSTOM_FONTS_DIR / safe_name
    dest.write_bytes(file_bytes)

    _FONT_CACHE = None
    fonts = list_available_fonts()
    resolved_dest = str(dest.resolve())
    for entry in fonts:
        if entry["path"] == resolved_dest:
            return entry
    raise ValueError("No se pudo registrar la fuente subida.")


def list_available_fonts() -> list[dict[str, Any]]:
    """Scan custom uploaded, curated, and Ubuntu system TTF/OTF fonts and return sorted metadata list."""
    global _FONT_CACHE, _FONT_BY_ID
    if _FONT_CACHE is not None:
        return _FONT_CACHE

    fonts: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    by_id: dict[str, dict[str, Any]] = {}

    # 0. User-uploaded custom fonts first
    if CUSTOM_FONTS_DIR.exists():
        custom_files: list[Path] = []
        for ext in ("*.ttf", "*.otf", "*.TTF", "*.OTF"):
            custom_files.extend(CUSTOM_FONTS_DIR.glob(ext))
        for p in sorted(custom_files, key=lambda x: x.name.lower()):
            resolved = str(p.resolve())
            if resolved in seen_paths:
                continue
            try:
                f = ImageFont.truetype(resolved, 32)
                fam, style = f.getname()
                label = f"{fam} ({style})" if style else fam
            except Exception:
                continue
            fid = "custom_" + hashlib.sha1(resolved.encode("utf-8")).hexdigest()[:10]
            entry = {
                "id": fid,
                "name": label,
                "category": _classify_font_category(label),
                "path": resolved,
                "is_curated": False,
                "is_custom": True,
            }
            fonts.append(entry)
            seen_paths.add(resolved)
            by_id[fid] = entry

    # 1. Curated priority fonts next
    for fid, display_name, category, raw_path in _CURATED_SPECS:
        p = Path(raw_path)
        if p.exists():
            resolved = str(p.resolve())
            entry = {
                "id": fid,
                "name": display_name,
                "category": category,
                "path": resolved,
                "is_curated": True,
                "is_custom": False,
            }
            fonts.append(entry)
            seen_paths.add(resolved)
            by_id[fid] = entry

    # 2. Scan Ubuntu font directories for additional system TTF/OTF fonts
    discovered: list[Path] = []
    for root in FONT_SEARCH_DIRS:
        if not root.exists():
            continue
        for ext in ("*.ttf", "*.otf"):
            discovered.extend(root.rglob(ext))

    system_entries: list[dict[str, Any]] = []
    for p in sorted(discovered, key=lambda x: x.name.lower()):
        resolved = str(p.resolve())
        if resolved in seen_paths:
            continue
        low = p.name.lower()
        if any(bad in low for bad in _EXCLUDED_FONT_KEYWORDS):
            continue
        try:
            f = ImageFont.truetype(resolved, 32)
            fam, style = f.getname()
            label = f"{fam} ({style})" if style else fam
        except Exception:
            continue

        fid = "sys_" + hashlib.sha1(resolved.encode("utf-8")).hexdigest()[:10]
        entry = {
            "id": fid,
            "name": label,
            "category": _classify_font_category(label),
            "path": resolved,
            "is_curated": False,
            "is_custom": False,
        }
        seen_paths.add(resolved)
        system_entries.append(entry)
        by_id[fid] = entry

    # Sort system entries alphabetically by display name and deduplicate identical labels
    seen_labels = {e["name"] for e in fonts}
    for entry in sorted(system_entries, key=lambda e: e["name"].lower()):
        if entry["name"] in seen_labels:
            continue
        seen_labels.add(entry["name"])
        fonts.append(entry)

    _FONT_CACHE = fonts
    _FONT_BY_ID = by_id
    return fonts


def _resolve_font_path(font_id: str) -> str:
    fonts = list_available_fonts()
    if font_id in _FONT_BY_ID:
        return _FONT_BY_ID[font_id]["path"]
    if fonts:
        return fonts[0]["path"]
    raise FileNotFoundError("No se encontraron fuentes TTF/OTF disponibles en el sistema.")


def get_thread_by_code(thread_code: str | None) -> dict[str, Any]:
    """Lookup an official Janome/Elna thread dictionary by catalog code."""
    code_str = str(thread_code or "207").strip()
    for entry in JANOME_ELNA_PALETTE:
        if entry["code"] == code_str:
            return {
                "jef_index": entry["jef_index"],
                "code": entry["code"],
                "name": entry["name"],
                "rgb": list(entry["rgb"]),
                "hex": entry["hex"],
                "brand": entry["brand"],
                "original_rgb": list(entry["rgb"]),
                "original_hex": entry["hex"],
                "distance": 0.0,
            }
    fallback = JANOME_ELNA_PALETTE[11]  # 207 Azul
    return {
        "jef_index": fallback["jef_index"],
        "code": fallback["code"],
        "name": fallback["name"],
        "rgb": list(fallback["rgb"]),
        "hex": fallback["hex"],
        "brand": fallback["brand"],
        "original_rgb": list(fallback["rgb"]),
        "original_hex": fallback["hex"],
        "distance": 0.0,
    }


def _extract_glyph_polygons(
    ch: str,
    font: ImageFont.FreeTypeFont,
    mm_per_px: float,
    baseline_ref_y: float,
) -> tuple[list[Polygon], float]:
    """Render a single glyph at high resolution and extract Shapely polygons with holes in mm."""
    if ch == " ":
        try:
            adv_px = float(font.getlength(" "))
        except Exception:
            adv_px = font.size * 0.35
        return [], adv_px * mm_per_px

    try:
        adv_px = float(font.getlength(ch))
    except Exception:
        adv_px = font.size * 0.6

    bbox = font.getbbox(ch, anchor="ls")
    if not bbox:
        return [], adv_px * mm_per_px

    bx0, by0, bx1, by1 = bbox
    pad = 16
    w = max(32, (bx1 - bx0) + pad * 2)
    h = max(32, (by1 - by0) + pad * 2)

    img = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(img)
    # Anchor 'ls' places left-baseline at (origin_x, origin_y)
    origin_x = pad - bx0
    origin_y = pad - by0
    draw.text((origin_x, origin_y), ch, fill=255, font=font, anchor="ls")

    arr = np.array(img, dtype=np.uint8)
    _, binary = cv2.threshold(arr, 127, 255, cv2.THRESH_BINARY)
    if not np.any(binary):
        return [], adv_px * mm_per_px

    padded = np.pad(binary, ((1, 1), (1, 1)), mode="constant", constant_values=0)
    contours, hierarchy = cv2.findContours(padded, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hierarchy is None or len(contours) == 0:
        return [], adv_px * mm_per_px

    hier = hierarchy[0]
    min_area_px = max(9.0, 0.35 / (mm_per_px * mm_per_px))

    def _cnt_to_mm_ring(cnt: np.ndarray) -> list[tuple[float, float]]:
        pts = cnt.reshape(-1, 2).astype(np.float64) - 1.0
        # Map x relative to character origin_x, y relative to baseline origin_y (+Y down)
        xs = (pts[:, 0] - origin_x) * mm_per_px
        ys = (pts[:, 1] - origin_y + baseline_ref_y) * mm_per_px
        ring = list(zip(xs.tolist(), ys.tolist()))
        if len(ring) >= 3 and ring[0] != ring[-1]:
            ring.append(ring[0])
        return ring

    polys: list[Polygon] = []
    for idx, cnt in enumerate(contours):
        if int(hier[idx][3]) != -1:
            continue
        if len(cnt) < 3 or cv2.contourArea(cnt) < min_area_px:
            continue
        shell = _cnt_to_mm_ring(cnt)
        if len(shell) < 4:
            continue

        holes: list[list[tuple[float, float]]] = []
        child_idx = int(hier[idx][2])
        while child_idx != -1:
            hcnt = contours[child_idx]
            if len(hcnt) >= 3 and cv2.contourArea(hcnt) >= min_area_px:
                hr = _cnt_to_mm_ring(hcnt)
                if len(hr) >= 4:
                    holes.append(hr)
            child_idx = int(hier[child_idx][0])

        poly = Polygon(shell, holes)
        if not poly.is_valid:
            poly = make_valid(poly)
        for p in _flatten_polygons(poly):
            sp = p.simplify(0.05, preserve_topology=True)
            if not sp.is_valid:
                sp = make_valid(sp)
            for fp in _flatten_polygons(sp):
                if fp.area >= 0.45:
                    polys.append(fp)

    return polys, max(adv_px * mm_per_px, 1.0)


def _layout_line_glyphs(
    line_text: str,
    font: ImageFont.FreeTypeFont,
    mm_per_px: float,
    letter_spacing_mm: float,
    layout_mode: str,
) -> list[Polygon]:
    """Arrange glyphs for a single line according to horizontal, monogram, arc, or vertical layout."""
    glyphs: list[dict[str, Any]] = []
    n = len(line_text)

    for idx, ch in enumerate(line_text):
        polys, adv_mm = _extract_glyph_polygons(ch, font, mm_per_px, baseline_ref_y=0.0)
        scale_factor = 1.0
        if layout_mode == "monogram_classic" and n >= 2:
            mid = n // 2
            if n == 2:
                scale_factor = 1.25 if idx == 0 else 0.90
            elif idx == mid:
                scale_factor = 1.40
            else:
                scale_factor = 0.85

        if abs(scale_factor - 1.0) > 1e-3 and polys:
            polys = [scale(p, xfact=scale_factor, yfact=scale_factor, origin=(adv_mm * 0.5, 0.0)) for p in polys]
            adv_mm *= scale_factor

        glyphs.append({"char": ch, "polys": polys, "adv": adv_mm, "scale": scale_factor})

    if layout_mode == "vertical":
        placed: list[Polygon] = []
        cursor_y = 0.0
        for g in glyphs:
            if not g["polys"]:
                cursor_y += g["adv"] + letter_spacing_mm
                continue
            minx, miny, maxx, maxy = Polygon().bounds if not g["polys"] else _polys_bounds(g["polys"])
            cx = (minx + maxx) * 0.5
            h = maxy - miny
            for p in g["polys"]:
                placed.append(translate(p, xoff=-cx, yoff=cursor_y - miny))
            cursor_y += h + max(1.0, letter_spacing_mm + 2.0)
        return _center_polys(placed)

    # First place sequentially left-to-right along baseline
    x_cursor = 0.0
    positioned: list[tuple[list[Polygon], float, float]] = []
    for idx, g in enumerate(glyphs):
        polys = g["polys"]
        adv = g["adv"]
        if polys:
            minx, miny, maxx, maxy = _polys_bounds(polys)
            char_w = max(adv, maxx - minx)
            # In monogram classic, align vertical centers on y=0
            y_shift = -((miny + maxy) * 0.5) if layout_mode == "monogram_classic" else 0.0
            shifted = [translate(p, xoff=x_cursor, yoff=y_shift) for p in polys]
            cx = x_cursor + (minx + maxx) * 0.5
            positioned.append((shifted, cx, char_w))
        else:
            positioned.append(([], x_cursor + adv * 0.5, adv))
        x_cursor += adv + (letter_spacing_mm if idx < n - 1 else 0.0)

    flat = [p for plist, _, _ in positioned for p in plist]
    if not flat:
        return []

    if layout_mode in ("arc_up", "arc_down"):
        minx, miny, maxx, maxy = _polys_bounds(flat)
        total_w = max(5.0, maxx - minx)
        char_h = max(4.0, maxy - miny)
        cx_mid = (minx + maxx) * 0.5
        cy_mid = (miny + maxy) * 0.5

        radius = max(char_h * 1.4, total_w / math.radians(105.0))
        arc_polys: list[Polygon] = []
        sign = 1.0 if layout_mode == "arc_up" else -1.0

        for plist, cx, _ in positioned:
            if not plist:
                continue
            dx = cx - cx_mid
            theta = dx / radius  # angle in radians
            if layout_mode == "arc_up":
                # Top of circle: theta=0 at (0, -radius), positive x goes clockwise (+theta)
                tx = radius * math.sin(theta)
                ty = -radius * math.cos(theta)
                rot_deg = math.degrees(theta)
            else:
                # Bottom bowl: text reads left-to-right across lower curve
                tx = radius * math.sin(theta)
                ty = radius * math.cos(theta)
                rot_deg = -math.degrees(theta)

            for p in plist:
                p_local = translate(p, xoff=-cx, yoff=-cy_mid)
                p_rot = rotate(p_local, rot_deg, origin=(0.0, 0.0))
                arc_polys.append(translate(p_rot, xoff=tx, yoff=ty))

        return _center_polys(arc_polys)

    return _center_polys(flat)


def _polys_bounds(polys: list[Polygon]) -> tuple[float, float, float, float]:
    xs: list[float] = []
    ys: list[float] = []
    for p in polys:
        x0, y0, x1, y1 = p.bounds
        xs.extend([x0, x1])
        ys.extend([y0, y1])
    return min(xs), min(ys), max(xs), max(ys)


def _center_polys(polys: list[Polygon]) -> list[Polygon]:
    if not polys:
        return []
    minx, miny, maxx, maxy = _polys_bounds(polys)
    cx = (minx + maxx) * 0.5
    cy = (miny + maxy) * 0.5
    return [translate(p, xoff=-cx, yoff=-cy) for p in polys]


def _build_monogram_frame(
    text_polys: list[Polygon],
    frame_type: str,
    letter_height_mm: float,
) -> Polygon | None:
    """Create a 2.4 mm satin-friendly hollow border frame around text_polys."""
    if frame_type == "none" or not text_polys:
        return None

    minx, miny, maxx, maxy = _polys_bounds(text_polys)
    w = maxx - minx
    h = maxy - miny
    pad = max(4.5, letter_height_mm * 0.25)
    ring_thick = 2.4

    if frame_type == "circle":
        radius = math.hypot(w * 0.5, h * 0.5) + pad
        angles = np.linspace(0, 2 * math.pi, 96, endpoint=False)
        outer = Polygon([( (radius + ring_thick) * math.cos(a), (radius + ring_thick) * math.sin(a) ) for a in angles])
        inner = Polygon([( radius * math.cos(a), radius * math.sin(a) ) for a in angles])
        ring = outer.difference(inner)
        return _flatten_polygons(make_valid(ring))[0]

    if frame_type == "diamond":
        rx = (w * 0.5 + h * 0.5) * 0.85 + pad
        ry = rx
        inner = Polygon([(0.0, -ry), (rx, 0.0), (0.0, ry), (-rx, 0.0)])
        outer = inner.buffer(ring_thick, join_style=1)
        ring = outer.difference(inner)
        return _flatten_polygons(make_valid(ring))[0]

    if frame_type == "shield":
        hw = max(w * 0.5 + pad, h * 0.48 + pad)
        top_y = -(h * 0.5 + pad)
        mid_y = h * 0.12
        bot_y = h * 0.5 + pad * 1.45
        pts = [
            (-hw, top_y),
            (0.0, top_y - pad * 0.28),
            (hw, top_y),
            (hw, mid_y),
            (hw * 0.62, bot_y * 0.72),
            (0.0, bot_y),
            (-hw * 0.62, bot_y * 0.72),
            (-hw, mid_y),
        ]
        inner = Polygon(pts).buffer(1.2, join_style=1)
        outer = inner.buffer(ring_thick, join_style=1)
        ring = outer.difference(inner)
        return _flatten_polygons(make_valid(ring))[0]

    return None


def _render_layers_preview(color_layers: list[dict[str, Any]]) -> tuple[str, float, float]:
    """Render all polygon layers to an RGBA PNG data URL for UI background overlay."""
    all_polys = [p for lyr in color_layers for p in lyr["polygons"]]
    if not all_polys:
        return "", 10.0, 10.0

    minx, miny, maxx, maxy = _polys_bounds(all_polys)
    width_mm = max(2.0, maxx - minx)
    height_mm = max(2.0, maxy - miny)

    px_per_mm = min(800.0 / max(width_mm, height_mm), 10.0)
    px_per_mm = max(3.0, px_per_mm)
    w_px = max(32, int(math.ceil(width_mm * px_per_mm)) + 8)
    h_px = max(32, int(math.ceil(height_mm * px_per_mm)) + 8)
    cx = (minx + maxx) * 0.5
    cy = (miny + maxy) * 0.5

    canvas = np.zeros((h_px, w_px, 4), dtype=np.uint8)

    def _to_px(coords: Any) -> np.ndarray:
        arr = np.array(list(coords), dtype=np.float64)
        xs = np.round((arr[:, 0] - cx) * px_per_mm + w_px * 0.5).astype(np.int32)
        ys = np.round((arr[:, 1] - cy) * px_per_mm + h_px * 0.5).astype(np.int32)
        return np.column_stack([xs, ys])

    for lyr in color_layers:
        r, g, b = lyr["thread"]["rgb"]
        for p in lyr["polygons"]:
            rings = [_to_px(p.exterior.coords)]
            for h in p.interiors:
                rings.append(_to_px(h.coords))
            cv2.fillPoly(canvas, rings, color=(int(r), int(g), int(b), 255), lineType=cv2.LINE_8)

    return _encode_preview_png_data_url(canvas), round(width_mm, 2), round(height_mm, 2)


def generate_text_monogram_layers(
    text: str,
    font_id: str = "palladio_bold",
    letter_height_mm: float = 22.0,
    letter_spacing_mm: float = 1.5,
    layout_mode: str = "horizontal",
    frame_type: str = "none",
    thread_code: str = "207",
    frame_thread_code: str | None = None,
    stitch_mode: str = "plumetis",
    offset_x_mm: float = 0.0,
    offset_y_mm: float = 0.0,
    text_align: str = "center",
    rotation_deg: float = 0.0,
    scale_x_pct: float = 100.0,
    scale_y_pct: float = 100.0,
) -> dict[str, Any]:
    """Generate Shapely polygon color layers for text or 3-initial monograms."""
    clean_text = (text or "").strip("\r\n")
    if not clean_text or not clean_text.strip():
        raise ValueError("Escribe al menos un carácter o inicial para generar el texto.")

    letter_height_mm = max(5.0, min(150.0, float(letter_height_mm)))
    letter_spacing_mm = max(-3.0, min(25.0, float(letter_spacing_mm)))
    text_align = text_align if text_align in ("left", "center", "right") else "center"
    rotation_deg = max(-180.0, min(180.0, float(rotation_deg)))
    scale_x_pct = max(30.0, min(300.0, float(scale_x_pct)))
    scale_y_pct = max(30.0, min(300.0, float(scale_y_pct)))
    font_path = _resolve_font_path(font_id)

    # Render at high resolution (~240 px minimum) and calibrate cap height using 'H'
    probe_px = max(200, int(round(letter_height_mm * 14.0)))
    try:
        font = ImageFont.truetype(font_path, probe_px)
    except Exception:
        font = ImageFont.truetype(_resolve_font_path("lib_sans_bold"), probe_px)

    cap_bbox = font.getbbox("H", anchor="ls")
    cap_px = float(max(20, cap_bbox[3] - cap_bbox[1])) if cap_bbox else float(probe_px * 0.72)
    mm_per_px = letter_height_mm / cap_px

    lines = [ln for ln in clean_text.splitlines() if ln.strip()]
    if layout_mode != "horizontal" or len(lines) <= 1:
        text_polys = _layout_line_glyphs(
            lines[0] if lines else clean_text,
            font=font,
            mm_per_px=mm_per_px,
            letter_spacing_mm=letter_spacing_mm,
            layout_mode=layout_mode,
        )
    else:
        line_entries: list[tuple[list[Polygon], float, float, float, float] | None] = []
        max_w = 0.0
        for ln in lines:
            lpolys = _layout_line_glyphs(
                ln,
                font=font,
                mm_per_px=mm_per_px,
                letter_spacing_mm=letter_spacing_mm,
                layout_mode="horizontal",
            )
            if not lpolys:
                line_entries.append(None)
                continue
            minx, miny, maxx, maxy = _polys_bounds(lpolys)
            w = maxx - minx
            if w > max_w:
                max_w = w
            line_entries.append((lpolys, minx, miny, maxx, maxy))

        stacked: list[Polygon] = []
        y_cursor = 0.0
        line_gap = max(2.5, letter_height_mm * 0.32)
        for entry in line_entries:
            if entry is None:
                y_cursor += letter_height_mm + line_gap
                continue
            lpolys, minx, miny, maxx, maxy = entry
            w = maxx - minx
            if text_align == "left":
                x_align = -max_w * 0.5 + w * 0.5
            elif text_align == "right":
                x_align = max_w * 0.5 - w * 0.5
            else:
                x_align = 0.0
            for p in lpolys:
                stacked.append(translate(p, xoff=x_align, yoff=y_cursor - miny))
            y_cursor += (maxy - miny) + line_gap
        text_polys = _center_polys(stacked)

    # Filter out tiny artifacts < 0.8 mm^2 while keeping delicate punctuation >= 0.8 mm^2
    text_polys = [p for p in text_polys if p.area >= 0.8]
    if not text_polys:
        raise ValueError("No se pudieron extraer polígonos válidos del texto con este tamaño.")

    # Apply independent X/Y scaling around origin before building the frame so frame fits scaled text
    if abs(scale_x_pct - 100.0) > 1e-3 or abs(scale_y_pct - 100.0) > 1e-3:
        sx = scale_x_pct / 100.0
        sy = scale_y_pct / 100.0
        text_polys = [scale(p, xfact=sx, yfact=sy, origin=(0.0, 0.0)) for p in text_polys]

    frame_poly = _build_monogram_frame(text_polys, frame_type=frame_type, letter_height_mm=letter_height_mm)

    # Apply rotation around (0, 0) to both text and frame
    if abs(rotation_deg) > 1e-3:
        text_polys = [rotate(p, rotation_deg, origin=(0.0, 0.0)) for p in text_polys]
        if frame_poly is not None:
            frame_poly = rotate(frame_poly, rotation_deg, origin=(0.0, 0.0))

    # Shift to requested (offset_x_mm, offset_y_mm)
    text_polys = [translate(p, xoff=offset_x_mm, yoff=offset_y_mm) for p in text_polys]
    if frame_poly is not None:
        frame_poly = translate(frame_poly, xoff=offset_x_mm, yoff=offset_y_mm)

    main_thread = get_thread_by_code(thread_code)
    valid_mode = stitch_mode if stitch_mode in ("auto", "plumetis", "tatami") else "auto"

    color_layers: list[dict[str, Any]] = []
    if frame_poly is not None and frame_poly.area >= MIN_AREA_MM2:
        frame_code = frame_thread_code or main_thread["code"]
        frame_thread = get_thread_by_code(frame_code)
        if frame_thread["code"] == main_thread["code"]:
            text_polys = text_polys + [frame_poly]
        else:
            color_layers.append(
                {
                    "id": f"text_frame_{frame_thread['code']}",
                    "thread": frame_thread,
                    "pixel_count": int(round(frame_poly.area * 100)),
                    "area_mm2": round(frame_poly.area, 2),
                    "percentage": 0.0,
                    "is_background_candidate": False,
                    "active": True,
                    "polygon_count": 1,
                    "polygons": [frame_poly],
                    "stitch_mode": "auto",
                }
            )

    text_area = sum(p.area for p in text_polys)
    color_layers.insert(
        0,
        {
            "id": f"text_main_{main_thread['code']}",
            "thread": main_thread,
            "pixel_count": int(round(text_area * 100)),
            "area_mm2": round(text_area, 2),
            "percentage": 100.0,
            "is_background_candidate": False,
            "active": True,
            "polygon_count": len(text_polys),
            "polygons": text_polys,
            "stitch_mode": valid_mode,
            "font_id": font_id,
        },
    )

    # Recompute area percentages across layers
    total_area = max(1e-6, sum(l["area_mm2"] for l in color_layers))
    for lyr in color_layers:
        lyr["percentage"] = round((lyr["area_mm2"] / total_area) * 100.0, 1)

    preview_url, width_mm, height_mm = _render_layers_preview(color_layers)

    return {
        "source_type": "text",
        "width_mm": width_mm,
        "height_mm": height_mm,
        "preview_data_url": preview_url,
        "source_preview_url": preview_url,
        "color_layers": color_layers,
    }

