"""Native Wilcom-compatible .JPX and .JEF exporters & inspector for Elna eXpressive 830 / Janome."""

from __future__ import annotations

import argparse
import datetime
import io
import json
import math
import re
import struct
import unicodedata
from pathlib import Path
from typing import Any

import pyembroidery
from PIL import Image, ImageDraw

from backend.palette import match_nearest_janome_thread

REFERENCE_PATH = Path(__file__).resolve().parent / "reference_header.bin"

JPX_FORMAT_FLAG = 1
JPX_THREAD_STOP_CODE = 0x0D
JPX_BRAND_SIGNATURE = b"JANOME" + (b"\x00" * 10)  # 16 bytes
JPX_THREAD_RECORD_SIZE = 44  # uint32 idx + 4B RGB0 + uint32 code + 32B ASCII name

# Safe signed 8-bit delta caps (strictly < 127 so -128 / 0x80 escape byte can never be emitted)
MAX_SILENT_JUMP_STEP_01MM = 120  # 12.0 mm (Wilcom uses up to ~120 for non-trim moves)
MAX_TRIM_JUMP_STEP_01MM = 70     # 7.0 mm (Wilcom divides trim moves into >=4 steps of <=7.0 mm)
MAX_STITCH_STEP_01MM = 120       # 12.0 mm hard safety cap per raw 2-byte stitch


def _split_delta_steps(dx: int, dy: int, n_steps: int) -> list[tuple[int, int]]:
    """Split integer delta (dx, dy) into n_steps integer deltas whose sum equals (dx, dy) exactly."""
    n_steps = max(1, int(n_steps))
    steps: list[tuple[int, int]] = []
    prev_x = 0
    prev_y = 0
    for k in range(1, n_steps + 1):
        nx = int(round((dx * k) / n_steps))
        ny = int(round((dy * k) / n_steps))
        sx = nx - prev_x
        sy = ny - prev_y
        # Guarantee signed 8-bit range [-127, 127] (never -128 / 0x80)
        sx = max(-127, min(127, sx))
        sy = max(-127, min(127, sy))
        steps.append((sx, sy))
        prev_x += sx
        prev_y += sy
    # Apply any rare clamping residual into final step if needed
    rem_x = dx - prev_x
    rem_y = dy - prev_y
    while rem_x != 0 or rem_y != 0:
        cx = max(-127, min(127, rem_x))
        cy = max(-127, min(127, rem_y))
        steps.append((cx, cy))
        rem_x -= cx
        rem_y -= cy
    return steps


def _resolve_jef_palette_indices(threads: list[dict[str, Any]]) -> list[int]:
    """Resolve official Janome/Elna JEF palette indices (1..78) without consecutive duplicates."""
    indices: list[int] = []
    last_idx: int | None = None
    for th in threads:
        idx = th.get("jef_index")
        if not isinstance(idx, int) or not (1 <= idx <= 78):
            rgb = th.get("rgb", (0, 0, 0))
            matched = match_nearest_janome_thread((int(rgb[0]), int(rgb[1]), int(rgb[2])))
            idx = int(matched["jef_index"])
        # Avoid identical consecutive JEF indices when two distinct colors happen to map to the same slot
        if last_idx is not None and idx == last_idx:
            idx = (idx % 78) + 1
        indices.append(idx)
        last_idx = idx
    return indices


def _format_jpx_thread_name(thread: dict[str, Any]) -> bytes:
    """Format thread name as 32-byte NUL-padded ASCII matching Wilcom/Janome conventions."""
    raw_name = str(thread.get("name") or "").strip()
    # Prefer English canonical name inside parentheses, e.g. 'Oro Viejo (Old Gold)' -> 'Old Gold'
    paren_match = re.search(r"\(([^)]+)\)", raw_name)
    if paren_match:
        candidate = paren_match.group(1).strip()
    elif raw_name:
        candidate = raw_name
    else:
        rgb = thread.get("rgb", (0, 0, 0))
        candidate = f"R{int(rgb[0])} G{int(rgb[1])} B{int(rgb[2])}"

    ascii_name = unicodedata.normalize("NFKD", candidate).encode("ascii", "ignore").decode("ascii").strip()
    if not ascii_name:
        rgb = thread.get("rgb", (0, 0, 0))
        ascii_name = f"R{int(rgb[0])} G{int(rgb[1])} B{int(rgb[2])}"
    encoded = ascii_name.encode("ascii")[:31]
    return encoded.ljust(32, b"\x00")


def _parse_numeric_thread_code(thread: dict[str, Any]) -> int:
    """Extract numeric Janome thread catalog number for the 44-byte JPX thread record."""
    digits = re.sub(r"\D", "", str(thread.get("code", "")))
    return int(digits) if digits else 0


def _select_jpx_hoop_code(extents_01mm: tuple[int, int, int, int]) -> int:
    """Select native Wilcom/Janome/Elna JPX hoop code (offset 0x28) from exact 0.1 mm extents.

    Thresholds verified across 90 native Wilcom .JPX designs for Elna eXpressive 830 / Janome:
      - 14 (0x0E): <= 100 x 90 mm (FA10 / small)
      - 24 (0x18): <= 110 x 110 mm (Hoop A / F)
      - 12 (0x0C): <= 126 x 110 mm (Hoop B horizontal)
      - 25 (0x19): <= 140 x 140 mm (SQ14b)
      -  6 (0x06): <= 140 x 200 mm (RE20b)
      - 65535 (0xFFFF): > 140 x 200 mm (SQ20b 200x200, RE28b 200x280, custom/large)
    """
    left, top, right, bottom = extents_01mm
    sym_w_mm = max(left, right) * 0.2
    sym_h_mm = max(top, bottom) * 0.2

    if sym_w_mm <= 100.0 and sym_h_mm <= 90.0:
        return 14
    if sym_w_mm <= 110.0 and sym_h_mm <= 110.0:
        return 24
    if sym_w_mm <= 126.0 and sym_h_mm <= 110.0:
        return 12
    if sym_w_mm <= 140.0 and sym_h_mm <= 140.0:
        return 25
    if sym_w_mm <= 140.0 and sym_h_mm <= 200.0:
        return 6
    return 0xFFFF


def _select_jef_hoop_code(extents_01mm: tuple[int, int, int, int], fallback_code: int = 2) -> int:
    """Select standard .JEF hoop code (0..4) fitting the exact 0.1 mm extents."""
    left, top, right, bottom = extents_01mm
    w = max(left, right) * 2
    h = max(top, bottom) * 2
    if w <= 500 and h <= 500:
        return 1  # 50x50
    if w <= 1100 and h <= 1100:
        return 0  # 110x110
    if w <= 1260 and h <= 1100:
        return 3  # 126x110
    if w <= 1400 and h <= 2000:
        return 2  # 140x200
    if w <= 2000 and h <= 2000:
        return 4  # 200x200
    return fallback_code


def _encode_janome_stitch_stream(
    stitch_plan: dict[str, Any],
) -> tuple[bytes, int, tuple[int, int, int, int]]:
    """Encode stitch_plan into a native Wilcom-compatible Janome/Elna JEF/JPX stitch stream.

    Key hardware conventions verified across 90 Wilcom .JPX files:
      1. Stream begins with `80 02 00 00` (initial zero-jump anchor).
      2. Moves to the first stitch of a design or after COLOR_CHANGE split into
         `N = max(1, ceil(max(|dx|,|dy|) / 120))` equal steps: `(N - 1)` JUMPs + 1 landing STITCH
         (zero `00 00` needle drops after jumps).
      3. Mid-design TRIM + JUMP divides `(dx, dy)` into `N = max(4, ceil(max(|dx|,|dy|) / 70))`
         equal steps: `(N - 1) >= 3` consecutive non-zero `80 02` JUMPs (native Elna/Janome
         auto-trim trigger) + 1 landing STITCH directly at the target coordinate.
      4. Mid-design silent JUMP (no TRIM) uses `N = max(2, ceil(max(|dx|,|dy|) / 120))` steps
         (only 1 JUMP + 1 landing STITCH for moves <= 24 mm, so auto-trim is not triggered).
      5. COLOR_CHANGE emits `80 01 00 00` (never preceded by a redundant TRIM).
      6. Stream ends with a single `80 02 00 00` followed by `80 10` (END).
      7. `point_count` equals `len(stream) // 2` (exact count of 2-byte words through `80 10`).
    """
    stream = bytearray()
    # Native Wilcom header-to-stream anchor: always starts with JUMP (0, 0)
    stream.extend(b"\x80\x02\x00\x00")

    cur_x = 0
    cur_y = 0
    min_x: int | None = None
    max_x: int | None = None
    min_y: int | None = None
    max_y: int | None = None

    def _record_stitch_pos(px: int, py: int) -> None:
        nonlocal min_x, max_x, min_y, max_y
        if min_x is None:
            min_x = max_x = px
            min_y = max_y = py
        else:
            if px < min_x:
                min_x = px
            if px > max_x:
                max_x = px
            if py < min_y:
                min_y = py
            if py > max_y:
                max_y = py

    def _emit_jump(dx: int, dy: int) -> None:
        stream.extend(b"\x80\x02")
        stream.extend(struct.pack("<bb", dx, dy))

    def _emit_stitch(dx: int, dy: int) -> None:
        stream.extend(struct.pack("<bb", dx, dy))

    at_section_start = True
    pending_jump = False
    pending_trim = False

    for cmd in stitch_plan.get("commands", []):
        ctype = cmd.get("cmd")

        if ctype == "JUMP":
            pending_jump = True
            continue

        if ctype == "TRIM":
            if not at_section_start:
                pending_trim = True
            continue

        if ctype == "COLOR_CHANGE":
            # Elna/Janome cuts thread automatically on color change; discard any pending pre-change trim
            stream.extend(b"\x80\x01\x00\x00")
            at_section_start = True
            pending_jump = False
            pending_trim = False
            continue

        if ctype == "END":
            break

        if ctype != "STITCH":
            continue

        # Convert mm (screen +Y down) to JEF/JPX 0.1 mm units (+Y up)
        tx = int(round(float(cmd["x"]) * 10.0))
        ty = int(round(-float(cmd["y"]) * 10.0))
        dx = tx - cur_x
        dy = ty - cur_y
        max_abs = max(abs(dx), abs(dy))

        if pending_trim and not at_section_start:
            if max_abs > 0:
                # Wilcom trim+jump: >= 3 non-zero JUMPs (<= 7.0 mm each) + 1 landing STITCH
                n_steps = max(4, int(math.ceil(max_abs / MAX_TRIM_JUMP_STEP_01MM)))
                steps = _split_delta_steps(dx, dy, n_steps)
                for sx, sy in steps[:-1]:
                    _emit_jump(sx, sy)
                lx, ly = steps[-1]
                _emit_stitch(lx, ly)
            else:
                # Rare zero-distance explicit trim fallback
                stream.extend(b"\x80\x02\x00\x00" * 3)
            cur_x, cur_y = tx, ty
            _record_stitch_pos(cur_x, cur_y)

        elif at_section_start or pending_jump:
            if max_abs == 0:
                if at_section_start:
                    _emit_stitch(0, 0)
                    _record_stitch_pos(cur_x, cur_y)
            else:
                if at_section_start:
                    # Initial move from (0,0) or after COLOR_CHANGE: 0 JUMPs if <=12 mm, else (N-1) JUMPs + landing STITCH
                    n_steps = max(1, int(math.ceil(max_abs / MAX_SILENT_JUMP_STEP_01MM)))
                else:
                    # Mid-color silent jump (no trim): 1 JUMP + 1 landing STITCH for moves <= 24 mm
                    n_steps = max(2, int(math.ceil(max_abs / MAX_SILENT_JUMP_STEP_01MM)))
                steps = _split_delta_steps(dx, dy, n_steps)
                for sx, sy in steps[:-1]:
                    _emit_jump(sx, sy)
                lx, ly = steps[-1]
                _emit_stitch(lx, ly)
                cur_x, cur_y = tx, ty
                _record_stitch_pos(cur_x, cur_y)

        else:
            # Normal consecutive stitch
            if max_abs == 0:
                continue
            if max_abs <= MAX_STITCH_STEP_01MM:
                _emit_stitch(dx, dy)
                cur_x, cur_y = tx, ty
                _record_stitch_pos(cur_x, cur_y)
            else:
                n_steps = int(math.ceil(max_abs / MAX_STITCH_STEP_01MM))
                for sx, sy in _split_delta_steps(dx, dy, n_steps):
                    _emit_stitch(sx, sy)
                    cur_x += sx
                    cur_y += sy
                    _record_stitch_pos(cur_x, cur_y)

        at_section_start = False
        pending_jump = False
        pending_trim = False

    # Native Wilcom end sequence: single JUMP (0, 0) followed by END (80 10)
    stream.extend(b"\x80\x02\x00\x00")
    stream.extend(b"\x80\x10")

    point_count = len(stream) // 2
    if min_x is None or max_x is None or min_y is None or max_y is None:
        extents = (0, 0, 0, 0)
    else:
        extents = (
            max(0, -min_x),
            max(0, max_y),
            max(0, max_x),
            max(0, -min_y),
        )

    return bytes(stream), point_count, extents


def _pack_jef_hoop_edge_distances(half_w: int, half_h: int, hoop_half_w: int, hoop_half_h: int) -> bytes:
    """Pack 4 int32 hoop-edge distances for a .JEF header (-1 if design exceeds that hoop)."""
    dx = hoop_half_w - half_w
    dy = hoop_half_h - half_h
    if dx >= 0 and dy >= 0:
        return struct.pack("<4i", dx, dy, dx, dy)
    return struct.pack("<4i", -1, -1, -1, -1)


def export_jef_bytes(stitch_plan: dict[str, Any]) -> bytes:
    """Serialize a stitch plan to a native Janome/Elna .JEF binary stream using Wilcom-clean opcodes."""
    threads = stitch_plan.get("threads", [])
    if not threads:
        raise ValueError("El plan de puntadas no contiene hilos para exportar.")

    raw_stream, point_count, extents = _encode_janome_stitch_stream(stitch_plan)
    color_count = len(threads)
    palette_indices = _resolve_jef_palette_indices(threads)

    stitch_offset = 0x74 + (color_count * 8)
    now_bytes = datetime.datetime.now().strftime("%Y%m%d%H%M%S").encode("ascii") + b"\x00\x00"

    hoop = stitch_plan.get("hoop", {})
    jef_hoop_code = _select_jef_hoop_code(extents, fallback_code=int(hoop.get("jef_hoop_code", 2)))
    left, top, right, bottom = extents
    half_w = max(left, right)
    half_h = max(top, bottom)

    header = bytearray()
    header.extend(struct.pack("<I", stitch_offset))         # 0x00: stitch offset
    header.extend(struct.pack("<I", 0x14))                  # 0x04: JEF header flag (20)
    header.extend(now_bytes)                                # 0x08..0x17: YYYYMMDDHHMMSS\0\0
    header.extend(struct.pack("<I", color_count))           # 0x18: color count
    header.extend(struct.pack("<I", point_count))           # 0x1C: point count (2-byte words)
    header.extend(struct.pack("<I", jef_hoop_code))         # 0x20: JEF hoop code (0..4)
    header.extend(struct.pack("<4i", left, top, right, bottom))  # 0x24..0x33: extents from center
    header.extend(_pack_jef_hoop_edge_distances(half_w, half_h, 550, 550))    # 0x34: 110x110 hoop
    header.extend(_pack_jef_hoop_edge_distances(half_w, half_h, 250, 250))    # 0x44: 50x50 hoop
    header.extend(_pack_jef_hoop_edge_distances(half_w, half_h, 700, 1000))   # 0x54: 140x200 hoop
    header.extend(_pack_jef_hoop_edge_distances(half_w, half_h, 700, 1000))   # 0x64: custom hoop
    header.extend(struct.pack(f"<{color_count}I", *palette_indices))          # 0x74: JEF thread indices
    header.extend(struct.pack(f"<{color_count}I", *([JPX_THREAD_STOP_CODE] * color_count)))

    return bytes(header) + raw_stream


def render_thumbnail_bmp(
    stitch_plan: dict[str, Any],
    size: tuple[int, int] = (128, 128),
) -> bytes:
    """Render an anti-aliased preview of the design into a Windows .BMP byte stream."""
    w, h = int(size[0]), int(size[1])
    scale_ss = 2
    img = Image.new("RGB", (w * scale_ss, h * scale_ss), (246, 247, 250))
    draw = ImageDraw.Draw(img)

    threads = stitch_plan.get("threads", [])
    commands = stitch_plan.get("commands", [])

    pts = [c for c in commands if c["cmd"] in ("STITCH", "JUMP")]
    if pts:
        xs = [c["x"] for c in pts]
        ys = [c["y"] for c in pts]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        span_x = max(1.0, max_x - min_x)
        span_y = max(1.0, max_y - min_y)

        pad = 12 * scale_ss
        avail_w = (w * scale_ss) - 2 * pad
        avail_h = (h * scale_ss) - 2 * pad
        scale = min(avail_w / span_x, avail_h / span_y)
        cx = (min_x + max_x) * 0.5
        cy = (min_y + max_y) * 0.5
        ox = (w * scale_ss) * 0.5
        oy = (h * scale_ss) * 0.5

        def _to_px(x_mm: float, y_mm: float) -> tuple[float, float]:
            return (ox + (x_mm - cx) * scale, oy + (y_mm - cy) * scale)

        prev_px: tuple[float, float] | None = None
        for cmd in commands:
            ctype = cmd["cmd"]
            c_idx = int(cmd.get("color_idx", 0))
            rgb = (30, 30, 30)
            if 0 <= c_idx < len(threads):
                rgb = tuple(int(v) for v in threads[c_idx]["rgb"])

            if ctype == "STITCH":
                cur_px = _to_px(cmd["x"], cmd["y"])
                if prev_px is not None:
                    draw.line([prev_px, cur_px], fill=rgb, width=max(1, scale_ss))
                prev_px = cur_px
            elif ctype in ("JUMP", "COLOR_CHANGE", "TRIM", "END"):
                if ctype == "JUMP":
                    prev_px = _to_px(cmd["x"], cmd["y"])
                else:
                    prev_px = None

    final_img = img.resize((w, h), resample=Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    final_img.save(buf, format="BMP")
    return buf.getvalue()


def inspect_jpx_bytes(data: bytes) -> dict[str, Any]:
    """Inspect a native Wilcom / Janome / Elna .JPX file to extract header, thread table, and stitch info."""
    size_bytes = len(data)
    if size_bytes < 64:
        raise ValueError("El archivo .JPX es demasiado pequeño para contener una cabecera válida.")

    stitch_start_pos, format_flag, field_08, bg_image_offset = struct.unpack_from("<4I", data, 0x00)
    timestamp_raw = data[0x10:0x20]
    timestamp = timestamp_raw.rstrip(b"\x00").decode("ascii", errors="replace")
    color_count, point_count, hoop_code = struct.unpack_from("<3I", data, 0x20)
    extents = list(struct.unpack_from("<4i", data, 0x2C))

    color_indices: list[int] = []
    if 0 < color_count <= 256 and 0x3C + color_count * 4 <= size_bytes:
        color_indices = list(struct.unpack_from(f"<{color_count}I", data, 0x3C))

    expected_native_offset = 80 + 52 * color_count
    is_native_jpx = (
        format_flag == JPX_FORMAT_FLAG
        and field_08 == 0
        and color_count > 0
        and stitch_start_pos == expected_native_offset
        and stitch_start_pos <= size_bytes
    )

    brand_signature = ""
    threads_info: list[dict[str, Any]] = []
    if is_native_jpx:
        brand_bytes = data[stitch_start_pos - 16 : stitch_start_pos]
        brand_signature = brand_bytes.rstrip(b"\x00").decode("ascii", errors="replace")
        rec_base = 0x3C + 8 * color_count + 4
        for k in range(color_count):
            off = rec_base + k * JPX_THREAD_RECORD_SIZE
            if off + JPX_THREAD_RECORD_SIZE > stitch_start_pos - 16:
                break
            idx, r, g, b, _pad, code = struct.unpack_from("<IBBBBI", data, off)
            name = data[off + 12 : off + 44].rstrip(b"\x00").decode("ascii", errors="replace")
            threads_info.append(
                {
                    "index": idx,
                    "jef_index": color_indices[k] if k < len(color_indices) else 0,
                    "rgb": [r, g, b],
                    "code": code,
                    "name": name,
                }
            )

    # Detect native trailing JPEG background block ('JPX\0' + len + x + y + JPEG) at bg_image_offset
    jpeg_preview: dict[str, Any] | None = None
    if is_native_jpx and stitch_start_pos < bg_image_offset <= size_bytes - 16:
        if data[bg_image_offset : bg_image_offset + 4] == b"JPX\x00":
            jpeg_len, img_x, img_y = struct.unpack_from("<Iii", data, bg_image_offset + 4)
            jpeg_preview = {
                "offset": bg_image_offset,
                "size_bytes": jpeg_len,
                "offset_x": img_x,
                "offset_y": img_y,
            }

    # Legacy BMP detection (kept for diagnosing older non-native files)
    bmp_info: dict[str, Any] | None = None
    if not is_native_jpx:
        search_start = 0
        while True:
            bm_idx = data.find(b"BM", search_start)
            if bm_idx == -1 or bm_idx + 26 > size_bytes:
                break
            declared_bmp_size = struct.unpack_from("<I", data, bm_idx + 2)[0]
            dib_size = struct.unpack_from("<I", data, bm_idx + 14)[0]
            if dib_size in (12, 40, 52, 56, 108, 124) and 64 <= declared_bmp_size <= size_bytes - bm_idx:
                bmp_w = struct.unpack_from("<i", data, bm_idx + 18)[0]
                bmp_h = abs(struct.unpack_from("<i", data, bm_idx + 22)[0])
                if 16 <= bmp_w <= 1024 and 16 <= bmp_h <= 1024:
                    bmp_info = {
                        "offset": bm_idx,
                        "size_bytes": declared_bmp_size,
                        "width": bmp_w,
                        "height": bmp_h,
                    }
                    break
            search_start = bm_idx + 2

    # Validate reading stitches via pyembroidery.JpxReader
    parsed_stitches = 0
    try:
        pat = pyembroidery.EmbPattern()
        pyembroidery.JpxReader.read(io.BytesIO(data), pat)
        parsed_stitches = pat.count_stitches()
    except Exception:
        parsed_stitches = 0

    return {
        "file_size_bytes": size_bytes,
        "is_native_jpx": is_native_jpx,
        "stitch_start_offset": stitch_start_pos,
        "header_field_0x04": hex(format_flag),
        "bg_image_offset": bg_image_offset,
        "timestamp": timestamp,
        "color_count": color_count,
        "header_field_0x24": point_count,
        "hoop_code": hoop_code,
        "extents_01mm": extents,
        "color_indices": color_indices,
        "brand_signature": brand_signature,
        "threads": threads_info,
        "jpeg_background": jpeg_preview,
        "bmp_preview": bmp_info,
        "parsed_stitch_commands": parsed_stitches,
        "header_hex_preview": data[:0x3C].hex(),
    }


def save_reference_jpx(data: bytes) -> dict[str, Any]:
    """Validate and save a reference .JPX file from Wilcom / Elna eXpressive 830."""
    info = inspect_jpx_bytes(data)
    REFERENCE_PATH.write_bytes(data)
    return info


def load_reference_jpx() -> bytes | None:
    """Load cached reference .JPX bytes if available."""
    if REFERENCE_PATH.exists():
        return REFERENCE_PATH.read_bytes()
    return None


def clear_reference_jpx() -> None:
    """Remove cached reference .JPX file."""
    if REFERENCE_PATH.exists():
        REFERENCE_PATH.unlink()


def export_jpx_bytes(
    stitch_plan: dict[str, Any],
    reference_jpx_bytes: bytes | None = None,
) -> bytes:
    """Serialize stitch_plan into a native Wilcom-compatible Elna eXpressive 830 / Janome .JPX file.

    Binary layout (100% parity with native Wilcom .JPX files):
      0x00 (4B): stitch_start_offset = 80 + 52 * color_count
      0x04 (4B): format_flag = 1
      0x08 (4B): 0
      0x0C (4B): bg_image_offset = 0 (no embedded background JPEG)
      0x10 (16B): ASCII timestamp 'YYYYMMDDHHMMSS\\0\\0'
      0x20 (4B): color_count
      0x24 (4B): point_count = len(stitch_stream) // 2 (2-byte words through 0x80 0x10)
      0x28 (4B): native JPX hoop code (14 / 24 / 12 / 25 / 6 / 65535)
      0x2C (16B): exact 0.1 mm extents (-min_x, max_y, max_x, -min_y)
      0x3C (4*N B): JEF palette indices (1..78)
      0x3C+4*N (4*N B): thread stop codes (0x0D repeated N times)
      0x3C+8*N (4B): color_count repeated
      0x3C+8*N+4 (44*N B): extended thread records (idx:u32, R,G,B,0, code:u32, name:32B ASCII)
      stitch_start_offset-16 (16B): brand signature ('JANOME\\0...')
      stitch_start_offset..: Wilcom-compatible JEF/JPX stitch stream + 0x0000 pad to 4-byte alignment
    """
    threads = stitch_plan.get("threads", [])
    if not threads:
        raise ValueError("El plan de puntadas no contiene hilos para exportar.")

    raw_stream, point_count, extents = _encode_janome_stitch_stream(stitch_plan)
    color_count = len(threads)
    palette_indices = _resolve_jef_palette_indices(threads)
    jpx_hoop_code = _select_jpx_hoop_code(extents)

    # Preserve brand signature from a valid native reference .JPX if loaded (always defaults to JANOME)
    brand_sig = JPX_BRAND_SIGNATURE
    ref_data = reference_jpx_bytes if reference_jpx_bytes is not None else load_reference_jpx()
    if ref_data is not None and len(ref_data) >= 0x84:
        try:
            ref_info = inspect_jpx_bytes(ref_data)
            if ref_info.get("is_native_jpx") and ref_info.get("brand_signature"):
                raw_brand = ref_info["brand_signature"].encode("ascii", "ignore")[:15]
                if raw_brand:
                    brand_sig = raw_brand.ljust(16, b"\x00")
        except Exception:
            pass

    stitch_start_offset = 80 + 52 * color_count
    now_bytes = datetime.datetime.now().strftime("%Y%m%d%H%M%S").encode("ascii") + b"\x00\x00"
    left, top, right, bottom = extents

    header = bytearray()
    header.extend(struct.pack("<4I", stitch_start_offset, JPX_FORMAT_FLAG, 0, 0))  # 0x00..0x0F
    header.extend(now_bytes)                                                        # 0x10..0x1F
    header.extend(struct.pack("<3I", color_count, point_count, jpx_hoop_code))      # 0x20..0x2B
    header.extend(struct.pack("<4i", left, top, right, bottom))                     # 0x2C..0x3B
    header.extend(struct.pack(f"<{color_count}I", *palette_indices))                # 0x3C..
    header.extend(struct.pack(f"<{color_count}I", *([JPX_THREAD_STOP_CODE] * color_count)))
    header.extend(struct.pack("<I", color_count))

    for idx, th in enumerate(threads):
        rgb = th.get("rgb", (0, 0, 0))
        r = max(0, min(255, int(rgb[0])))
        g = max(0, min(255, int(rgb[1])))
        b = max(0, min(255, int(rgb[2])))
        code_num = _parse_numeric_thread_code(th)
        name_bytes = _format_jpx_thread_name(th)
        header.extend(struct.pack("<IBBBBI", idx, r, g, b, 0, code_num))
        header.extend(name_bytes)

    header.extend(brand_sig)

    if len(header) != stitch_start_offset:
        raise RuntimeError(
            f"Error interno de cabecera JPX: tamaño {len(header)} != offset {stitch_start_offset}"
        )

    payload = bytes(header) + raw_stream
    # Wilcom aligns the stitch stream end to a 4-byte boundary (00 00 pad when len % 4 == 2)
    rem = len(payload) % 4
    if rem:
        payload += b"\x00" * (4 - rem)

    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Utilidad de inspección y exportación .JPX para Elna eXpressive 830")
    parser.add_argument("--inspect", type=str, required=True, help="Ruta a un archivo .JPX de referencia")
    args = parser.parse_args()
    path = Path(args.inspect)
    info = inspect_jpx_bytes(path.read_bytes())
    print(json.dumps(info, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
