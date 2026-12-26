"""Professional embroidery stitch engine: pull compensation, underlay, tatami, satin/triple contours, and stitch hygiene."""

from __future__ import annotations

from collections import deque
import heapq
import math
from typing import Any

import cv2
import numpy as np
from shapely.affinity import rotate, scale, translate
from shapely.geometry import LineString, MultiLineString, MultiPoint, MultiPolygon, Point, Polygon, box
from shapely.ops import nearest_points, unary_union, voronoi_diagram
from shapely.prepared import prep
from shapely.validation import make_valid

from backend.palette import JANOME_ELNA_PALETTE, get_hoop_spec

MIN_STITCH_MM = 0.41
MAX_STITCH_MM = 6.99
SHORT_JUMP_THRESHOLD_MM = 1.8
DEFAULT_TRIM_DISTANCE_MM = 3.0
MIN_REGION_AREA_MM2 = 3.0
DIRECTIONAL_SATIN_ENABLED = True
TATAMI_PULL_MIN_MM = 0.20
TATAMI_PULL_MAX_MM = 0.30
SATIN_MIN_WIDTH_MM = 1.1
SATIN_MAX_WIDTH_MM = 6.0
RASTER_AUTO_SATIN_MAX_WIDTH_MM = 3.2
TATAMI_CLOSE_HOLE_AREA_MM2 = 4.0
TATAMI_CLOSE_HOLE_WIDTH_MM = 1.8


def _lookup_thread_by_code(thread_code: str | None) -> dict[str, Any] | None:
    """Lookup an official Janome/Elna thread dict by catalog code without circular imports."""
    if not thread_code:
        return None
    code_str = str(thread_code).strip()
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
    return None


def _is_thin_outline_web(poly: Polygon, stroke_w: float) -> bool:
    """Return True for fine ink outline webs of any total area (excluding compact round dots/pearls)."""
    if poly.length <= 0.0 or poly.area <= 0.0:
        return False
    isoperimetric = (poly.length * poly.length) / (4.0 * math.pi * poly.area)
    if len(poly.interiors) == 0 and isoperimetric < 2.6:
        return False
    avg_thickness = (2.0 * poly.area) / poly.length
    if stroke_w < 1.35 and avg_thickness <= 0.85:
        return True
    if avg_thickness <= 0.48 and stroke_w <= 2.40 and (len(poly.interiors) >= 4 or poly.area >= 30.0):
        eroded = poly.buffer(-0.68, quad_segs=3)
        if eroded.is_empty or (eroded.area / poly.area) <= 0.02:
            return True
    return False


def _dist(p1: tuple[float, float], p2: tuple[float, float]) -> float:
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])


def _flatten_polys(geom: Any) -> list[Polygon]:
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom] if geom.area > 0 else []
    if isinstance(geom, MultiPolygon) or hasattr(geom, "geoms"):
        res: list[Polygon] = []
        for g in geom.geoms:
            res.extend(_flatten_polys(g))
        return res
    return []


def _extract_lines(geom: Any) -> list[LineString]:
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, LineString):
        return [geom] if geom.length > 0 else []
    if isinstance(geom, MultiLineString) or hasattr(geom, "geoms"):
        out: list[LineString] = []
        for g in geom.geoms:
            out.extend(_extract_lines(g))
        return out
    return []


def _apply_pull_compensation(poly: Polygon, pull_comp_mm: float, angle_deg: float) -> list[Polygon]:
    """Expand polygon along the stitch direction (angle_deg) to counter fabric pull-in."""
    if pull_comp_mm <= 0.01:
        return [poly]

    half = pull_comp_mm * 0.5
    rot = rotate(poly, -angle_deg, origin=(0.0, 0.0))
    shifted = unary_union(
        [
            translate(rot, xoff=-half),
            rot,
            translate(rot, xoff=half),
        ]
    )
    if not shifted.is_valid:
        shifted = make_valid(shifted)
    restored = rotate(shifted, angle_deg, origin=(0.0, 0.0))
    if not restored.is_valid:
        restored = make_valid(restored)
    return [p for p in _flatten_polys(restored) if p.area >= 0.30]


def _resample_ring(coords: list[tuple[float, float]], step_mm: float, closed: bool = True) -> list[tuple[float, float]]:
    """Resample a polyline/ring uniformly at approximately `step_mm` spacing."""
    if len(coords) < 2:
        return coords
    line = LineString(coords)
    total_len = line.length
    if total_len < MIN_STITCH_MM:
        return []

    n_segs = max(2 if closed else 1, int(round(total_len / max(MIN_STITCH_MM, step_mm))))
    pts: list[tuple[float, float]] = []
    for i in range(n_segs):
        d = (i / n_segs) * total_len
        p = line.interpolate(d)
        pts.append((float(p.x), float(p.y)))
    if closed:
        pts.append(pts[0])
    else:
        end_pt = line.interpolate(total_len)
        pts.append((float(end_pt.x), float(end_pt.y)))
    return pts


def _subdivide_segment(
    x0: float,
    x1: float,
    y: float,
    stitch_length_mm: float,
    row_idx: int,
    reverse: bool,
    satin_mode: bool = False,
) -> list[tuple[float, float]]:
    """Subdivide a horizontal scanline segment (single cross-stitch in satin_mode <= 6 mm, or 33% stagger in tatami)."""
    seg_len = x1 - x0
    if seg_len < MIN_STITCH_MM:
        return []

    if satin_mode:
        satin_span_limit = 6.80
        if seg_len <= satin_span_limit:
            pts = [(x0, y), (x1, y)]
            return list(reversed(pts)) if reverse else pts
        # Subdivide rare ultra-wide crossings (> 6.8 mm) safely inside machine limits
        n_parts = int(math.ceil(seg_len / satin_span_limit))
        pts = [(x0 + (seg_len * k / n_parts), y) for k in range(n_parts + 1)]
        return list(reversed(pts)) if reverse else pts

    if seg_len <= stitch_length_mm:
        pts = [(x0, y), (x1, y)]
        return list(reversed(pts)) if reverse else pts

    # Wilcom-style non-grid 5-row partition stagger eliminates brick/checkerboard bands
    offset = ((row_idx * 2) % 5) * (stitch_length_mm / 5.0)
    xs = [x0]
    cur = x0 + offset
    # Keep first interior needle drop at least 0.45 mm from x0
    while cur < x0 + 0.45:
        cur += stitch_length_mm
    while cur <= x1 - 0.45:
        xs.append(cur)
        cur += stitch_length_mm
    xs.append(x1)

    pts = [(x, y) for x in xs]
    return list(reversed(pts)) if reverse else pts


def _chain_scanline_rows(
    rows_segments: list[list[tuple[float, float, float]]],
    poly_travel_guard: Any,
    density_mm: float,
    stitch_length_mm: float,
    angle_deg: float,
    satin_mode: bool = False,
) -> list[list[tuple[float, float]]]:
    """Chain scanline segments row-by-row into continuous boustrophedon branches and rotate back."""
    active_branches: list[dict[str, Any]] = []
    finished_branches: list[list[tuple[float, float]]] = []
    max_step = max(2.2, density_mm * 6.5)
    prep_guard = prep(poly_travel_guard)

    for row_idx, segs in enumerate(rows_segments):
        used_seg = [False] * len(segs)
        next_active: list[dict[str, Any]] = []

        for br in active_branches:
            last_pt = br["points"][-1]
            prev_x0, prev_x1 = br["last_span"]
            best_idx = -1
            best_cost = float("inf")
            best_pts: list[tuple[float, float]] = []

            for s_idx, (sx0, sx1, sy) in enumerate(segs):
                if used_seg[s_idx]:
                    continue
                overlap = min(prev_x1, sx1) - max(prev_x0, sx0)
                if overlap < -1.5:
                    continue

                next_rev = not br["reverse"]
                cand_pts = _subdivide_segment(
                    sx0, sx1, sy, stitch_length_mm, row_idx, next_rev, satin_mode=satin_mode
                )
                if not cand_pts:
                    continue

                travel_line = LineString([last_pt, cand_pts[0]])
                travel_len = travel_line.length
                if travel_len <= max_step and prep_guard.covers(travel_line):
                    if travel_len < best_cost:
                        best_cost = travel_len
                        best_idx = s_idx
                        best_pts = (
                            cand_pts[1:]
                            if (satin_mode and len(cand_pts) >= 2 and travel_len <= 1.2)
                            else cand_pts
                        )

            if best_idx != -1:
                used_seg[best_idx] = True
                br["points"].extend(best_pts)
                br["reverse"] = not br["reverse"]
                sx0, sx1, _ = segs[best_idx]
                br["last_span"] = (sx0, sx1)
                next_active.append(br)
            else:
                if len(br["points"]) >= 2:
                    finished_branches.append(br["points"])

        for s_idx, (sx0, sx1, sy) in enumerate(segs):
            if used_seg[s_idx]:
                continue
            rev = (row_idx % 2) == 1
            pts = _subdivide_segment(
                sx0, sx1, sy, stitch_length_mm, row_idx, rev, satin_mode=satin_mode
            )
            if len(pts) >= 2:
                next_active.append(
                    {
                        "points": pts,
                        "reverse": rev,
                        "last_span": (sx0, sx1),
                    }
                )

        active_branches = next_active

    for br in active_branches:
        if len(br["points"]) >= 2:
            finished_branches.append(br["points"])

    rad = math.radians(angle_deg)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)

    world_branches: list[list[tuple[float, float]]] = []
    for br_pts in finished_branches:
        rot_back = [
            (x * cos_a - y * sin_a, x * sin_a + y * cos_a)
            for (x, y) in br_pts
        ]
        world_branches.append(rot_back)

    return world_branches


def _generate_scanline_branches(
    poly: Polygon,
    density_mm: float,
    stitch_length_mm: float,
    angle_deg: float,
    satin_mode: bool = False,
) -> list[list[tuple[float, float]]]:
    """Generate hole-safe scanline fill branches (Tatami 33% stagger or Satin cross-stroke)."""
    # Honor true configured spacing (Wilcom #40 standard: ~0.40 mm Tatami; satin passes alternating pitch)
    row_step = max(0.12, float(density_mm))
    rot_poly = rotate(poly, -angle_deg, origin=(0.0, 0.0))
    if not rot_poly.is_valid:
        rot_poly = make_valid(rot_poly)

    poly_travel_guard = rot_poly.buffer(max(0.35, row_step * 0.85), quad_segs=4)
    minx, miny, maxx, maxy = rot_poly.bounds
    if maxy - miny < MIN_STITCH_MM or maxx - minx < MIN_STITCH_MM:
        return []

    y_vals: list[float] = []
    y = miny + row_step * 0.5
    while y <= maxy - row_step * 0.15:
        y_vals.append(y)
        y += row_step
    if not y_vals:
        y_vals = [(miny + maxy) * 0.5]

    rows_segments: list[list[tuple[float, float, float]]] = []
    for y_val in y_vals:
        scan = LineString([(minx - 1.0, y_val), (maxx + 1.0, y_val)])
        inter = rot_poly.intersection(scan)
        lines = _extract_lines(inter)
        segs: list[tuple[float, float, float]] = []
        for ln in lines:
            c0, c1 = ln.coords[0], ln.coords[-1]
            sx0, sx1 = min(float(c0[0]), float(c1[0])), max(float(c0[0]), float(c1[0]))
            if sx1 - sx0 >= MIN_STITCH_MM:
                segs.append((sx0, sx1, y_val))
        segs.sort(key=lambda s: s[0])
        rows_segments.append(segs)

    return _chain_scanline_rows(
        rows_segments,
        poly_travel_guard=poly_travel_guard,
        density_mm=row_step,
        stitch_length_mm=stitch_length_mm,
        angle_deg=angle_deg,
        satin_mode=satin_mode,
    )


def _generate_underlay_blocks(
    poly: Polygon,
    angle_deg: float,
) -> list[list[tuple[float, float]]]:
    """Generate tight edge-run underlay (-0.35 mm inset) and perpendicular bed for high coverage."""
    blocks: list[list[tuple[float, float]]] = []
    inset_geom = poly.buffer(-0.35, join_style=2)
    if inset_geom.is_empty:
        inset_geom = poly.buffer(-0.20, join_style=2)
    if not inset_geom.is_valid:
        inset_geom = make_valid(inset_geom)

    inset_polys = [p for p in _flatten_polys(inset_geom) if p.area >= 0.8]
    if not inset_polys:
        return blocks

    # 1. Edge run along inset exterior and interior holes
    for ip in inset_polys:
        ext_pts = _resample_ring(list(ip.exterior.coords), step_mm=2.0, closed=True)
        if len(ext_pts) >= 3:
            blocks.append(ext_pts)
        for hole in ip.interiors:
            if LineString(hole.coords).length >= 4.0:
                hole_pts = _resample_ring(list(hole.coords), step_mm=2.0, closed=True)
                if len(hole_pts) >= 3:
                    blocks.append(hole_pts)

    # 2. Perpendicular tatami underlay bed on regions >= 6.0 mm^2 (1.6 mm pitch for solid opaque dark-fabric coverage)
    if poly.area >= 6.0:
        perp_angle = (angle_deg + 90.0) % 180.0
        for ip in inset_polys:
            if ip.area >= 3.0:
                perp_branches = _generate_scanline_branches(
                    ip,
                    density_mm=1.6,
                    stitch_length_mm=3.6,
                    angle_deg=perp_angle,
                )
                blocks.extend(perp_branches)

    return blocks


def _generate_satin_ring(
    coords: list[tuple[float, float]],
    satin_width_mm: float,
    density_mm: float,
) -> list[tuple[float, float]]:
    """Generate safe-width Satin (Plumetis) stitches along a closed ring."""
    width = max(SATIN_MIN_WIDTH_MM, min(SATIN_MAX_WIDTH_MM, float(satin_width_mm)))
    half_w = width * 0.5

    ring = LineString(coords)
    total_len = ring.length
    if total_len < 2.0:
        return []

    step = max(0.32, min(0.65, density_mm * 0.85))
    n_samples = max(6, int(round(total_len / step)))
    ds = total_len / n_samples

    centers: list[tuple[float, float]] = []
    for i in range(n_samples + 1):
        p = ring.interpolate((i * ds) % total_len)
        centers.append((float(p.x), float(p.y)))

    # Smooth normals at each sample point using central difference along the ring
    normals: list[tuple[float, float]] = []
    for i in range(n_samples + 1):
        p_prev = centers[(i - 1) % n_samples]
        p_next = centers[(i + 1) % n_samples]
        tx = p_next[0] - p_prev[0]
        ty = p_next[1] - p_prev[1]
        norm = math.hypot(tx, ty)
        if norm < 1e-6:
            normals.append((0.0, 1.0))
        else:
            normals.append((-ty / norm, tx / norm))

    # Emit alternating rail zig-zag: left at i, right at midpoint i+0.5
    stitches: list[tuple[float, float]] = []
    for i in range(n_samples):
        cx, cy = centers[i]
        nx, ny = normals[i]
        stitches.append((cx + nx * half_w, cy + ny * half_w))

        # Midpoint sample for symmetric zig-zag
        mid_d = ((i + 0.5) * ds) % total_len
        pm = ring.interpolate(mid_d)
        nx2 = (normals[i][0] + normals[(i + 1) % n_samples][0]) * 0.5
        ny2 = (normals[i][1] + normals[(i + 1) % n_samples][1]) * 0.5
        nlen = math.hypot(nx2, ny2)
        if nlen > 1e-6:
            nx2, ny2 = nx2 / nlen, ny2 / nlen
        else:
            nx2, ny2 = nx, ny
        stitches.append((float(pm.x) - nx2 * half_w, float(pm.y) - ny2 * half_w))

    # Close satin loop cleanly
    if stitches:
        stitches.append(stitches[0])
    return stitches


def _generate_triple_run_ring(coords: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Generate a locking triple-run contour stitch sequence along a ring."""
    pts = _resample_ring(coords, step_mm=2.2, closed=True)
    if len(pts) < 3:
        return []
    out: list[tuple[float, float]] = [pts[0]]
    for i in range(len(pts) - 1):
        p0 = pts[i]
        p1 = pts[i + 1]
        out.append(p1)
        out.append(p0)
        out.append(p1)
    return out


def _generate_contour_blocks(
    poly: Polygon,
    contour_type: str,
    satin_width_mm: float,
    density_mm: float,
) -> list[list[tuple[float, float]]]:
    """Generate contour blocks (Satin or Triple Run) for exterior and large hole rings."""
    blocks: list[list[tuple[float, float]]] = []
    rings: list[list[tuple[float, float]]] = [list(poly.exterior.coords)]
    for hole in poly.interiors:
        if LineString(hole.coords).length >= 5.0:
            rings.append(list(hole.coords))

    for ring_coords in rings:
        if contour_type == "satin":
            pts = _generate_satin_ring(ring_coords, satin_width_mm=satin_width_mm, density_mm=density_mm)
        else:
            pts = _generate_triple_run_ring(ring_coords)
        if len(pts) >= 3:
            blocks.append(pts)
    return blocks


def _estimate_stroke_width_mm(poly: Polygon, cache: dict[Any, float] | None = None) -> float:
    """Estimate maximum local stroke width (2 * inscribed radius) in mm via topology-safe binary search."""
    if poly.is_empty or poly.area <= 0:
        return 0.0
    minx, miny, maxx, maxy = poly.bounds
    key = (
        round(poly.area, 3),
        round(poly.length, 3),
        len(poly.interiors),
        round(minx, 2),
        round(miny, 2),
        round(maxx, 2),
        round(maxy, 2),
    )
    if cache is not None:
        cached = cache.get(key)
        if cached is not None:
            return cached
    max_possible = min(4.0, max(0.1, min(maxx - minx, maxy - miny) * 0.5))
    # Never use preserve_topology=False: self-intersections make negative buffer() return empty on complex shapes
    work = poly
    if len(poly.exterior.coords) > 260:
        simp = poly.simplify(0.08, preserve_topology=True)
        if not simp.is_empty and simp.is_valid:
            work = simp
    lo, hi = 0.0, max_possible
    for _ in range(7):
        mid = 0.5 * (lo + hi)
        if work.buffer(-mid, quad_segs=3, join_style=1).is_empty:
            hi = mid
        else:
            lo = mid
    width = 2.0 * lo
    if cache is not None:
        cache[key] = width
    return width


def _close_small_tatami_holes(poly: Polygon, width_cache: dict[Any, float] | None = None) -> Polygon:
    """Close only tiny interior pinholes (< 4.0 mm^2) in Tatami fills so motifs like lions/swords stay open."""
    if not poly.interiors:
        return poly
    kept_holes = []
    changed = False
    for hole in poly.interiors:
        h_poly = Polygon(hole)
        if h_poly.area >= TATAMI_CLOSE_HOLE_AREA_MM2:
            kept_holes.append(hole)
        else:
            changed = True
    if not changed:
        return poly
    rebuilt = Polygon(poly.exterior, kept_holes)
    if not rebuilt.is_valid:
        rebuilt = make_valid(rebuilt)
        polys = _flatten_polys(rebuilt)
        return max(polys, key=lambda p: p.area) if polys else poly
    return rebuilt


def _zhang_suen_thin(binary: np.ndarray) -> np.ndarray:
    """Vectorized 2-subiteration Zhang-Suen morphological thinning to 1-pixel centerline."""
    img = (binary > 0).astype(np.uint8)
    for _ in range(32):
        changed = False
        for step in (0, 1):
            p2 = img[:-2, 1:-1]
            p3 = img[:-2, 2:]
            p4 = img[1:-1, 2:]
            p5 = img[2:, 2:]
            p6 = img[2:, 1:-1]
            p7 = img[2:, :-2]
            p8 = img[1:-1, :-2]
            p9 = img[:-2, :-2]
            c = img[1:-1, 1:-1]
            n = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            a = (
                ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
                + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
                + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
                + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
                + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
                + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
                + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
            )
            if step == 0:
                m = (c == 1) & (n >= 2) & (n <= 6) & (a == 1) & ((p2 * p4 * p6) == 0) & ((p4 * p6 * p8) == 0)
            else:
                m = (c == 1) & (n >= 2) & (n <= 6) & (a == 1) & ((p2 * p4 * p8) == 0) & ((p2 * p6 * p8) == 0)
            if np.any(m):
                img[1:-1, 1:-1][m] = 0
                changed = True
        if not changed:
            break
    return img


def _extract_medial_axis_paths(
    poly: Polygon,
    step_mm: float = 1.6,
    triple_bean: bool = False,
) -> list[list[tuple[float, float]]]:
    """Extract centerline (medial axis) polylines via topology-preserving Zhang-Suen raster thinning."""
    minx, miny, maxx, maxy = poly.bounds
    span = max(1.0, maxx - minx, maxy - miny)
    px_per_mm = min(14.0, max(6.0, 900.0 / span))
    pad = 3
    w = int(math.ceil((maxx - minx) * px_per_mm)) + 2 * pad + 2
    h = int(math.ceil((maxy - miny) * px_per_mm)) + 2 * pad + 2
    mask = np.zeros((h, w), dtype=np.uint8)

    def _to_px(coords: Any) -> np.ndarray:
        arr = np.array(coords, dtype=np.float64)
        arr[:, 0] = (arr[:, 0] - minx) * px_per_mm + pad
        arr[:, 1] = (arr[:, 1] - miny) * px_per_mm + pad
        return np.round(arr).astype(np.int32)

    cv2.fillPoly(mask, [_to_px(poly.exterior.coords)], 1)
    for hole in poly.interiors:
        cv2.fillPoly(mask, [_to_px(hole.coords)], 0)

    sk = _zhang_suen_thin(mask)
    ys, xs = np.nonzero(sk)
    pts_set = set(zip(xs.tolist(), ys.tolist()))

    # Triangle-free skeleton graph: 4-neighbors always, diagonal only when neither shared 4-neighbor exists
    adj: dict[tuple[int, int], list[tuple[int, int]]] = {p: [] for p in pts_set}
    for x, y in pts_set:
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nb = (x + dx, y + dy)
            if nb in pts_set:
                adj[(x, y)].append(nb)
        for dx, dy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            nb = (x + dx, y + dy)
            if nb in pts_set and (x + dx, y) not in pts_set and (x, y + dy) not in pts_set:
                adj[(x, y)].append(nb)

    def _ek(a: tuple[int, int], b: tuple[int, int]) -> tuple[tuple[int, int], tuple[int, int]]:
        return (a, b) if a < b else (b, a)

    visited_edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    chains: list[list[tuple[int, int]]] = []

    nodes = [u for u, nbs in adj.items() if len(nbs) != 2]
    for u in nodes:
        for v in adj[u]:
            if _ek(u, v) in visited_edges:
                continue
            path_px = [u, v]
            visited_edges.add(_ek(u, v))
            prev_n, cur_n = u, v
            while len(adj[cur_n]) == 2:
                nxt_n = adj[cur_n][0] if adj[cur_n][1] == prev_n else adj[cur_n][1]
                if _ek(cur_n, nxt_n) in visited_edges:
                    break
                visited_edges.add(_ek(cur_n, nxt_n))
                path_px.append(nxt_n)
                prev_n, cur_n = cur_n, nxt_n
            chains.append(path_px)

    # Closed loops consisting purely of degree-2 pixels
    for u, nbs in adj.items():
        if len(nbs) != 2:
            continue
        for v in nbs:
            if _ek(u, v) in visited_edges:
                continue
            path_px = [u, v]
            visited_edges.add(_ek(u, v))
            prev_n, cur_n = u, v
            while cur_n != u and len(adj[cur_n]) == 2:
                nxt_n = adj[cur_n][0] if adj[cur_n][1] == prev_n else adj[cur_n][1]
                if _ek(cur_n, nxt_n) in visited_edges:
                    break
                visited_edges.add(_ek(cur_n, nxt_n))
                path_px.append(nxt_n)
                prev_n, cur_n = cur_n, nxt_n
            chains.append(path_px)

    def _to_bean(pts_seq: list[tuple[float, float]]) -> list[tuple[float, float]]:
        if not triple_bean or len(pts_seq) < 2:
            return list(pts_seq)
        out_b: list[tuple[float, float]] = [pts_seq[0]]
        for idx_b in range(len(pts_seq) - 1):
            p_a = pts_seq[idx_b]
            p_b = pts_seq[idx_b + 1]
            out_b.extend((p_b, p_a, p_b))
        return out_b

    raw_items: list[tuple[list[tuple[float, float]], tuple[int, int], tuple[int, int]]] = []
    for ch in chains:
        if len(ch) < 2:
            continue
        mm_pts = [(minx + (x - pad) / px_per_mm, miny + (y - pad) / px_per_mm) for x, y in ch]
        ln = LineString(mm_pts)
        d0, d1 = len(adj[ch[0]]), len(adj[ch[-1]])
        # Prune ONLY short degree-1 junction spurs (preserve T/A/E crossbars on small letters < 8 mm^2)
        spur_limit = 0.30 if poly.area < 8.0 else 0.75
        if ((d0 == 1 and d1 >= 3) or (d1 == 1 and d0 >= 3)) and ln.length < spur_limit:
            continue
        if ln.length < 0.35:
            continue
        is_closed = (ch[0] == ch[-1]) and len(ch) >= 4
        is_micro = poly.area < 8.0
        simp_tol = 0.03 if is_micro else 0.06
        ln_s = ln.simplify(simp_tol, preserve_topology=False)
        if ln_s.is_empty or len(ln_s.coords) < 2:
            ln_s = ln
        sampled = _resample_ring(list(ln_s.coords), step_mm=step_mm, closed=is_closed)
        if is_micro and len(sampled) >= 4:
            if is_closed:
                core = sampled[:-1]
                for _ in range(2):
                    n_c = len(core)
                    core = [
                        (
                            0.25 * core[(i - 1) % n_c][0] + 0.50 * core[i][0] + 0.25 * core[(i + 1) % n_c][0],
                            0.25 * core[(i - 1) % n_c][1] + 0.50 * core[i][1] + 0.25 * core[(i + 1) % n_c][1],
                        )
                        for i in range(n_c)
                    ]
                sampled = core + [core[0]]
            else:
                for _ in range(2):
                    sampled = (
                        [sampled[0]]
                        + [
                            (
                                0.25 * sampled[i - 1][0] + 0.50 * sampled[i][0] + 0.25 * sampled[i + 1][0],
                                0.25 * sampled[i - 1][1] + 0.50 * sampled[i][1] + 0.25 * sampled[i + 1][1],
                            )
                            for i in range(1, len(sampled) - 1)
                        ]
                        + [sampled[-1]]
                    )
        if len(sampled) >= 2:
            raw_items.append((sampled, ch[0], ch[-1]))

    paths: list[list[tuple[float, float]]] = []
    if raw_items:
        raw_items.sort(key=lambda item: -LineString(item[0]).length)
        p0, _s_px0, e_px0 = raw_items.pop(0)
        chained: list[list[tuple[float, float]]] = [_to_bean(p0)]
        cur_end = p0[-1]
        cur_px = e_px0
        max_bfs_steps = int(14.0 * px_per_mm)
        travel_step = max(1.6, step_mm)

        while raw_items:
            best_idx = -1
            best_dist = float("inf")
            best_rev = False
            for idx, (cand, _cs, _ce) in enumerate(raw_items):
                d_start = _dist(cur_end, cand[0])
                d_end = _dist(cur_end, cand[-1])
                if d_start < best_dist:
                    best_dist, best_idx, best_rev = d_start, idx, False
                if d_end < best_dist:
                    best_dist, best_idx, best_rev = d_end, idx, True

            if best_dist <= 0.40:
                pts_n, s_px, e_px = raw_items.pop(best_idx)
                if best_rev:
                    pts_n = list(reversed(pts_n))
                    s_px, e_px = e_px, s_px
                bean_n = _to_bean(pts_n)
                chained[-1].extend(bean_n[1:] if best_dist < 0.05 else bean_n)
                cur_end = pts_n[-1]
                cur_px = e_px
                continue

            # Bounded BFS along the skeleton graph to walk invisibly (1x run) inside the outline web
            found_target: tuple[int, bool, list[tuple[int, int]]] | None = None
            if cur_px in adj:
                target_map: dict[tuple[int, int], tuple[int, bool]] = {}
                for idx, (_cand, cs, ce) in enumerate(raw_items):
                    target_map.setdefault(cs, (idx, False))
                    target_map.setdefault(ce, (idx, True))
                q: deque[tuple[tuple[int, int], int]] = deque([(cur_px, 0)])
                parent: dict[tuple[int, int], tuple[int, int] | None] = {cur_px: None}
                while q:
                    node, dist_px = q.popleft()
                    if dist_px > 0 and node in target_map:
                        t_idx, t_rev = target_map[node]
                        walk_px: list[tuple[int, int]] = []
                        cur_back: tuple[int, int] | None = node
                        while cur_back is not None:
                            walk_px.append(cur_back)
                            cur_back = parent[cur_back]
                        walk_px.reverse()
                        found_target = (t_idx, t_rev, walk_px)
                        break
                    if dist_px >= max_bfs_steps:
                        continue
                    for nb in adj[node]:
                        if nb not in parent:
                            parent[nb] = node
                            q.append((nb, dist_px + 1))

            if found_target is not None:
                t_idx, t_rev, walk_px = found_target
                pts_n, s_px, e_px = raw_items.pop(t_idx)
                if t_rev:
                    pts_n = list(reversed(pts_n))
                    s_px, e_px = e_px, s_px
                if len(walk_px) >= 2:
                    walk_mm = [(minx + (x - pad) / px_per_mm, miny + (y - pad) / px_per_mm) for x, y in walk_px]
                    w_ln = LineString(walk_mm).simplify(0.15, preserve_topology=False)
                    if not w_ln.is_empty and len(w_ln.coords) >= 2:
                        travel_mm = _resample_ring(list(w_ln.coords), step_mm=travel_step, closed=False)
                        if len(travel_mm) >= 2:
                            chained[-1].extend(travel_mm[1:])
                bean_n = _to_bean(pts_n)
                chained[-1].extend(bean_n[1:])
                cur_end = pts_n[-1]
                cur_px = e_px
            else:
                # Disconnected island: start a separate block (no cross-gap bridging)
                pts_n, s_px, e_px = raw_items.pop(best_idx)
                if best_rev:
                    pts_n = list(reversed(pts_n))
                    s_px, e_px = e_px, s_px
                chained.append(_to_bean(pts_n))
                cur_end = pts_n[-1]
                cur_px = e_px
        paths = chained

    if not paths:
        # Restrict midline fallback strictly to tiny solid bar strokes (never hollow rings or curved arcs)
        rect = poly.minimum_rotated_rectangle
        if len(poly.interiors) == 0 and poly.area <= 4.0 and (poly.area / max(1e-6, rect.area)) >= 0.45:
            coords = list(rect.exterior.coords)
            if len(coords) >= 4:
                p0, p1, p2, p3 = coords[0], coords[1], coords[2], coords[3]
                if _dist(p0, p1) >= _dist(p1, p2):
                    a = ((p0[0] + p3[0]) * 0.5, (p0[1] + p3[1]) * 0.5)
                    b = ((p1[0] + p2[0]) * 0.5, (p1[1] + p2[1]) * 0.5)
                else:
                    a = ((p0[0] + p1[0]) * 0.5, (p0[1] + p1[1]) * 0.5)
                    b = ((p2[0] + p3[0]) * 0.5, (p2[1] + p3[1]) * 0.5)
                if _dist(a, b) >= 0.3:
                    fb = _resample_ring([a, b], step_mm=step_mm, closed=False)
                    if len(fb) >= 2:
                        paths.append(_to_bean(fb))
    return paths


def _generate_single_run_blocks(poly: Polygon, stitch_length_mm: float = 2.0) -> list[list[tuple[float, float]]]:
    """Generate clean single-pass running stitches along the medial axis for delicate ink outline webs."""
    if poly.area < 6.0 and poly.length < 22.0:
        step = 0.55
    else:
        step = min(1.15, max(0.80, stitch_length_mm * 0.30))
    paths = _extract_medial_axis_paths(poly, step_mm=step)
    return [p for p in paths if len(p) >= 2]


def _generate_triple_run_blocks(poly: Polygon, stitch_length_mm: float = 2.2) -> list[list[tuple[float, float]]]:
    """Generate true segment-by-segment Bean Stitch (Triple Run) along the medial axis with hidden skeleton travel."""
    step = min(1.40, max(0.95, stitch_length_mm * 0.36))
    return [p for p in _extract_medial_axis_paths(poly, step_mm=step, triple_bean=True) if len(p) >= 2]


def _generate_center_run_underlay(poly: Polygon) -> list[list[tuple[float, float]]]:
    """Single center-run underlay along the medial axis for narrow satin strokes (< 1.8 mm)."""
    return _extract_medial_axis_paths(poly, step_mm=1.8)


def _is_plumetis_polygon(poly: Polygon, is_text_source: bool = False) -> bool:
    """Detect whether a polygon should use Plumetis (thin borders/letters <= 3.3-4.5 mm) or Tatami."""
    if poly.area <= 0 or poly.length <= 0:
        return False
    # Satin only when the stroke is never wider than SATIN_MAX_WIDTH_MM (6 mm): a 3 mm erosion must vanish
    # (small residual cores are tolerated at stroke junctions: crossbars, apexes, hubs).
    eroded = poly.buffer(-SATIN_MAX_WIDTH_MM * 0.5, join_style=1)
    if eroded.is_empty:
        return True
    if is_text_source:
        return eroded.area < 8.0 and (eroded.area / poly.area) < 0.12
    return eroded.area < 6.0 and (eroded.area / poly.area) < 0.06


def _dominant_plumetis_angle(poly: Polygon) -> float:
    """Compute stitch angle: horizontal (0 deg) for upright multi-stroke letters, orthogonal only for narrow oblique bars."""
    rect = poly.minimum_rotated_rectangle
    coords = list(rect.exterior.coords)
    if len(coords) < 4:
        return 0.0
    p0, p1, p2 = coords[0], coords[1], coords[2]
    d1 = _dist(p0, p1)
    d2 = _dist(p1, p2)
    d_max, d_min = max(d1, d2), min(d1, d2)
    if d_min <= 4.5 and d_max >= 2.8 * max(d_min, 0.1):
        dx, dy = (p1[0] - p0[0], p1[1] - p0[1]) if d1 >= d2 else (p2[0] - p1[0], p2[1] - p1[1])
        ang = (math.degrees(math.atan2(dy, dx)) + 90.0) % 180.0
        if min(abs(ang - 0.0), abs(ang - 180.0)) <= 18.0:
            return 0.0
        if abs(ang - 90.0) <= 18.0:
            return 90.0
        return ang
    return 0.0


def _resample_underlay_ring_adaptive(coords: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Resample an underlay ring tightly (~1.15 mm) on curves while merging straight collinear steps up to 2.4 mm."""
    raw = _resample_ring(coords, step_mm=1.15, closed=True)
    if len(raw) < 4:
        return raw
    out: list[tuple[float, float]] = [raw[0]]
    for k in range(1, len(raw) - 1):
        p_prev = out[-1]
        p_cur = raw[k]
        p_nxt = raw[k + 1]
        d1 = _dist(p_prev, p_cur)
        d2 = _dist(p_cur, p_nxt)
        d_tot = _dist(p_prev, p_nxt)
        if d1 > 1e-6 and d2 > 1e-6 and d_tot <= 2.4:
            u1x, u1y = (p_cur[0] - p_prev[0]) / d1, (p_cur[1] - p_prev[1]) / d1
            u2x, u2y = (p_nxt[0] - p_cur[0]) / d2, (p_nxt[1] - p_cur[1]) / d2
            if (u1x * u2x + u1y * u2y) > 0.985:  # < ~10 deg bend -> straight segment
                continue
        out.append(p_cur)
    out.append(raw[-1])
    return out


def _generate_plumetis_underlay(poly: Polygon) -> list[list[tuple[float, float]]]:
    """Generate dual foundation inset rings inside Plumetis shapes for loft and dense coverage."""
    blocks: list[list[tuple[float, float]]] = []
    for inset_d in (-0.32, -0.65):
        inset = poly.buffer(inset_d, join_style=2)
        if inset.is_empty and inset_d == -0.32:
            inset = poly.buffer(-0.18, join_style=2)
        if inset.is_empty:
            continue
        if not inset.is_valid:
            inset = make_valid(inset)
        for ip in _flatten_polys(inset):
            if ip.area < 0.25:
                continue
            pts = _resample_underlay_ring_adaptive(list(ip.exterior.coords))
            if len(pts) >= 3:
                blocks.append(pts)
            for hole in ip.interiors:
                if LineString(hole.coords).length >= 4.0:
                    h_pts = _resample_underlay_ring_adaptive(list(hole.coords))
                    if len(h_pts) >= 3:
                        blocks.append(h_pts)
    return blocks


def _is_true_concentric_ring(poly: Polygon) -> bool:
    """Return True only for hollow uniform rings/frames (e.g., O, circle/shield frames), not quadrants with motifs."""
    if len(poly.interiors) != 1:
        return False
    if not poly.buffer(-2.6, join_style=2).is_empty:
        return False
    ext_poly = Polygon(poly.exterior)
    hole_poly = Polygon(poly.interiors[0])
    if ext_poly.area <= 0 or hole_poly.area <= 0:
        return False
    if (hole_poly.area / ext_poly.area) < 0.42:
        return False
    hole_hull_area = hole_poly.convex_hull.area
    if hole_hull_area <= 0.0 or (hole_poly.area / hole_hull_area) < 0.88:
        return False
    hc = hole_poly.centroid
    if not hole_poly.contains(hc):
        return False
    minx, miny, maxx, maxy = poly.bounds
    span = max(maxx - minx, maxy - miny, 1.0)
    if ext_poly.centroid.distance(hc) > 0.16 * span:
        return False
    ext_ring = LineString(poly.exterior.coords)
    int_ring = LineString(poly.interiors[0].coords)
    if ext_ring.length / max(0.1, int_ring.length) > 1.85:
        return False
    # Verify star-convexity from the hole centroid (rejects hollow outline-font tubes like r, g, L, h, t, k)
    cx_h, cy_h = float(hc.x), float(hc.y)
    for m in range(16):
        ang = 2.0 * math.pi * (m / 16.0)
        ray = LineString([(cx_h, cy_h), (cx_h + span * 2.0 * math.cos(ang), cy_h + span * 2.0 * math.sin(ang))])
        ie = ext_ring.intersection(ray)
        ii = int_ring.intersection(ray)
        if not (isinstance(ie, Point) and isinstance(ii, Point)):
            return False
    guard = prep(poly.buffer(0.25, quad_segs=4))
    dists: list[float] = []
    n_samples = 48
    for i in range(n_samples):
        p_ext = ext_ring.interpolate((i / n_samples) * ext_ring.length)
        p_int = int_ring.interpolate(int_ring.project(p_ext))
        d = p_ext.distance(p_int)
        if d > 5.4 or not guard.covers(LineString([p_ext, p_int])):
            return False
        dists.append(d)
    dists.sort()
    med = dists[len(dists) // 2]
    return dists[-1] <= max(med * 1.45, med + 1.2) and dists[0] >= med * 0.45


def _orient_ring_ccw_from_angle0(
    coords: list[tuple[float, float]],
    cx: float,
    cy: float,
) -> LineString:
    """Orient a closed ring CCW and shift its parameter origin to the +X ray from (cx, cy)."""
    pts = list(coords)
    if len(pts) > 1 and pts[0] == pts[-1]:
        pts = pts[:-1]
    area2 = sum(
        pts[i][0] * pts[(i + 1) % len(pts)][1] - pts[(i + 1) % len(pts)][0] * pts[i][1]
        for i in range(len(pts))
    )
    if area2 < 0:
        pts.reverse()
    ring = LineString(pts + [pts[0]])
    ray = LineString([(cx, cy), (cx + 500.0, cy)])
    inter = ring.intersection(ray)
    s0 = 0.0
    if not inter.is_empty:
        pt0 = inter.geoms[0] if hasattr(inter, "geoms") else inter
        s0 = ring.project(pt0)
    total = ring.length
    n_v = max(128, int(round(total / 0.15)))
    rolled = [ring.interpolate((s0 + (k / n_v) * total) % total) for k in range(n_v)]
    rc = [(float(p.x), float(p.y)) for p in rolled]
    rc.append(rc[0])
    return LineString(rc)


def _generate_radial_ring_plumetis(
    poly: Polygon,
    density_mm: float,
    pull_comp_mm: float,
) -> list[list[tuple[float, float]]]:
    """Generate uniform 360-degree radial Plumetis via 16-sector ray-synchronized arc-length mapping."""
    hole_poly = Polygon(poly.interiors[0])
    cx, cy = float(hole_poly.centroid.x), float(hole_poly.centroid.y)
    ext_ring = _orient_ring_ccw_from_angle0(list(poly.exterior.coords), cx, cy)
    int_ring = _orient_ring_ccw_from_angle0(list(poly.interiors[0].coords), cx, cy)
    ext_len = ext_ring.length
    int_len = int_ring.length
    if ext_len < 2.0 or int_len < 1.0:
        return []

    n_sectors = 16
    ext_marks = [0.0]
    int_marks = [0.0]
    ok_sectors = True
    for m in range(1, n_sectors):
        ang = 2.0 * math.pi * (m / n_sectors)
        ray = LineString([(cx, cy), (cx + 500.0 * math.cos(ang), cy + 500.0 * math.sin(ang))])
        ie = ext_ring.intersection(ray)
        ii = int_ring.intersection(ray)
        if ie.is_empty or ii.is_empty:
            ok_sectors = False
            break
        pe = ie.geoms[0] if hasattr(ie, "geoms") else ie
        pi = ii.geoms[0] if hasattr(ii, "geoms") else ii
        ext_marks.append(ext_ring.project(pe))
        int_marks.append(int_ring.project(pi))
    ext_marks.append(ext_len)
    int_marks.append(int_len)
    if (
        not ok_sectors
        or not all(ext_marks[i] < ext_marks[i + 1] for i in range(n_sectors))
        or not all(int_marks[i] < int_marks[i + 1] for i in range(n_sectors))
    ):
        ext_marks = [ext_len * (m / n_sectors) for m in range(n_sectors + 1)]
        int_marks = [int_len * (m / n_sectors) for m in range(n_sectors + 1)]

    same_rail_step = max(0.28, min(0.55, density_mm * 1.9))
    n_steps = max(24, int(round(ext_len / same_rail_step)))
    ds = ext_len / n_steps
    half_pull = pull_comp_mm * 0.5

    def _map_ext_to_int(s_e: float) -> float:
        s_clamped = s_e % ext_len
        sec = 0
        for m in range(n_sectors):
            if ext_marks[m] <= s_clamped <= ext_marks[m + 1]:
                sec = m
                break
        span_e = max(1e-6, ext_marks[sec + 1] - ext_marks[sec])
        t = (s_clamped - ext_marks[sec]) / span_e
        return (int_marks[sec] + t * (int_marks[sec + 1] - int_marks[sec])) % int_len

    stitches: list[tuple[float, float]] = []
    for i in range(n_steps):
        s0 = i * ds
        s_mid = (i + 0.5) * ds
        p_ext_obj = ext_ring.interpolate(s0 % ext_len)
        p_int_obj = int_ring.interpolate(_map_ext_to_int(s_mid))

        px, py = float(p_ext_obj.x), float(p_ext_obj.y)
        ix, iy = float(p_int_obj.x), float(p_int_obj.y)
        dx, dy = px - ix, py - iy
        chord = math.hypot(dx, dy)
        if chord < MIN_STITCH_MM:
            continue
        ux, uy = dx / chord, dy / chord
        if chord > SATIN_MAX_WIDTH_MM:
            midx, midy = (px + ix) * 0.5, (py + iy) * 0.5
            half_c = SATIN_MAX_WIDTH_MM * 0.5
            p_out = (midx + ux * half_c, midy + uy * half_c)
            p_in = (midx - ux * half_c, midy - uy * half_c)
        else:
            p_out = (px + ux * half_pull, py + uy * half_pull)
            p_in = (ix - ux * half_pull, iy - uy * half_pull)

        stitches.append(p_out)
        stitches.append(p_in)

    if len(stitches) >= 4:
        stitches.append(stitches[0])
        return [stitches]
    return []


def _measure_perp_chord(
    rot_poly: Any,
    xm: float,
    y_val: float,
    miny: float,
    maxy: float,
) -> float:
    """Measure vertical chord thickness of rot_poly through (xm, y_val) for scale-independent axis choice."""
    vscan = LineString([(xm, miny - 1.0), (xm, maxy + 1.0)])
    inter = rot_poly.intersection(vscan)
    lines = _extract_lines(inter)
    if not lines:
        return 0.0
    pt = Point(xm, y_val)
    best_ln = min(lines, key=lambda ln: ln.distance(pt))
    return float(best_ln.length)


def _partition_plumetis_row_segment(
    rot_poly: Any,
    sx0: float,
    sx1: float,
    y_val: float,
    miny: float,
    maxy: float,
) -> tuple[list[tuple[float, float, float]], list[tuple[float, float]]]:
    """Partition a horizontal chord into stem segments (axis_1) and thin crossbar/serif spans (axis_2)."""
    seg_w = sx1 - sx0
    if seg_w < MIN_STITCH_MM:
        return [], []

    step = 0.35
    n_samples = max(7, int(math.ceil(seg_w / step)))
    dx = seg_w / n_samples
    xs = [sx0 + (i + 0.5) * dx for i in range(n_samples)]
    perps = [_measure_perp_chord(rot_poly, x, y_val, miny, maxy) for x in xs]
    max_perp = max(perps)
    min_perp = min(perps)
    med_perp = sorted(perps)[len(perps) // 2]

    # Case 1: Moderate chord <= 6.50 mm on a vertical/diagonal stem or apex
    if seg_w <= 6.50:
        if max_perp >= max(seg_w * 0.58, 2.2) or seg_w <= max(med_perp * 1.18, 2.4):
            return [(sx0, sx1, y_val)], []
        return [], [(sx0, sx1)]

    # Check if wide chord spans an apex V-junction vs a horizontal crossbar/bar/serif
    bar_thresh = min(4.5, max(2.6, min_perp * 1.45))
    is_bar = [p <= bar_thresh and p < seg_w * 0.50 for p in perps]
    bar_width = sum(1 for b in is_bar if b) * dx

    # Case 2: Pure apex / V-crotch junction -> split cleanly into abutting horizontal satin columns
    if bar_width < 2.2 and max_perp >= seg_w * 0.45:
        n_cols = int(math.ceil(seg_w / 5.4))
        col_w = seg_w / n_cols
        return [(sx0 + c * col_w, sx0 + (c + 1) * col_w, y_val) for c in range(n_cols)], []

    # Case 3: Crossbar or horizontal bar joined to stems -> keep legs on axis_1, isolate thin bar on axis_2
    runs: list[tuple[bool, float, float]] = []
    cur_flag = is_bar[0]
    run_start = sx0
    for i in range(1, n_samples):
        if is_bar[i] != cur_flag:
            x_bound = sx0 + i * dx
            runs.append((cur_flag, run_start, x_bound))
            cur_flag = is_bar[i]
            run_start = x_bound
    runs.append((cur_flag, run_start, sx1))

    cleaned_runs: list[tuple[bool, float, float]] = []
    for flag, r0, r1 in runs:
        if cleaned_runs and (r1 - r0) < 1.2:
            prev_flag, p0, _ = cleaned_runs[-1]
            cleaned_runs[-1] = (prev_flag, p0, r1)
        else:
            cleaned_runs.append((flag, r0, r1))

    axis1_segs: list[tuple[float, float, float]] = []
    bar_spans: list[tuple[float, float]] = []
    for flag, r0, r1 in cleaned_runs:
        w = r1 - r0
        if w < MIN_STITCH_MM:
            continue
        if flag:
            bar_spans.append((r0, r1))
        elif w <= 6.50:
            axis1_segs.append((r0, r1, y_val))
        else:
            n_cols = int(math.ceil(w / 5.4))
            col_w = w / n_cols
            for c in range(n_cols):
                axis1_segs.append((r0 + c * col_w, r0 + (c + 1) * col_w, y_val))

    return axis1_segs, bar_spans


def _skeleton_main_path(poly: Polygon, step: float = 0.55) -> list[tuple[float, float]]:
    """Longest medial-axis path (Voronoi skeleton of boundary samples) of a stroke polygon."""
    pts: list[Point] = []
    for ring in [poly.exterior, *poly.interiors]:
        r = LineString(ring.coords)
        # Keep sampling dense enough for smooth curves while capping huge boundaries for speed
        ring_step = max(step, r.length / 450.0)
        n = max(8, int(r.length / ring_step))
        pts.extend(r.interpolate(r.length * k / n) for k in range(n))
    if len(pts) < 8:
        return []
    try:
        vor = voronoi_diagram(MultiPoint(pts), envelope=poly.envelope.buffer(3.0, quad_segs=2))
    except Exception:
        return []
    inner = poly.buffer(-0.05, quad_segs=4)
    if inner.is_empty:
        inner = poly
    prep_inner = prep(inner)
    inside_cache: dict[tuple[float, float], bool] = {}

    def _is_inside(pt_xy: tuple[float, float], key: tuple[float, float]) -> bool:
        res = inside_cache.get(key)
        if res is None:
            res = prep_inner.covers(Point(pt_xy))
            inside_cache[key] = res
        return res

    adj: dict[tuple[float, float], dict[tuple[float, float], float]] = {}
    for cell in vor.geoms:
        if not isinstance(cell, Polygon):
            continue
        c = list(cell.exterior.coords)
        for a, b in zip(c[:-1], c[1:]):
            if a == b:
                continue
            ka, kb = (round(a[0], 3), round(a[1], 3)), (round(b[0], 3), round(b[1], 3))
            if ka == kb:
                continue
            if not (_is_inside(a, ka) and _is_inside(b, kb)):
                continue
            w = math.dist(a, b)
            adj.setdefault(ka, {})[kb] = w
            adj.setdefault(kb, {})[ka] = w
    if len(adj) < 2:
        return []

    def _farthest(src: tuple[float, float]):
        dist = {src: 0.0}
        prev: dict[tuple[float, float], tuple[float, float]] = {}
        pq = [(0.0, src)]
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist[u]:
                continue
            for v, w in adj[u].items():
                nd = d + w
                if nd < dist.get(v, 1e18):
                    dist[v] = nd
                    prev[v] = u
                    heapq.heappush(pq, (nd, v))
        return max(dist, key=dist.get), prev

    a, _ = _farthest(next(iter(adj)))
    b, prev = _farthest(a)
    path = [b]
    while path[-1] in prev:
        path.append(prev[path[-1]])
    return path


def _chords_covered_geometry(
    chords: list[tuple[tuple[float, float], tuple[float, float]]],
    row_step: float,
) -> Any:
    """Build exact covered footprint of satin chords via fast adjacent convex quads (avoids O(N^2) line buffers)."""
    quads: list[Any] = []
    max_adj_gap = max(1.5, row_step * 4.5)
    for i in range(len(chords) - 1):
        a0, a1 = chords[i]
        b0, b1 = chords[i + 1]
        if _dist(a0, b0) <= max_adj_gap and _dist(a1, b1) <= max_adj_gap:
            q = MultiPoint([a0, a1, b0, b1]).convex_hull
            if q.area > 1e-4:
                quads.append(q)
    if not quads:
        return MultiLineString(chords).buffer(row_step * 0.9 + 0.12, quad_segs=2, cap_style=2)
    merged = unary_union(quads)
    if not merged.is_valid:
        merged = make_valid(merged)
    return merged.buffer(0.10, quad_segs=2, join_style=2)


def _decompose_satin_columns(
    poly: Polygon,
    row_step: float,
    pull_comp_mm: float,
    width_cache: dict[Any, float] | None = None,
) -> list[list[tuple[float, float]]]:
    """Wilcom-style skeleton-graph column decomposer: merges collinear strokes through junctions,
    orders secondary serifs/bars under primary stems, tucks junctions seamlessly, and smooths normals."""
    work = poly.buffer(min(0.60, pull_comp_mm * 0.65), quad_segs=4, join_style=1) if pull_comp_mm > 0 else poly
    work = unary_union(_flatten_polys(work)) if not work.is_empty else poly

    iso_q = (poly.length * poly.length) / (4.0 * math.pi * max(1e-6, poly.area))
    if len(poly.interiors) == 0 and poly.area < 5.0 and iso_q < 2.2:
        return _generate_scanline_branches(
            work, density_mm=max(0.15, row_step), stitch_length_mm=3.8, angle_deg=45.0, satin_mode=True
        )

    minx, miny, maxx, maxy = poly.bounds
    span = max(1.0, maxx - minx, maxy - miny)
    px_per_mm = min(14.0, max(8.0, 600.0 / span))
    pad = 4
    w_px = int(math.ceil((maxx - minx) * px_per_mm)) + 2 * pad + 2
    h_px = int(math.ceil((maxy - miny) * px_per_mm)) + 2 * pad + 2
    mask = np.zeros((h_px, w_px), dtype=np.uint8)

    def _to_px(coords: Any) -> np.ndarray:
        arr = np.array(coords, dtype=np.float64)
        arr[:, 0] = (arr[:, 0] - minx) * px_per_mm + pad
        arr[:, 1] = (arr[:, 1] - miny) * px_per_mm + pad
        return np.round(arr).astype(np.int32)

    cv2.fillPoly(mask, [_to_px(poly.exterior.coords)], 1)
    for hole in poly.interiors:
        cv2.fillPoly(mask, [_to_px(hole.coords)], 0)

    dt = cv2.distanceTransform(mask, cv2.DIST_L2, 5) / px_per_mm
    sk = _zhang_suen_thin(mask)
    ys, xs = np.nonzero(sk)
    pts_set = set(zip(xs.tolist(), ys.tolist()))
    if len(pts_set) < 2:
        return []

    def _dt_at(x_mm: float, y_mm: float) -> float:
        px = int(round((x_mm - minx) * px_per_mm + pad))
        py = int(round((y_mm - miny) * px_per_mm + pad))
        px = max(0, min(w_px - 1, px))
        py = max(0, min(h_px - 1, py))
        return float(dt[py, px])

    # Triangle-free 8-connected skeleton graph
    adj: dict[tuple[int, int], list[tuple[int, int]]] = {p: [] for p in pts_set}
    for x, y in pts_set:
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nb = (x + dx, y + dy)
            if nb in pts_set:
                adj[(x, y)].append(nb)
        for dx, dy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            nb = (x + dx, y + dy)
            if nb in pts_set and (x + dx, y) not in pts_set and (x, y + dy) not in pts_set:
                adj[(x, y)].append(nb)

    def _ek(a: tuple[int, int], b: tuple[int, int]) -> tuple[tuple[int, int], tuple[int, int]]:
        return (a, b) if a < b else (b, a)

    visited_edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    raw_chains: list[list[tuple[int, int]]] = []

    nodes = [u for u, nbs in adj.items() if len(nbs) != 2]
    for u in nodes:
        for v in adj[u]:
            if _ek(u, v) in visited_edges:
                continue
            ch = [u, v]
            visited_edges.add(_ek(u, v))
            prev_n, cur_n = u, v
            while len(adj[cur_n]) == 2:
                nxt_n = adj[cur_n][0] if adj[cur_n][1] == prev_n else adj[cur_n][1]
                if _ek(cur_n, nxt_n) in visited_edges:
                    break
                visited_edges.add(_ek(cur_n, nxt_n))
                ch.append(nxt_n)
                prev_n, cur_n = cur_n, nxt_n
            raw_chains.append(ch)

    for u, nbs in adj.items():
        if len(nbs) != 2:
            continue
        for v in nbs:
            if _ek(u, v) in visited_edges:
                continue
            ch = [u, v]
            visited_edges.add(_ek(u, v))
            prev_n, cur_n = u, v
            while cur_n != u and len(adj[cur_n]) == 2:
                nxt_n = adj[cur_n][0] if adj[cur_n][1] == prev_n else adj[cur_n][1]
                if _ek(cur_n, nxt_n) in visited_edges:
                    break
                visited_edges.add(_ek(cur_n, nxt_n))
                ch.append(nxt_n)
                prev_n, cur_n = cur_n, nxt_n
            raw_chains.append(ch)

    if not raw_chains:
        return []

    # Build chain objects & prune spurious corner spurs inside flat caps/serifs
    all_objs: list[dict[str, Any]] = []
    for ch in raw_chains:
        if len(ch) < 2:
            continue
        mm_pts = [(minx + (x - pad) / px_per_mm, miny + (y - pad) / px_per_mm) for x, y in ch]
        L_mm = LineString(mm_pts).length
        d0 = len(adj[ch[0]])
        d1 = len(adj[ch[-1]])
        r0 = float(dt[ch[0][1], ch[0][0]])
        r1 = float(dt[ch[-1][1], ch[-1][0]])
        is_closed = (ch[0] == ch[-1]) and len(ch) >= 4
        all_objs.append(
            {
                "pts": mm_pts,
                "u0": None if (is_closed or d0 < 3) else ch[0],
                "u1": None if (is_closed or d1 < 3) else ch[-1],
                "closed": is_closed,
                "len": L_mm,
                "d0": d0,
                "d1": d1,
                "r0": r0,
                "r1": r1,
            }
        )

    kept_objs: list[dict[str, Any]] = []
    for obj in all_objs:
        if obj["closed"]:
            kept_objs.append(obj)
            continue
        d0, d1 = obj["d0"], obj["d1"]
        is_spur = False
        if d0 == 1 and d1 >= 3:
            is_spur = obj["len"] < max(1.0, min(2.4, obj["r1"] * 1.15))
        elif d1 == 1 and d0 >= 3:
            is_spur = obj["len"] < max(1.0, min(2.4, obj["r0"] * 1.15))
        if not is_spur:
            kept_objs.append(obj)
    if not kept_objs:
        kept_objs = [max(all_objs, key=lambda o: o["len"])]

    # Merge collinear strokes through deg >= 3 junctions (Wilcom stroke continuity)
    def _outward_tangent(pts_seq: list[tuple[float, float]], at_start: bool) -> tuple[float, float]:
        seq = pts_seq if at_start else list(reversed(pts_seq))
        origin = seq[0]
        acc = 0.0
        target = seq[-1]
        for k in range(1, len(seq)):
            acc += _dist(seq[k - 1], seq[k])
            target = seq[k]
            if acc >= 1.2:
                break
        vx, vy = target[0] - origin[0], target[1] - origin[1]
        vl = math.hypot(vx, vy)
        if vl < 1e-6:
            return (0.0, 0.0)
        return (vx / vl, vy / vl)

    def _orient_at_junction(obj: dict[str, Any], jnode: tuple[int, int], want_start: bool) -> list[tuple[float, float]]:
        is_s = obj["u0"] == jnode
        pts = obj["pts"]
        if (want_start and is_s) or (not want_start and not is_s):
            return list(pts)
        return list(reversed(pts))

    merged_any = True
    while merged_any:
        merged_any = False
        by_junc: dict[tuple[int, int], list[tuple[int, bool]]] = {}
        for idx_c, obj in enumerate(kept_objs):
            if obj["closed"]:
                continue
            if obj["u0"] is not None:
                by_junc.setdefault(obj["u0"], []).append((idx_c, True))
            if obj["u1"] is not None and obj["u1"] != obj["u0"]:
                by_junc.setdefault(obj["u1"], []).append((idx_c, False))
        for jnode, inc in by_junc.items():
            if len(inc) < 2:
                continue
            best_pair = None
            best_dot = -0.78  # continuation angle >= ~141 deg
            for a_i in range(len(inc)):
                idx_a, start_a = inc[a_i]
                ta = _outward_tangent(kept_objs[idx_a]["pts"], start_a)
                if ta == (0.0, 0.0):
                    continue
                for b_i in range(a_i + 1, len(inc)):
                    idx_b, start_b = inc[b_i]
                    if idx_a == idx_b:
                        continue
                    tb = _outward_tangent(kept_objs[idx_b]["pts"], start_b)
                    if tb == (0.0, 0.0):
                        continue
                    dp = ta[0] * tb[0] + ta[1] * tb[1]
                    if dp < best_dot:
                        best_dot = dp
                        best_pair = (idx_a, start_a, idx_b, start_b)
            if best_pair is not None:
                idx_a, start_a, idx_b, start_b = best_pair
                oa = kept_objs[idx_a]
                ob = kept_objs[idx_b]
                pa = _orient_at_junction(oa, jnode, want_start=False)
                pb = _orient_at_junction(ob, jnode, want_start=True)
                other_a = oa["u1"] if oa["u0"] == jnode else oa["u0"]
                other_b = ob["u1"] if ob["u0"] == jnode else ob["u0"]
                new_pts = pa + pb[1:]
                new_closed = other_a is not None and other_a == other_b
                new_obj = {
                    "pts": new_pts,
                    "u0": None if new_closed else other_a,
                    "u1": None if new_closed else other_b,
                    "closed": new_closed,
                    "len": LineString(new_pts).length,
                    "d0": 3 if other_a is not None else 1,
                    "d1": 3 if other_b is not None else 1,
                    "r0": _dt_at(new_pts[0][0], new_pts[0][1]),
                    "r1": _dt_at(new_pts[-1][0], new_pts[-1][1]),
                }
                hi, lo = max(idx_a, idx_b), min(idx_a, idx_b)
                kept_objs.pop(hi)
                kept_objs.pop(lo)
                kept_objs.append(new_obj)
                merged_any = True
                break

    # Order columns: secondary bars/serifs FIRST, primary stems/bowls ON TOP (Wilcom tuck order)
    kept_objs.sort(key=lambda o: o["len"])

    step_c = max(0.10, row_step)
    columns: list[list[tuple[float, float]]] = []
    all_chord_groups: list[list[tuple[tuple[float, float], tuple[float, float]]]] = []

    for col in kept_objs:
        if col["len"] < 0.65:
            continue
        is_closed = bool(col["closed"])
        ln = LineString(col["pts"] + ([col["pts"][0]] if is_closed and col["pts"][0] != col["pts"][-1] else []))
        n = max(4 if is_closed else 3, int(round(ln.length / step_c)))
        if is_closed:
            xy = [(p.x, p.y) for p in (ln.interpolate(ln.length * k / n) for k in range(n))]
            for _ in range(4):
                xy = [
                    (
                        (xy[(i - 1) % n][0] + 2.0 * xy[i][0] + xy[(i + 1) % n][0]) / 4.0,
                        (xy[(i - 1) % n][1] + 2.0 * xy[i][1] + xy[(i + 1) % n][1]) / 4.0,
                    )
                    for i in range(n)
                ]
            xy.append(xy[0])
        else:
            xy = [(p.x, p.y) for p in (ln.interpolate(ln.length * k / n) for k in range(n + 1))]
            for _ in range(4):
                xy = (
                    [xy[0]]
                    + [
                        (
                            (xy[i - 1][0] + 2.0 * xy[i][0] + xy[i + 1][0]) / 4.0,
                            (xy[i - 1][1] + 2.0 * xy[i][1] + xy[i + 1][1]) / 4.0,
                        )
                        for i in range(1, len(xy) - 1)
                    ]
                    + [xy[-1]]
                )

            # Extend free tips flush to flat caps/leaves; tuck junction ends 0.45 mm into parent stem
            def _extend_col_end(seq: list[tuple[float, float]], is_start: bool, is_junc: bool, r_end: float) -> list[tuple[float, float]]:
                if len(seq) < 3:
                    return seq
                s = list(reversed(seq)) if is_start else list(seq)
                look = min(len(s) - 1, max(2, int(round(1.0 / step_c))))
                vx, vy = s[-1][0] - s[-1 - look][0], s[-1][1] - s[-1 - look][1]
                vl = math.hypot(vx, vy)
                if vl < 1e-6:
                    return seq
                ux, uy = vx / vl, vy / vl
                nx_e, ny_e = -uy, ux
                tip = s[-1]
                if is_junc:
                    # Tuck branch cleanly underneath parent stem (zero triangular gap)
                    tuck = 0.45
                    d_t = step_c
                    while d_t <= tuck + 1e-6:
                        pt_t = (tip[0] + ux * d_t, tip[1] + uy * d_t)
                        if work.covers(Point(pt_t)) or work.distance(Point(pt_t)) < 0.25:
                            s.append(pt_t)
                        else:
                            break
                        d_t += step_c
                else:
                    max_ext = max(0.8, r_end * 1.25 + 0.6)
                    probe_h = max(0.8, r_end * 1.15 + 0.3)
                    ext_d = step_c
                    while ext_d <= max_ext:
                        cx_p = tip[0] + ux * ext_d
                        cy_p = tip[1] + uy * ext_d
                        p_probe = LineString(
                            [(cx_p - nx_e * probe_h, cy_p - ny_e * probe_h), (cx_p + nx_e * probe_h, cy_p + ny_e * probe_h)]
                        )
                        if not work.covers(Point(cx_p, cy_p)) or not work.intersects(p_probe):
                            break
                        s.append((cx_p, cy_p))
                        ext_d += step_c
                return list(reversed(s)) if is_start else s

            xy = _extend_col_end(xy, is_start=True, is_junc=(col["u0"] is not None), r_end=max(0.4, col["r0"]))
            xy = _extend_col_end(xy, is_start=False, is_junc=(col["u1"] is not None), r_end=max(0.4, col["r1"]))

        if len(xy) < 2:
            continue

        # Smooth consistent unit normals (6 Laplacian passes for glassy Wilcom satin flow)
        m_len = len(xy)
        raw_n: list[tuple[float, float]] = []
        for i in range(m_len):
            if is_closed and i < m_len - 1:
                a = xy[(i - 2) % (m_len - 1)]
                b = xy[(i + 2) % (m_len - 1)]
            else:
                a = xy[max(0, i - 2)]
                b = xy[min(m_len - 1, i + 2)]
            tx, ty = b[0] - a[0], b[1] - a[1]
            tl = math.hypot(tx, ty)
            if tl < 1e-9:
                raw_n.append(raw_n[-1] if raw_n else (1.0, 0.0))
            else:
                nx, ny = -ty / tl, tx / tl
                if raw_n and (raw_n[-1][0] * nx + raw_n[-1][1] * ny) < 0:
                    nx, ny = -nx, -ny
                raw_n.append((nx, ny))

        for _ in range(6):
            sm_n: list[tuple[float, float]] = []
            for i in range(m_len):
                if is_closed and i < m_len - 1:
                    pn = raw_n[(i - 1) % (m_len - 1)]
                    nn = raw_n[(i + 1) % (m_len - 1)]
                    vx = pn[0] + 2.0 * raw_n[i][0] + nn[0]
                    vy = pn[1] + 2.0 * raw_n[i][1] + nn[1]
                elif i == 0 or i == m_len - 1:
                    vx, vy = raw_n[i]
                else:
                    vx = raw_n[i - 1][0] + 2.0 * raw_n[i][0] + raw_n[i + 1][0]
                    vy = raw_n[i - 1][1] + 2.0 * raw_n[i][1] + raw_n[i + 1][1]
                vl = math.hypot(vx, vy)
                sm_n.append((vx / vl, vy / vl) if vl > 1e-9 else raw_n[i])
            raw_n = sm_n

        # Sample local half-widths from Euclidean distance transform to clamp T-junction spikes cleanly
        r_samples = sorted(_dt_at(x, y) for x, y in xy)
        r_med = r_samples[len(r_samples) // 2]
        side_cap = min(SATIN_MAX_WIDTH_MM * 0.5, max(0.9, r_med * 1.38 + 0.28))
        reach = min(SATIN_MAX_WIDTH_MM * 0.5 + 0.8, side_cap * 1.6)

        chords_c: list[tuple[tuple[float, float], tuple[float, float]]] = []
        n_xy = len(xy)
        for idx_c, ((x, y), (nx, ny)) in enumerate(zip(xy, raw_n)):
            probe = LineString([(x - nx * reach, y - ny * reach), (x + nx * reach, y + ny * reach)])
            inter = work.intersection(probe)
            segs = [g for g in getattr(inter, "geoms", [inter]) if isinstance(g, LineString) and g.length > 0.18]
            if not segs:
                continue
            seg = min(segs, key=lambda g: g.distance(Point(x, y)))
            c0, c1 = seg.coords[0], seg.coords[-1]
            if (c0[0] * nx + c0[1] * ny) > (c1[0] * nx + c1[1] * ny):
                c0, c1 = c1, c0
            d_neg = max(0.0, (x - float(c0[0])) * nx + (y - float(c0[1])) * ny)
            d_pos = max(0.0, (float(c1[0]) - x) * nx + (float(c1[1]) - y) * ny)
            p0_c = (float(c0[0]), float(c0[1]))
            p1_c = (float(c1[0]), float(c1[1]))
            if d_neg > side_cap:
                p0_c = (x - nx * side_cap, y - ny * side_cap)
            if d_pos > side_cap:
                p1_c = (x + nx * side_cap, y + ny * side_cap)
            is_free_tip = (not is_closed) and (
                (idx_c <= 2 and col["u0"] is None) or (idx_c >= n_xy - 3 and col["u1"] is None)
            )
            min_chord_w = 0.20 if is_free_tip else 0.30
            if _dist(p0_c, p1_c) >= min_chord_w:
                chords_c.append((p0_c, p1_c))

        if len(chords_c) >= 2:
            # Outer-arc adaptive subdivision: keep the OUTER curve densely covered on tight bends/spirals
            max_outer = max(0.26, row_step * 1.45)
            dense_chords: list[tuple[tuple[float, float], tuple[float, float]]] = [chords_c[0]]
            for ci_pair in range(len(chords_c) - 1):
                a0, a1 = chords_c[ci_pair]
                b0, b1 = chords_c[ci_pair + 1]
                d_max = max(_dist(a0, b0), _dist(a1, b1))
                if max_outer < d_max < 4.0:
                    k = min(3, int(math.ceil(d_max / max_outer)) - 1)
                    for s_i in range(1, k + 1):
                        t = s_i / (k + 1)
                        dense_chords.append(
                            (
                                (a0[0] + t * (b0[0] - a0[0]), a0[1] + t * (b0[1] - a0[1])),
                                (a1[0] + t * (b1[0] - a1[0]), a1[1] + t * (b1[1] - a1[1])),
                            )
                        )
                dense_chords.append((b0, b1))

            # Wilcom Auto Short Stitches on inner curves: shorten every other inner turn to 70% to avoid bunching
            min_inner_gap = max(0.24, row_step * 0.95)
            pts_c: list[tuple[float, float]] = []
            last_r0: tuple[float, float] | None = None
            last_r1: tuple[float, float] | None = None
            prev_short_r0 = False
            prev_short_r1 = False
            for i, (c0, c1) in enumerate(dense_chords):
                if i % 2 == 0:
                    if last_r0 is not None and _dist(c0, last_r0) < min_inner_gap and _dist(c0, c1) >= 1.4 and not prev_short_r0:
                        pts_c.append((c1[0] + 0.70 * (c0[0] - c1[0]), c1[1] + 0.70 * (c0[1] - c1[1])))
                        prev_short_r0 = True
                    else:
                        pts_c.append(c0)
                        last_r0 = c0
                        prev_short_r0 = False
                else:
                    if last_r1 is not None and _dist(c1, last_r1) < min_inner_gap and _dist(c0, c1) >= 1.4 and not prev_short_r1:
                        pts_c.append((c0[0] + 0.70 * (c1[0] - c0[0]), c0[1] + 0.70 * (c1[1] - c0[1])))
                        prev_short_r1 = True
                    else:
                        pts_c.append(c1)
                        last_r1 = c1
                        prev_short_r1 = False
            pts_c.append(dense_chords[-1][1] if len(dense_chords) % 2 == 1 else dense_chords[-1][0])

            # Tapered apex stitch on narrow free ends (leaves, spiral tips, script tails)
            if not is_closed and col["u0"] is None and _dist(dense_chords[0][0], dense_chords[0][1]) <= 0.9:
                pts_c.insert(0, ((dense_chords[0][0][0] + dense_chords[0][1][0]) * 0.5, (dense_chords[0][0][1] + dense_chords[0][1][1]) * 0.5))
            if not is_closed and col["u1"] is None and _dist(dense_chords[-1][0], dense_chords[-1][1]) <= 0.9:
                pts_c.append(((dense_chords[-1][0][0] + dense_chords[-1][1][0]) * 0.5, (dense_chords[-1][0][1] + dense_chords[-1][1][1]) * 0.5))

            columns.append(pts_c)
            all_chord_groups.append(dense_chords)

    if columns:
        # Only fill genuinely huge wide cores (> 8 mm^2 and wider than max satin) with Tatami — NO corner scrap triangles!
        covered_all = unary_union([_chords_covered_geometry(ch, row_step) for ch in all_chord_groups])
        residual = poly.difference(covered_all).buffer(-0.15, quad_segs=3).buffer(0.15, quad_segs=3)
        for rp in _flatten_polys(residual):
            if rp.area >= 8.0 and _estimate_stroke_width_mm(rp, cache=width_cache) > SATIN_MAX_WIDTH_MM:
                columns.extend(
                    _generate_scanline_branches(
                        rp,
                        density_mm=max(0.35, row_step * 2.0),
                        stitch_length_mm=3.8,
                        angle_deg=_dominant_plumetis_angle(rp),
                        satin_mode=False,
                    )
                )
        return columns
    return []


def _centerline_satin_branches(
    poly: Polygon,
    row_step: float,
    pull_comp_mm: float,
    depth: int = 0,
    width_cache: dict[Any, float] | None = None,
) -> list[list[tuple[float, float]]]:
    """Directional satin: stitches are perpendicular to the stroke centerline and follow its curvature."""
    ext_area = Polygon(poly.exterior).area
    holes_area = sum(Polygon(h).area for h in poly.interiors) if poly.interiors else 0.0
    avg_t = (2.0 * poly.area) / max(1e-6, poly.length)
    is_hollow_tube = (
        depth == 0
        and len(poly.interiors) >= 1
        and ext_area > 0.0
        and (holes_area / ext_area) >= 0.28
        and avg_t <= 2.2
    )
    if is_hollow_tube:
        work_t = poly.buffer(min(0.20, pull_comp_mm * 0.5), quad_segs=4, join_style=1) if pull_comp_mm > 0 else poly
        work_t = unary_union(_flatten_polys(work_t)) if not work_t.is_empty else poly
        poly_w = max(0.8, _estimate_stroke_width_mm(poly, cache=width_cache))
        mpaths = _extract_medial_axis_paths(poly, step_mm=max(0.28, row_step * 1.6))
        tube_branches: list[list[tuple[float, float]]] = []
        all_chord_groups: list[list[tuple[tuple[float, float], tuple[float, float]]]] = []
        for mp in mpaths:
            if len(mp) < 3:
                continue
            is_closed = len(mp) >= 4 and _dist(mp[0], mp[-1]) <= 0.55
            ln = LineString(mp + ([mp[0]] if is_closed and mp[0] != mp[-1] else []))
            if ln.length < 0.8:
                continue
            n = max(4, int(ln.length / row_step))
            if is_closed:
                xy = [(p.x, p.y) for p in (ln.interpolate(ln.length * k / n) for k in range(n))]
                for _ in range(4):
                    xy = [
                        (
                            (xy[(i - 1) % n][0] + 2.0 * xy[i][0] + xy[(i + 1) % n][0]) / 4.0,
                            (xy[(i - 1) % n][1] + 2.0 * xy[i][1] + xy[(i + 1) % n][1]) / 4.0,
                        )
                        for i in range(n)
                    ]
                xy.append(xy[0])
            else:
                xy = [(p.x, p.y) for p in (ln.interpolate(ln.length * k / n) for k in range(n + 1))]
                for _ in range(3):
                    xy = (
                        [xy[0]]
                        + [
                            (
                                (xy[i - 1][0] + 2.0 * xy[i][0] + xy[i + 1][0]) / 4.0,
                                (xy[i - 1][1] + 2.0 * xy[i][1] + xy[i + 1][1]) / 4.0,
                            )
                            for i in range(1, len(xy) - 1)
                        ]
                        + [xy[-1]]
                    )
            reach = min(SATIN_MAX_WIDTH_MM * 0.5 + 0.8, max(1.6, poly_w * 0.95))
            max_chord = min(SATIN_MAX_WIDTH_MM + 0.6, max(2.8, poly_w * 1.85))
            chords_t: list[tuple[tuple[float, float], tuple[float, float]]] = []
            m_len = len(xy)
            for i, (x, y) in enumerate(xy):
                if is_closed and i < m_len - 1:
                    a = xy[(i - 2) % (m_len - 1)]
                    b = xy[(i + 2) % (m_len - 1)]
                else:
                    a = xy[max(0, i - 2)]
                    b = xy[min(m_len - 1, i + 2)]
                tx, ty = b[0] - a[0], b[1] - a[1]
                tl = math.hypot(tx, ty)
                if tl < 1e-9:
                    continue
                nx, ny = -ty / tl, tx / tl
                probe = LineString([(x - nx * reach, y - ny * reach), (x + nx * reach, y + ny * reach)])
                inter = work_t.intersection(probe)
                segs = [g for g in getattr(inter, "geoms", [inter]) if isinstance(g, LineString) and g.length > 0.25]
                if not segs:
                    continue
                seg = min(segs, key=lambda g: g.distance(Point(x, y)))
                if seg.length > max_chord:
                    continue
                c0, c1 = seg.coords[0], seg.coords[-1]
                if (c0[0] * nx + c0[1] * ny) > (c1[0] * nx + c1[1] * ny):
                    c0, c1 = c1, c0
                chords_t.append(((float(c0[0]), float(c0[1])), (float(c1[0]), float(c1[1]))))
            if len(chords_t) >= 2:
                pts_t: list[tuple[float, float]] = []
                for i, (c0, c1) in enumerate(chords_t):
                    pts_t.append(c0 if i % 2 == 0 else c1)
                pts_t.append(chords_t[-1][1] if len(chords_t) % 2 == 1 else chords_t[-1][0])
                tube_branches.append(pts_t)
                all_chord_groups.append(chords_t)
        if tube_branches:
            covered_t = unary_union([_chords_covered_geometry(ch, row_step) for ch in all_chord_groups])
            residual_t = poly.difference(covered_t).buffer(-0.08, quad_segs=3).buffer(0.08, quad_segs=3)
            for rp in _flatten_polys(residual_t):
                if rp.area < 0.35:
                    continue
                rp_w = _estimate_stroke_width_mm(rp, cache=width_cache)
                sub_t: list[list[tuple[float, float]]] = []
                if rp_w > SATIN_MAX_WIDTH_MM:
                    sub_t = _generate_scanline_branches(
                        rp,
                        density_mm=max(0.35, row_step * 2.0),
                        stitch_length_mm=3.8,
                        angle_deg=_dominant_plumetis_angle(rp),
                        satin_mode=False,
                    )
                elif rp.area >= 2.5:
                    sub_t = _centerline_satin_branches(rp, row_step, 0.0, depth + 1, width_cache=width_cache)
                if not sub_t:
                    sub_t = _generate_scanline_branches(
                        rp, density_mm=row_step, stitch_length_mm=3.8, angle_deg=_dominant_plumetis_angle(rp), satin_mode=True
                    )
                tube_branches.extend(sub_t)
            return tube_branches

    if depth == 0:
        cols = _decompose_satin_columns(poly, row_step=row_step, pull_comp_mm=pull_comp_mm, width_cache=width_cache)
        if cols:
            return cols

    work = poly.buffer(min(0.20, pull_comp_mm * 0.5), quad_segs=4, join_style=1) if pull_comp_mm > 0 else poly
    work = unary_union(_flatten_polys(work)) if not work.is_empty else poly
    path = _skeleton_main_path(poly)
    if len(path) < 2 or LineString(path).length < 0.8:
        return []
    ln = LineString(path)
    n = max(3, int(ln.length / row_step))
    xy = [(p.x, p.y) for p in (ln.interpolate(ln.length * k / n) for k in range(n + 1))]
    for _ in range(3):  # light smoothing, endpoints pinned
        xy = (
            [xy[0]]
            + [
                ((xy[i - 1][0] + 2 * xy[i][0] + xy[i + 1][0]) / 4.0, (xy[i - 1][1] + 2 * xy[i][1] + xy[i + 1][1]) / 4.0)
                for i in range(1, len(xy) - 1)
            ]
            + [xy[-1]]
        )

    # Trim 45-degree Voronoi corner-fork tails at both ends and project straight along stable stem tangent to the edge
    poly_w = max(0.8, _estimate_stroke_width_mm(poly, cache=width_cache))
    step_ext = max(0.14, row_step)

    def _clean_and_extend_end(pts_xy: list[tuple[float, float]], is_start: bool) -> list[tuple[float, float]]:
        if len(pts_xy) < 8:
            return pts_xy
        seq = list(reversed(pts_xy)) if is_start else list(pts_xy)
        n_s = len(seq)
        back_steps = max(3, min(n_s // 3, int(round((poly_w * 0.55) / step_ext))))
        ref_steps = min(n_s - 1, back_steps + max(3, int(round(1.0 / step_ext))))
        if ref_steps <= back_steps:
            return pts_xy
        anchor_in = seq[n_s - 1 - ref_steps]
        anchor_out = seq[n_s - 1 - back_steps]
        vx, vy = anchor_out[0] - anchor_in[0], anchor_out[1] - anchor_in[1]
        vl = math.hypot(vx, vy)
        if vl < 1e-6:
            return pts_xy
        ux, uy = vx / vl, vy / vl
        nx_e, ny_e = -uy, ux

        # Trim forked tail starting at the first bend > 18 deg (dot < 0.951) beyond anchor_out
        trim_end = n_s
        start_idx = n_s - 1 - back_steps
        for k in range(start_idx, n_s - 1):
            dx_k = seq[k + 1][0] - seq[k][0]
            dy_k = seq[k + 1][1] - seq[k][1]
            dl_k = math.hypot(dx_k, dy_k)
            if dl_k < 1e-6:
                continue
            if ((dx_k * ux + dy_k * uy) / dl_k) < 0.85:
                trim_end = k + 1
                break
        seq = seq[:trim_end]

        # Project straight along (ux, uy) in row_step increments until perpendicular probe exits `work`
        tip = seq[-1]
        max_ext = poly_w * 0.85 + 0.8
        probe_half = poly_w * 0.75 + 0.5
        ext_d = step_ext
        while ext_d <= max_ext:
            cx_p = tip[0] + ux * ext_d
            cy_p = tip[1] + uy * ext_d
            p_probe = LineString(
                [(cx_p - nx_e * probe_half, cy_p - ny_e * probe_half), (cx_p + nx_e * probe_half, cy_p + ny_e * probe_half)]
            )
            if not work.intersects(p_probe):
                break
            seq.append((cx_p, cy_p))
            ext_d += step_ext

        return list(reversed(seq)) if is_start else seq

    if len(xy) >= 8:
        xy = _clean_and_extend_end(xy, is_start=True)
        xy = _clean_and_extend_end(xy, is_start=False)

    reach = SATIN_MAX_WIDTH_MM * 0.5 + 1.2
    raw_chords: list[tuple[float, float, float, float, float, float, tuple[float, float], tuple[float, float]]] = []
    for i, (x, y) in enumerate(xy):
        a = xy[max(0, i - 2)]
        b = xy[min(len(xy) - 1, i + 2)]
        tx, ty = b[0] - a[0], b[1] - a[1]
        tl = math.hypot(tx, ty)
        if tl < 1e-9:
            continue
        nx, ny = -ty / tl, tx / tl
        probe = LineString([(x - nx * reach, y - ny * reach), (x + nx * reach, y + ny * reach)])
        inter = work.intersection(probe)
        segs = [g for g in getattr(inter, "geoms", [inter]) if isinstance(g, LineString) and g.length > 0.3]
        if not segs:
            continue
        seg = min(segs, key=lambda g: g.distance(Point(x, y)))
        c0, c1 = seg.coords[0], seg.coords[-1]
        if (c0[0] * nx + c0[1] * ny) > (c1[0] * nx + c1[1] * ny):
            c0, c1 = c1, c0
        d_neg = max(0.0, (x - float(c0[0])) * nx + (y - float(c0[1])) * ny)
        d_pos = max(0.0, (float(c1[0]) - x) * nx + (float(c1[1]) - y) * ny)
        raw_chords.append((x, y, nx, ny, d_neg, d_pos, (float(c0[0]), float(c0[1])), (float(c1[0]), float(c1[1]))))

    if len(raw_chords) < 2:
        return []

    # Robust local half-width clamps unilateral T-junction spikes (e.g. crossbars on a, d, f, h)
    half_samples = sorted(min(rc[4], rc[5]) for rc in raw_chords)
    med_half = half_samples[len(half_samples) // 2]
    half_limit = max(0.8, min(SATIN_MAX_WIDTH_MM * 0.5 + 0.3, med_half * 1.48 + 0.25))

    chords: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for x, y, nx, ny, d_neg, d_pos, c0, c1 in raw_chords:
        if d_neg > half_limit and d_pos <= half_limit * 1.25:
            c0 = (x - nx * half_limit, y - ny * half_limit)
            d_neg = half_limit
        elif d_pos > half_limit and d_neg <= half_limit * 1.25:
            c1 = (x + nx * half_limit, y + ny * half_limit)
            d_pos = half_limit
        if (d_neg + d_pos) > SATIN_MAX_WIDTH_MM + 0.6:
            # Leave overly wide zones uncovered so residual pass fills them cleanly
            continue
        chords.append((c0, c1))

    if len(chords) < 2:
        return []
    pts: list[tuple[float, float]] = []
    for i, (c0, c1) in enumerate(chords):
        pts.append(c0 if i % 2 == 0 else c1)
    pts.append(chords[-1][1] if len(chords) % 2 == 1 else chords[-1][0])
    branches: list[list[tuple[float, float]]] = [pts]

    # Fast coverage subtraction + fill genuine residual branches (skip tiny corner slivers on depth 0)
    covered = _chords_covered_geometry(chords, row_step).buffer(0.04, quad_segs=2, join_style=2)
    residual = poly.difference(covered).buffer(-0.08, quad_segs=3).buffer(0.08, quad_segs=3)
    for rp in _flatten_polys(residual):
        if rp.area < 0.35:
            continue
        rp_w = _estimate_stroke_width_mm(rp, cache=width_cache)
        if depth == 0 and rp.area < 0.75 and rp_w < 0.9:
            continue
        rp_rect = rp.minimum_rotated_rectangle
        rc = list(rp_rect.exterior.coords)
        if len(rc) >= 4:
            e1, e2 = _dist(rc[0], rc[1]), _dist(rc[1], rc[2])
            rp_elongated = max(e1, e2) >= 2.2 * max(0.1, min(e1, e2))
        else:
            rp_elongated = False
        sub: list[list[tuple[float, float]]] = []
        if rp_w > SATIN_MAX_WIDTH_MM:
            sub = _generate_scanline_branches(
                rp,
                density_mm=max(0.35, row_step * 2.0),
                stitch_length_mm=3.8,
                angle_deg=_dominant_plumetis_angle(rp),
                satin_mode=False,
            )
        elif depth < 2 and rp.area >= 4.5 and rp_elongated:
            sub = _centerline_satin_branches(rp, row_step, 0.0, depth + 1, width_cache=width_cache)
        if not sub:
            sub = _generate_scanline_branches(
                rp, density_mm=row_step, stitch_length_mm=3.8, angle_deg=_dominant_plumetis_angle(rp), satin_mode=True
            )
        branches.extend(sub)
    return branches


def _generate_plumetis_branches(
    poly: Polygon,
    density_mm: float,
    stitch_length_mm: float,
    pull_comp_mm: float,
    directional: bool = False,
    fine_satin: bool = False,
    width_cache: dict[Any, float] | None = None,
    forced_angle_deg: float | None = None,
) -> list[list[tuple[float, float]]]:
    """Generate 360-degree radial Plumetis for true concentric rings or stem-aware 2-axis Plumetis for letters."""
    # Alternating zig-zag steps advance both rails by 2*satin_density -> 0.50*density_mm gives exact Wilcom spacing
    satin_density = max(0.14, density_mm * 0.52) if fine_satin else max(0.14, density_mm * 0.50)

    if forced_angle_deg is not None:
        comp_polys = _apply_pull_compensation(poly, pull_comp_mm=pull_comp_mm, angle_deg=forced_angle_deg)
        forced_branches: list[list[tuple[float, float]]] = []
        for cp in comp_polys:
            forced_branches.extend(
                _generate_scanline_branches(
                    cp,
                    density_mm=max(0.14, satin_density),
                    stitch_length_mm=stitch_length_mm,
                    angle_deg=forced_angle_deg,
                    satin_mode=True,
                )
            )
        if forced_branches:
            return forced_branches

    # Case A: True concentric hollow ring / monogram frame (e.g., 'O', circle, diamond, shield)
    if _is_true_concentric_ring(poly):
        radial = _generate_radial_ring_plumetis(poly, density_mm=satin_density, pull_comp_mm=pull_comp_mm)
        if radial:
            return radial

    # Case A2: artwork strokes -> centerline-following perpendicular satin
    if directional:
        directional_blocks = _centerline_satin_branches(
            poly, max(0.10, satin_density), pull_comp_mm, width_cache=width_cache
        )
        if directional_blocks:
            return directional_blocks

    # Case B: Branched / curved / serif strokes -> stem-aware sub-segment partitioning
    angle_1 = _dominant_plumetis_angle(poly)
    angle_2 = (angle_1 + 90.0) % 180.0
    comp_polys = _apply_pull_compensation(poly, pull_comp_mm=pull_comp_mm, angle_deg=angle_1)

    all_branches: list[list[tuple[float, float]]] = []

    for cp in comp_polys:
        rot_poly = rotate(cp, -angle_1, origin=(0.0, 0.0))
        if not rot_poly.is_valid:
            rot_poly = make_valid(rot_poly)
        poly_guard = rot_poly.buffer(max(0.35, satin_density * 0.85))
        minx, miny, maxx, maxy = rot_poly.bounds
        if maxy - miny < MIN_STITCH_MM or maxx - minx < MIN_STITCH_MM:
            continue

        y_vals: list[float] = []
        y = miny + satin_density * 0.5
        while y <= maxy - satin_density * 0.15:
            y_vals.append(y)
            y += satin_density
        if not y_vals:
            y_vals = [(miny + maxy) * 0.5]

        axis1_rows: list[list[tuple[float, float, float]]] = []
        wide_boxes: list[Polygon] = []
        half_dy = satin_density * 0.55

        for y_val in y_vals:
            scan = LineString([(minx - 1.0, y_val), (maxx + 1.0, y_val)])
            inter = rot_poly.intersection(scan)
            lines = _extract_lines(inter)
            row_segs: list[tuple[float, float, float]] = []
            for ln in lines:
                c0, c1 = ln.coords[0], ln.coords[-1]
                sx0, sx1 = min(float(c0[0]), float(c1[0])), max(float(c0[0]), float(c1[0]))
                a1_segs, b_spans = _partition_plumetis_row_segment(rot_poly, sx0, sx1, y_val, miny, maxy)
                row_segs.extend(a1_segs)
                for b0, b1 in b_spans:
                    wide_boxes.append(box(b0, y_val - half_dy, b1, y_val + half_dy))
            row_segs.sort(key=lambda s: s[0])
            axis1_rows.append(row_segs)

        if any(axis1_rows):
            all_branches.extend(
                _chain_scanline_rows(
                    axis1_rows,
                    poly_travel_guard=poly_guard,
                    density_mm=satin_density,
                    stitch_length_mm=stitch_length_mm,
                    angle_deg=angle_1,
                    satin_mode=True,
                )
            )

        if wide_boxes:
            wide_rot = unary_union(wide_boxes).buffer(0.35, join_style=2).intersection(rot_poly)
            if not wide_rot.is_valid:
                wide_rot = make_valid(wide_rot)
            wide_world = rotate(wide_rot, angle_1, origin=(0.0, 0.0))
            if not wide_world.is_valid:
                wide_world = make_valid(wide_world)
            for wp in _flatten_polys(wide_world):
                if wp.area < 0.4:
                    continue
                wp_comp_list = _apply_pull_compensation(wp, pull_comp_mm=pull_comp_mm * 0.5, angle_deg=angle_2)
                for wpc in wp_comp_list:
                    all_branches.extend(
                        _generate_scanline_branches(
                            wpc,
                            density_mm=satin_density,
                            stitch_length_mm=stitch_length_mm,
                            angle_deg=angle_2,
                            satin_mode=True,
                        )
                    )

    return all_branches


def _travel_path_inside_polygon(
    p_from: tuple[float, float],
    p_to: tuple[float, float],
    poly: Polygon,
    allow_direct: bool = False,
    prep_guard: Any = None,
    cached_rings: list[LineString] | None = None,
) -> list[tuple[float, float]]:
    """Generate a hidden ~2.2 mm running-stitch travel path along inset edge (never scarring finished fill)."""
    d = _dist(p_from, p_to)
    if d <= 0.45:
        return [p_to]

    guard = prep_guard if prep_guard is not None else prep(poly.buffer(0.42, quad_segs=4))
    direct = LineString([p_from, p_to])
    # Allow short in-polygon bridges (<= 8.0 mm, strictly inside poly & never crossing holes) or hidden underlay travel
    # so adjacent Tatami strips don't trigger dozens of unnecessary TRIMs while still preventing long diagonal scars.
    if (d <= 1.8 or allow_direct) and guard.covers(direct):
        n_steps = max(1, int(math.ceil(d / 2.2)))
        return [
            (p_from[0] + (p_to[0] - p_from[0]) * (k / n_steps), p_from[1] + (p_to[1] - p_from[1]) * (k / n_steps))
            for k in range(1, n_steps + 1)
        ]

    pt_from = Point(p_from)
    pt_to = Point(p_to)
    if cached_rings is not None:
        candidates = cached_rings
    else:
        candidates = []
        for inset_d in (-0.38, -0.18):
            g = poly.buffer(inset_d, quad_segs=4, join_style=2)
            if g.is_empty:
                continue
            for subp in _flatten_polys(g):
                candidates.append(LineString(subp.exterior.coords))
                for hole in subp.interiors:
                    candidates.append(LineString(hole.coords))

    best_path: list[tuple[float, float]] | None = None
    best_len = 85.0  # follow inset outer/hole perimeter cleanly (never diagonal across fill) to avoid excess trims
    for ring in candidates:
        total = ring.length
        if total < 1.0:
            continue
        if ring.distance(pt_from) > 1.8 or ring.distance(pt_to) > 1.8:
            continue
        d1 = ring.project(pt_from)
        d2 = ring.project(pt_to)
        fwd_dist = (d2 - d1) % total
        bwd_dist = (d1 - d2) % total
        for arc_len, direction in ((fwd_dist, 1.0), (bwd_dist, -1.0)):
            if arc_len >= best_len:
                continue
            n_steps = max(2, int(math.ceil(arc_len / 2.2)))
            pts: list[tuple[float, float]] = []
            for k in range(1, n_steps):
                pos = (d1 + direction * (arc_len * k / n_steps)) % total
                pt = ring.interpolate(pos)
                pts.append((float(pt.x), float(pt.y)))
            pts.append(p_to)
            path_line = LineString([p_from] + pts)
            if guard.covers(path_line):
                best_len = arc_len
                best_path = pts

    return best_path if best_path is not None else []


def _connect_polygon_subblocks(
    poly: Polygon,
    ordered_subblocks: list[list[tuple[float, float]]],
    trim_distance_mm: float,
    underlay_count: int = 0,
    prep_guard: Any = None,
    cached_rings: list[LineString] | None = None,
    has_tatami_fill: bool = False,
    has_satin_fill: bool = False,
) -> list[list[tuple[float, float]]]:
    """Merge sub-blocks inside the same polygon via hidden perimeter/underlay travel runs (no diagonal scars)."""
    if not ordered_subblocks:
        return []
    if len(ordered_subblocks) == 1:
        return [list(ordered_subblocks[0])]
    merged: list[list[tuple[float, float]]] = [list(ordered_subblocks[0])]
    max_internal_gap = max(trim_distance_mm, 55.0)
    if prep_guard is None:
        prep_guard = prep(poly.buffer(0.42, quad_segs=4))

    track_sewn = has_tatami_fill or has_satin_fill
    # Track already-sewn top-fill blocks so perimeter travel prefers unsewn edges
    sewn_top_lines: list[tuple[tuple[float, float, float, float], LineString]] = []
    if underlay_count == 0 and track_sewn and len(ordered_subblocks[0]) >= 2:
        ln0 = LineString(ordered_subblocks[0])
        sewn_top_lines.append((ln0.bounds, ln0))

    def _sewn_exposed_mm(
        p_start: tuple[float, float],
        travel_pts: list[tuple[float, float]],
        p_end: tuple[float, float],
    ) -> float:
        if not sewn_top_lines:
            return 0.0
        path = [p_start] + list(travel_pts)
        tol = 0.45
        covered = 0.0
        for i in range(len(path) - 1):
            a, b = path[i], path[i + 1]
            seg_len = _dist(a, b)
            if seg_len < 1e-6:
                continue
            mx, my = (a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5
            if _dist((mx, my), p_start) <= 0.55 or _dist((mx, my), p_end) <= 0.55:
                continue
            mp_geom = Point(mx, my)
            for sb, s_line in sewn_top_lines:
                if mx < sb[0] - tol or mx > sb[2] + tol or my < sb[1] - tol or my > sb[3] + tol:
                    continue
                if s_line.distance(mp_geom) <= tol:
                    covered += seg_len
                    break
        return covered

    # Precompute inset perimeter & hole rings once per polygon instead of once per sub-block transition
    if cached_rings is None:
        cached_rings = []
        for inset_d in (-0.38, -0.18):
            g = poly.buffer(inset_d, quad_segs=4, join_style=2)
            if g.is_empty:
                continue
            for subp in _flatten_polys(g):
                cached_rings.append(LineString(subp.exterior.coords))
                for hole in subp.interiors:
                    cached_rings.append(LineString(hole.coords))
        if not cached_rings:
            # Thin outline webs (< 0.7 mm wide) collapse under negative inset; follow the outline boundary itself
            cached_rings.append(LineString(poly.exterior.coords))
            for hole in poly.interiors:
                cached_rings.append(LineString(hole.coords))

    def _best_perimeter_travel(
        p_from: tuple[float, float],
        p_to: tuple[float, float],
        gap: float,
        max_allowed: float,
        max_exposed: float | None,
    ) -> list[tuple[float, float]]:
        if gap <= 0.45:
            return [p_to]
        pt_from = Point(p_from)
        pt_to = Point(p_to)
        best_pts: list[tuple[float, float]] | None = None
        best_score = (1e9, 1e9)
        for ring in cached_rings:
            total = ring.length
            if total < 1.0:
                continue
            if ring.distance(pt_from) > 1.8 or ring.distance(pt_to) > 1.8:
                continue
            d1 = ring.project(pt_from)
            d2 = ring.project(pt_to)
            for arc_len, direction in (((d2 - d1) % total, 1.0), ((d1 - d2) % total, -1.0)):
                if arc_len > max_allowed:
                    continue
                n_steps = max(2, int(math.ceil(arc_len / 2.2)))
                pts: list[tuple[float, float]] = []
                for k in range(1, n_steps):
                    pos = (d1 + direction * (arc_len * k / n_steps)) % total
                    pt = ring.interpolate(pos)
                    pts.append((float(pt.x), float(pt.y)))
                pts.append(p_to)
                if not prep_guard.covers(LineString([p_from] + pts)):
                    continue
                exp = _sewn_exposed_mm(p_from, pts, p_to)
                if max_exposed is not None and exp > max_exposed:
                    continue
                score = (exp, arc_len)
                if score < best_score:
                    best_score = score
                    best_pts = pts
        return best_pts if best_pts is not None else []

    for blk_idx, blk in enumerate(ordered_subblocks[1:], start=1):
        if not blk:
            continue
        cur_end = merged[-1][-1]
        nxt_start = blk[0]
        gap = _dist(cur_end, nxt_start)
        direct_line = LineString([cur_end, nxt_start])
        # Travel BEFORE top fill starts (underlay transitions) will be covered by top stitches
        is_hidden_underlay = blk_idx <= underlay_count
        if gap <= 0.65 or (gap <= 2.2 and prep_guard.covers(direct_line)):
            merged[-1].extend(blk)
        elif gap <= max_internal_gap:
            if not is_hidden_underlay and has_tatami_fill:
                max_allowed = min(16.0, max(6.0, 2.8 * max(0.5, gap)))
                travel = _best_perimeter_travel(cur_end, nxt_start, gap, max_allowed=max_allowed, max_exposed=1.0)
            elif not is_hidden_underlay and has_satin_fill and sewn_top_lines:
                travel = _best_perimeter_travel(cur_end, nxt_start, gap, max_allowed=85.0, max_exposed=None)
            else:
                travel = _travel_path_inside_polygon(
                    cur_end,
                    nxt_start,
                    poly,
                    allow_direct=is_hidden_underlay,
                    prep_guard=prep_guard,
                    cached_rings=cached_rings,
                )
            if travel and len(travel) <= 130:
                merged[-1].extend(travel)
                merged[-1].extend(blk)
            else:
                merged.append(list(blk))
        else:
            merged.append(list(blk))
        if track_sewn and blk_idx >= underlay_count and len(blk) >= 2:
            ln = LineString(blk)
            sewn_top_lines.append((ln.bounds, ln))
    return merged


def _clean_point_sequence(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Enforce micro-stitch filtering (< 0.4 mm) and long-stitch subdivision (> 7.0 mm)."""
    if len(points) < 2:
        return []

    # Step 1: Subdivide any jump/stitch segment > MAX_STITCH_MM (7.0 mm)
    subdivided: list[tuple[float, float]] = [points[0]]
    for p in points[1:]:
        prev = subdivided[-1]
        d = _dist(prev, p)
        if d > MAX_STITCH_MM:
            n_parts = int(math.ceil(d / MAX_STITCH_MM))
            for k in range(1, n_parts + 1):
                t = k / n_parts
                subdivided.append(
                    (prev[0] + (p[0] - prev[0]) * t, prev[1] + (p[1] - prev[1]) * t)
                )
        else:
            subdivided.append(p)

    # Step 2: Preserve sharp corner/row-turn anchors (>= 0.08 mm) while filtering collinear micro-stitches < 0.41 mm
    filtered: list[tuple[float, float]] = [subdivided[0]]
    n_sub = len(subdivided)
    for i in range(1, n_sub):
        p = subdivided[i]
        prev = filtered[-1]
        d = _dist(prev, p)
        if d >= MIN_STITCH_MM:
            filtered.append(p)
        elif d >= 0.08 and i + 1 < n_sub:
            nxt = subdivided[i + 1]
            d_next = _dist(p, nxt)
            if d_next >= 0.08:
                ux1, uy1 = (p[0] - prev[0]) / d, (p[1] - prev[1]) / d
                ux2, uy2 = (nxt[0] - p[0]) / d_next, (nxt[1] - p[1]) / d_next
                if (ux1 * ux2 + uy1 * uy2) < 0.65:
                    filtered.append(p)

    return filtered if len(filtered) >= 2 else []


def _tie_in_points(
    p0: tuple[float, float],
    p1: tuple[float, float],
    perp_mm: float = 0.35,
) -> list[tuple[float, float]]:
    """Create 3 short triangular tie-in stitches (0.5-0.8 mm, inline when perp_mm is small)."""
    d = _dist(p0, p1)
    if d < 1e-6:
        ux, uy = 1.0, 0.0
    else:
        ux, uy = (p1[0] - p0[0]) / d, (p1[1] - p0[1]) / d
    nx, ny = -uy, ux

    return [
        p0,
        (p0[0] + 0.55 * ux + perp_mm * nx, p0[1] + 0.55 * uy + perp_mm * ny),
        (p0[0] + 0.25 * ux - perp_mm * nx, p0[1] + 0.25 * uy - perp_mm * ny),
        (p0[0] + 0.75 * ux, p0[1] + 0.75 * uy),
    ]


def _tie_off_points(
    p_prev: tuple[float, float],
    p_end: tuple[float, float],
    perp_mm: float = 0.35,
) -> list[tuple[float, float]]:
    """Create 3 short triangular tie-off stitches (0.5-0.8 mm, inline when perp_mm is small)."""
    d = _dist(p_prev, p_end)
    if d < 1e-6:
        vx, vy = -1.0, 0.0
    else:
        vx, vy = (p_prev[0] - p_end[0]) / d, (p_prev[1] - p_end[1]) / d
    nx, ny = -vy, vx

    return [
        (p_end[0] + 0.55 * vx + perp_mm * nx, p_end[1] + 0.55 * vy + perp_mm * ny),
        (p_end[0] + 0.25 * vx - perp_mm * nx, p_end[1] + 0.25 * vy - perp_mm * ny),
        (p_end[0] + 0.75 * vx, p_end[1] + 0.75 * vy),
    ]


def _order_blocks_nearest_neighbor(
    blocks: list[list[tuple[float, float]]],
    start_pos: tuple[float, float],
    poly_guard: Any = None,
) -> tuple[list[list[tuple[float, float]]], tuple[float, float]]:
    """Order blocks greedily by nearest entry/exit endpoint (penalizing outside-polygon crossings when guarded)."""
    remaining = [b for b in blocks if b]
    ordered: list[list[tuple[float, float]]] = []
    cur = start_pos
    prep_guard = prep(poly_guard) if poly_guard is not None else None

    while remaining:
        best_idx = 0
        best_rev = False
        best_cost = float("inf")
        for idx, blk in enumerate(remaining):
            d_fwd = _dist(cur, blk[0])
            c_fwd = d_fwd
            if prep_guard is not None and d_fwd > 0.65 and not prep_guard.covers(LineString([cur, blk[0]])):
                c_fwd += 15.0
            if c_fwd < best_cost:
                best_cost = c_fwd
                best_idx = idx
                best_rev = False

            d_rev = _dist(cur, blk[-1])
            c_rev = d_rev
            if prep_guard is not None and d_rev > 0.65 and not prep_guard.covers(LineString([cur, blk[-1]])):
                c_rev += 15.0
            if c_rev < best_cost:
                best_cost = c_rev
                best_idx = idx
                best_rev = True

        chosen = remaining.pop(best_idx)
        if best_rev:
            chosen = list(reversed(chosen))
        ordered.append(chosen)
        cur = chosen[-1]

    return ordered, cur


def _emit_subdivided_jump(
    commands: list[dict[str, Any]],
    p_from: tuple[float, float],
    p_to: tuple[float, float],
    color_idx: int,
) -> None:
    """Emit JUMP steps subdivided to <= 7.0 mm so JEF 8-bit deltas never overflow."""
    d = _dist(p_from, p_to)
    if d <= 1e-6:
        commands.append({"x": p_to[0], "y": p_to[1], "cmd": "JUMP", "color_idx": color_idx})
        return
    n_steps = max(1, int(math.ceil(d / MAX_STITCH_MM)))
    for k in range(1, n_steps + 1):
        t = k / n_steps
        commands.append(
            {
                "x": p_from[0] + (p_to[0] - p_from[0]) * t,
                "y": p_from[1] + (p_to[1] - p_from[1]) * t,
                "cmd": "JUMP",
                "color_idx": color_idx,
            }
        )


def _is_sharp_turn_anchor(
    p_prev: tuple[float, float],
    p_curr: tuple[float, float],
    p_next: tuple[float, float] | None,
    min_turn_mm: float = 0.15,
) -> bool:
    """Return True when p_curr is a >= min_turn_mm corner/row-turn anchor (e.g. 0.25-0.38 mm Tatami row step)."""
    if p_next is None:
        return False
    d1 = _dist(p_prev, p_curr)
    if d1 < min_turn_mm:
        return False
    d2 = _dist(p_curr, p_next)
    if d2 < min_turn_mm:
        return False
    ux1, uy1 = (p_curr[0] - p_prev[0]) / d1, (p_curr[1] - p_prev[1]) / d1
    ux2, uy2 = (p_next[0] - p_curr[0]) / d2, (p_next[1] - p_curr[1]) / d2
    return (ux1 * ux2 + uy1 * uy2) < 0.65


def _emit_stitch_points(
    commands: list[dict[str, Any]],
    pts: list[tuple[float, float]],
    color_idx: int,
    last_stitch_pt: tuple[float, float] | None,
    is_tie: bool = False,
) -> tuple[float, float]:
    """Append points as STITCH commands while filtering collinear micro-stitches (< 0.4 mm) and preserving row-turn anchors."""
    cur = last_stitch_pt
    n_pts = len(pts)
    for i_pt, (px, py) in enumerate(pts):
        if cur is None:
            cmd_obj: dict[str, Any] = {"x": px, "y": py, "cmd": "STITCH", "color_idx": color_idx}
            if is_tie:
                cmd_obj["is_tie"] = True
            commands.append(cmd_obj)
            cur = (px, py)
            continue
        d = _dist(cur, (px, py))
        if d < MIN_STITCH_MM and not is_tie:
            nxt_pt = pts[i_pt + 1] if i_pt + 1 < n_pts else None
            if not _is_sharp_turn_anchor(cur, (px, py), nxt_pt):
                continue
        if d > MAX_STITCH_MM:
            n_parts = int(math.ceil(d / MAX_STITCH_MM))
            for k in range(1, n_parts + 1):
                t = k / n_parts
                nx = cur[0] + (px - cur[0]) * t
                ny = cur[1] + (py - cur[1]) * t
                cmd_obj = {"x": nx, "y": ny, "cmd": "STITCH", "color_idx": color_idx}
                if is_tie:
                    cmd_obj["is_tie"] = True
                commands.append(cmd_obj)
            cur = (px, py)
        else:
            cmd_obj = {"x": px, "y": py, "cmd": "STITCH", "color_idx": color_idx}
            if is_tie:
                cmd_obj["is_tie"] = True
            commands.append(cmd_obj)
            cur = (px, py)
    assert cur is not None
    return cur


def _compile_color_blocks(
    ordered_blocks: list[list[tuple[float, float]]],
    color_idx: int,
    first_design_color: bool,
    current_pos: tuple[float, float],
    trim_distance_mm: float = DEFAULT_TRIM_DISTANCE_MM,
    last_design_color: bool = True,
    short_jump_threshold_mm: float = SHORT_JUMP_THRESHOLD_MM,
    inline_ties: bool = False,
) -> tuple[list[dict[str, Any]], tuple[float, float]]:
    """Compile ordered stitch blocks for one thread color with tie-ins, tie-offs, silent short jumps, and trims."""
    if not ordered_blocks:
        return [], current_pos

    effective_trim_mm = max(2.5, float(trim_distance_mm))
    tie_perp = 0.06 if inline_ties else 0.35
    cmds: list[dict[str, Any]] = []
    pos = current_pos

    # Move from previous color end (or origin (0, 0)) to first point of this color
    first_pt = ordered_blocks[0][0]
    if not first_design_color:
        cmds.append({"x": pos[0], "y": pos[1], "cmd": "COLOR_CHANGE", "color_idx": color_idx})
    if _dist(pos, first_pt) > 0.2:
        _emit_subdivided_jump(cmds, pos, first_pt, color_idx)
        pos = first_pt

    last_stitch_pt: tuple[float, float] | None = None
    in_block = False

    for raw_blk in ordered_blocks:
        blk = _clean_point_sequence(raw_blk)
        if len(blk) < 2:
            continue

        if not in_block:
            # Start of design or immediately after COLOR_CHANGE: emit tie-in
            tie_in = _tie_in_points(blk[0], blk[1], perp_mm=tie_perp)
            last_stitch_pt = _emit_stitch_points(cmds, tie_in, color_idx, last_stitch_pt=None, is_tie=True)
            last_stitch_pt = _emit_stitch_points(cmds, blk[1:], color_idx, last_stitch_pt=last_stitch_pt)
            in_block = True
        else:
            gap = _dist(pos, blk[0])
            if gap >= effective_trim_mm:
                # Real TRIM (only when gap >= 2.5 mm and >= trim_distance_mm): tie-off, TRIM, JUMP, tie-in
                if len(cmds) >= 2:
                    p_prev = (cmds[-2]["x"], cmds[-2]["y"])
                else:
                    p_prev = (pos[0] - 1.0, pos[1])
                tie_off = _tie_off_points(p_prev, pos, perp_mm=tie_perp)
                last_stitch_pt = _emit_stitch_points(cmds, tie_off, color_idx, last_stitch_pt=last_stitch_pt, is_tie=True)
                cmds.append({"x": last_stitch_pt[0], "y": last_stitch_pt[1], "cmd": "TRIM", "color_idx": color_idx})
                _emit_subdivided_jump(cmds, last_stitch_pt, blk[0], color_idx)

                tie_in = _tie_in_points(blk[0], blk[1], perp_mm=tie_perp)
                last_stitch_pt = _emit_stitch_points(cmds, tie_in, color_idx, last_stitch_pt=None, is_tie=True)
                last_stitch_pt = _emit_stitch_points(cmds, blk[1:], color_idx, last_stitch_pt=last_stitch_pt)
            elif gap > short_jump_threshold_mm:
                # Medium jump (threshold < gap < effective_trim_mm): silent JUMP without TRIM or extra ties
                _emit_subdivided_jump(cmds, pos, blk[0], color_idx)
                last_stitch_pt = _emit_stitch_points(cmds, blk, color_idx, last_stitch_pt=None)
            else:
                # Very short gap <= 2.0 mm: connect directly with running stitch
                last_stitch_pt = _emit_stitch_points(cmds, blk, color_idx, last_stitch_pt=last_stitch_pt)

        pos = last_stitch_pt

    # End of color layer: tie-off always; TRIM only at the very end of the design (never adjacent to COLOR_CHANGE)
    if in_block and last_stitch_pt is not None:
        if len(cmds) >= 2:
            p_prev = (cmds[-2]["x"], cmds[-2]["y"])
        else:
            p_prev = (last_stitch_pt[0] - 1.0, last_stitch_pt[1])
        tie_off = _tie_off_points(p_prev, last_stitch_pt, perp_mm=tie_perp)
        last_stitch_pt = _emit_stitch_points(cmds, tie_off, color_idx, last_stitch_pt=last_stitch_pt, is_tie=True)
        if last_design_color:
            cmds.append({"x": last_stitch_pt[0], "y": last_stitch_pt[1], "cmd": "TRIM", "color_idx": color_idx})
        pos = last_stitch_pt

    return cmds, pos


def _analyze_plan_diagnostics(
    objects_meta: list[dict[str, Any]],
    threads_meta: list[dict[str, Any]],
    stats: dict[str, Any],
    hoop: dict[str, Any],
    density_mm: float,
    trim_distance_mm: float,
    min_area_mm2: float,
) -> list[dict[str, Any]]:
    """Inspect a generated stitch plan and emit concise Spanish advisor speech bubbles with 1-click fixes."""
    diags: list[dict[str, Any]] = []
    bbox = stats.get("bbox_mm") or {"min_x": -20.0, "min_y": -20.0, "max_x": 20.0, "max_y": 20.0}

    # 1. Hoop overflow (highest priority)
    if not stats.get("fits_hoop", True):
        fit_w = round(float(hoop["width_mm"]) * 0.94, 1)
        fit_h = round(float(hoop["height_mm"]) * 0.94, 1)
        diags.append(
            {
                "id": "hoop_overflow",
                "severity": "error",
                "title": "El diseño se sale del bastidor",
                "message": (
                    f"Mide {stats['width_mm']:.1f} × {stats['height_mm']:.1f} mm y supera el área útil "
                    f"({hoop['width_mm']} × {hoop['height_mm']} mm). Redúcelo o cambia a un bastidor mayor."
                ),
                "x_mm": 0.0,
                "y_mm": round(float(bbox["min_y"]), 2),
                "object_ids": [],
                "action": {
                    "type": "fit_hoop",
                    "label": "Ajustar al bastidor",
                    "payload": {"width_mm": fit_w, "height_mm": fit_h},
                },
            }
        )

    # 2. Tiny raster text / micro-run cluster
    micro_runs = [
        obj
        for obj in objects_meta
        if obj["stitch_type"] in ("run", "triple_run")
        and obj["area_mm2"] < 6.5
        and (obj["bbox"][3] - obj["bbox"][1]) < 4.5
        and (obj["bbox"][2] - obj["bbox"][0]) < 6.0
    ]
    if len(micro_runs) >= 4:
        micro_runs_sorted = sorted(micro_runs, key=lambda o: o["cy"])
        best_band: list[dict[str, Any]] = []
        for idx_m, anchor in enumerate(micro_runs_sorted):
            band = [o for o in micro_runs_sorted[idx_m:] if abs(o["cy"] - anchor["cy"]) <= 10.0]
            if len(band) > len(best_band):
                best_band = band
        if len(best_band) >= 4:
            avg_h = sum(o["bbox"][3] - o["bbox"][1] for o in best_band) / len(best_band)
            avg_x = sum(o["cx"] for o in best_band) / len(best_band)
            avg_y = sum(o["cy"] for o in best_band) / len(best_band)
            diags.append(
                {
                    "id": "tiny_raster_text",
                    "severity": "warning",
                    "title": f"Micro-texto detectado (~{avg_h:.1f} mm)",
                    "message": (
                        f"Hay {len(best_band)} trazos muy pequeños en pespunte. Si son letras de una imagen, "
                        "bórralas con 1 clic y escríbelas limpias en la Sección 5 (Texto y Monogramas) a 4.5–5 mm."
                    ),
                    "x_mm": round(avg_x, 2),
                    "y_mm": round(avg_y, 2),
                    "object_ids": [o["id"] for o in best_band],
                    "action": {
                        "type": "delete_objects",
                        "label": f"Borrar {len(best_band)} micro-piezas",
                        "payload": {"object_ids": [o["id"] for o in best_band]},
                    },
                }
            )

    # 3. Thin non-outline fill pieces forced to Run
    last_layer_id = threads_meta[-1]["id"] if threads_meta else None
    by_layer_run: dict[str, list[dict[str, Any]]] = {}
    for obj in objects_meta:
        if obj["layer_id"] == last_layer_id and len(threads_meta) >= 2:
            continue
        if obj["stitch_type"] in ("run", "triple_run") and obj["area_mm2"] >= 0.5:
            by_layer_run.setdefault(obj["layer_id"], []).append(obj)
    if by_layer_run:
        top_lid, top_objs = max(by_layer_run.items(), key=lambda kv: len(kv[1]))
        if len(top_objs) >= 3:
            avg_x = sum(o["cx"] for o in top_objs) / len(top_objs)
            avg_y = sum(o["cy"] for o in top_objs) / len(top_objs)
            t_name = top_objs[0]["thread_name"].split("(")[0].strip()
            diags.append(
                {
                    "id": f"thin_fill_run_{top_lid}",
                    "severity": "tip",
                    "title": f"{len(top_objs)} piezas de {t_name} en pespunte",
                    "message": (
                        "Estas piezas quedaron finas y se bordan como línea. Puedes convertirlas a Plumetís "
                        "con más cuerpo (+0.35 mm) para que cubran mejor la tela."
                    ),
                    "x_mm": round(avg_x, 2),
                    "y_mm": round(avg_y, 2),
                    "object_ids": [o["id"] for o in top_objs],
                    "action": {
                        "type": "set_objects_override",
                        "label": "Pasar a Plumetís (+0.35 mm)",
                        "payload": {
                            "object_ids": [o["id"] for o in top_objs],
                            "stitch_mode": "plumetis",
                            "pull_comp_mm": 0.35,
                        },
                    },
                }
            )

    # 4. Excessive trims
    trim_count = int(stats.get("trim_count", 0))
    if trim_count >= 75:
        diags.append(
            {
                "id": "excessive_trims",
                "severity": "warning",
                "title": f"Muchos cortahilos ({trim_count} cortes)",
                "message": (
                    "Demasiados cortes alargan el bordado y dejan nudos atrás. Sube el área mínima a 1.2 mm² "
                    "y el salto sin corte a 5 mm para un resultado más limpio y rápido."
                ),
                "x_mm": round(float(bbox["max_x"]) * 0.72, 2),
                "y_mm": round(float(bbox["min_y"]) * 0.72, 2),
                "object_ids": [],
                "action": {
                    "type": "set_param",
                    "label": "Reducir cortes (1.2 mm² / 5 mm)",
                    "payload": {"min_area_mm2": max(1.2, min_area_mm2), "trim_distance_mm": max(5.0, trim_distance_mm)},
                },
            }
        )

    # 5. Complex dark outline web (Wilcom tip)
    if len(threads_meta) >= 2:
        last_th = threads_meta[-1]
        rgb = last_th.get("rgb", [255, 255, 255])
        lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.7152 * rgb[2]
        if lum < 85.0:
            complex_webs = [
                o
                for o in objects_meta
                if o["layer_id"] == last_th["id"] and o["holes"] >= 15 and o["stitch_type"] == "triple_run"
            ]
            if complex_webs:
                w_obj = max(complex_webs, key=lambda o: o["holes"])
                diags.append(
                    {
                        "id": "complex_outline_web",
                        "severity": "tip",
                        "title": "Contorno negro muy recargado",
                        "message": (
                            f"El contorno tiene {w_obj['holes']} huecos internos en Triple Run (3×). "
                            "En diseños tipo Wilcom queda más limpio como Pespunte fino (1×) o quitando el trazo "
                            "en la Sección 4 si prefieres bloques puros."
                        ),
                        "x_mm": round(w_obj["cx"], 2),
                        "y_mm": round(w_obj["bbox"][1] + 4.0, 2),
                        "object_ids": [w_obj["id"]],
                        "action": {
                            "type": "set_layer_mode",
                            "label": "Probar contorno fino (1×)",
                            "payload": {"layer_id": last_th["id"], "stitch_mode": "run"},
                        },
                    }
                )

    # 6. Overly tight density
    if density_mm < 0.28:
        diags.append(
            {
                "id": "high_density",
                "severity": "warning",
                "title": f"Densidad muy cerrada ({density_mm:.2f} mm)",
                "message": (
                    "Una densidad menor de 0.28 mm puede apelmazar el hilo, fruncir la tela o partir aguja. "
                    "Para hilo #40 en Elna 830 lo ideal es 0.36 mm."
                ),
                "x_mm": 0.0,
                "y_mm": 0.0,
                "object_ids": [],
                "action": {
                    "type": "set_param",
                    "label": "Restaurar densidad 0.36 mm",
                    "payload": {"density_mm": 0.36},
                },
            }
        )

    # Cap at 5 non-overlapping pins
    diags = diags[:5]
    placed: list[tuple[float, float]] = []
    for d in diags:
        px, py = float(d["x_mm"]), float(d["y_mm"])
        for ox, oy in placed:
            if math.hypot(px - ox, py - oy) < 8.0:
                px += 8.5
                py += 4.5
        d["x_mm"] = round(px, 2)
        d["y_mm"] = round(py, 2)
        placed.append((px, py))
    return diags


def _build_unit_orientations(
    unit: dict[str, Any],
    trim_distance_mm: float,
    add_contour: bool,
    contour_type: str,
) -> tuple[list[dict[str, Any]], int, int, int]:
    """Generate physically valid (underlay-before-fill) entry/exit orientations for one polygon unit.

    Orientation 0 is always the canonical geometry-anchored orientation from (min_x, min_y) so
    unrelated pieces separated by mandatory trims stay bit-for-bit deterministic (FASE 1).
    """
    poly = unit["poly"]
    tatami_blks = unit["tatami"]
    if len(tatami_blks) > 1:
        kept_t = [b for b in tatami_blks if len(b) > 2]
        if kept_t:
            tatami_blks = kept_t
    all_raw_blks = unit["underlay"] + tatami_blks + unit["satin"] + unit["run"] + unit["contour"]
    if not all_raw_blks:
        return [], 0, 0, 0

    ub = poly.bounds
    canonical_anchor = (float(ub[0]), float(ub[1]))
    u_guard = poly.buffer(0.42, quad_segs=4) if len(all_raw_blks) > 1 else None
    prep_u_guard = prep(u_guard) if u_guard is not None else None
    cached_rings: list[LineString] | None = None
    if len(all_raw_blks) > 1:
        cached_rings = []
        for inset_d in (-0.38, -0.18):
            g = poly.buffer(inset_d, quad_segs=4, join_style=2)
            if g.is_empty:
                continue
            for subp in _flatten_polys(g):
                cached_rings.append(LineString(subp.exterior.coords))
                for hole in subp.interiors:
                    cached_rings.append(LineString(hole.coords))
        if not cached_rings:
            cached_rings.append(LineString(poly.exterior.coords))
            for hole in poly.interiors:
                cached_rings.append(LineString(hole.coords))

    def _compile_from(anchor_u: tuple[float, float], anchor_fill: tuple[float, float] | None = None) -> tuple[list[list[tuple[float, float]]], int, int, int]:
        ord_u, p1 = _order_blocks_nearest_neighbor(unit["underlay"], anchor_u, poly_guard=u_guard)
        fill_start = anchor_fill if (anchor_fill is not None) else p1
        ord_t, p2 = _order_blocks_nearest_neighbor(tatami_blks, fill_start, poly_guard=u_guard)
        ord_s, p3 = _order_blocks_nearest_neighbor(unit["satin"], p2, poly_guard=u_guard)
        ord_r, p3b = _order_blocks_nearest_neighbor(unit["run"], p3, poly_guard=u_guard)
        ord_c, _ = _order_blocks_nearest_neighbor(unit["contour"], p3b, poly_guard=u_guard)
        subblocks = ord_u + ord_t + ord_s + ord_r + ord_c
        conn = _connect_polygon_subblocks(
            poly,
            subblocks,
            trim_distance_mm=trim_distance_mm,
            underlay_count=len(ord_u),
            prep_guard=prep_u_guard,
            cached_rings=cached_rings,
            has_tatami_fill=bool(tatami_blks),
            has_satin_fill=bool(unit["satin"]),
        )
        t_cnt = 1 if ord_t else 0
        s_cnt = (1 if ord_s else 0) + (1 if (ord_c and add_contour and contour_type == "satin") else 0)
        r_cnt = 1 if ord_r else 0
        return conn, t_cnt, s_cnt, r_cnt

    # Canonical orientation 0 first (guaranteed deterministic fallback)
    conn0, t_cnt, s_cnt, r_cnt = _compile_from(canonical_anchor)
    if not conn0:
        return [], 0, 0, 0

    orientations: list[dict[str, Any]] = []
    seen_keys: set[tuple[float, float, float, float]] = set()

    def _add_candidate(blocks: list[list[tuple[float, float]]]) -> None:
        if not blocks or not blocks[0] or not blocks[-1]:
            return
        entry = blocks[0][0]
        exit_pt = blocks[-1][-1]
        key = (round(entry[0], 1), round(entry[1], 1), round(exit_pt[0], 1), round(exit_pt[1], 1))
        if key in seen_keys:
            return
        seen_keys.add(key)
        orientations.append({"entry": entry, "exit": exit_pt, "blocks": blocks})

    _add_candidate(conn0)

    # Collect up to 4 extremal endpoints of actual stitch blocks in this unit
    endpts: list[tuple[float, float]] = []
    for blk in all_raw_blks:
        if blk:
            endpts.append(blk[0])
            endpts.append(blk[-1])

    extremes: list[tuple[float, float]] = []
    if endpts:
        cand_ext = [
            min(endpts, key=lambda p: p[0]),
            max(endpts, key=lambda p: p[0]),
            min(endpts, key=lambda p: p[1]),
            max(endpts, key=lambda p: p[1]),
        ]
        for pt in cand_ext:
            if all(_dist(pt, ex) > 0.35 for ex in extremes):
                extremes.append(pt)

    # Generate alternative orientations from extremal anchors (always preserving underlay-before-fill)
    for anc in extremes:
        if _dist(anc, canonical_anchor) <= 0.25:
            continue
        c_blks, _, _, _ = _compile_from(anc)
        _add_candidate(c_blks)

    # For pieces with underlay + fill, also try starting the fill at the opposite extreme
    # so the piece can both enter-and-exit near the same side OR pass through end-to-end.
    if unit["underlay"] and (unit["satin"] or tatami_blks) and len(extremes) >= 2:
        # Pick the two farthest extremal points (e.g. stem & tip of a leaf)
        best_pair = (extremes[0], extremes[1])
        best_d = -1.0
        for i_e in range(len(extremes)):
            for j_e in range(i_e + 1, len(extremes)):
                d_e = _dist(extremes[i_e], extremes[j_e])
                if d_e > best_d:
                    best_d = d_e
                    best_pair = (extremes[i_e], extremes[j_e])
        ea, eb = best_pair
        for au, af in ((ea, ea), (eb, eb), (ea, eb), (eb, ea)):
            c_blks, _, _, _ = _compile_from(au, anchor_fill=af)
            _add_candidate(c_blks)

    # For pure single-layer units without underlay or contour (run, triple_run, fine micro-satin),
    # reversing the entire block sequence is physically valid and cleanly swaps entry/exit.
    if not unit["underlay"] and not unit["contour"]:
        for cand in list(orientations):
            rev_blks = [list(reversed(b)) for b in reversed(cand["blocks"])]
            _add_candidate(rev_blks)
        # If this is a single closed loop (e.g. black ring outline), add rotated start/exit variants at its extremes
        if len(conn0) == 1 and len(conn0[0]) >= 6 and _dist(conn0[0][0], conn0[0][-1]) <= 1.0:
            loop_pts = conn0[0][:-1] if _dist(conn0[0][0], conn0[0][-1]) < 1e-4 else list(conn0[0])
            m_lp = len(loop_pts)
            # For bean/triple-run sequences, only rotate at forward step indices (every 3 points) to preserve stitch lock
            step_stride = 3 if (unit["run"] and m_lp >= 9 and _dist(loop_pts[0], loop_pts[2]) < 0.05) else 1
            cand_indices = list(range(0, m_lp, step_stride))
            if cand_indices:
                rot_targets = [
                    min(cand_indices, key=lambda idx: loop_pts[idx][0]),
                    max(cand_indices, key=lambda idx: loop_pts[idx][0]),
                    min(cand_indices, key=lambda idx: loop_pts[idx][1]),
                    max(cand_indices, key=lambda idx: loop_pts[idx][1]),
                ]
                for r_idx in rot_targets:
                    rot_seq = loop_pts[r_idx:] + loop_pts[:r_idx] + [loop_pts[r_idx]]
                    _add_candidate([rot_seq])
                    _add_candidate([list(reversed(rot_seq))])

    if len(orientations) > 1:
        eff_trim = max(2.5, float(trim_distance_mm))
        internal_trims = [
            sum(
                1
                for bk in range(len(o["blocks"]) - 1)
                if _dist(o["blocks"][bk][-1], o["blocks"][bk + 1][0]) >= eff_trim
            )
            for o in orientations
        ]
        min_internal = min(internal_trims)
        orientations = [o for o, c in zip(orientations, internal_trims) if c == min_internal]

    return orientations, t_cnt, s_cnt, r_cnt


def _optimize_color_unit_route(
    units_meta: list[dict[str, Any]],
    start_pos: tuple[float, float],
    trim_distance_mm: float,
    short_jump_threshold_mm: float,
    leftmost_first: bool,
) -> tuple[list[list[tuple[float, float]]], tuple[float, float]]:
    """Order polygon units within one color via Nearest-Neighbor + 2-opt/Or-opt, DP entry/exit, and Closest-Join."""
    m = len(units_meta)
    if m == 0:
        return [], start_pos

    effective_trim = max(2.5, float(trim_distance_mm))
    trim_penalty = 14.0
    jump_penalty = 3.0

    def _cost_for_dist(d: float) -> float:
        if d >= effective_trim:
            return d + trim_penalty
        if d > short_jump_threshold_mm:
            return d + jump_penalty
        return d

    orients_list: list[list[dict[str, Any]]] = [u["orientations"] for u in units_meta]
    polys: list[Polygon] = [u["poly"] for u in units_meta]
    has_fill: list[bool] = [bool(u.get("has_fill", False)) for u in units_meta]
    entry_geoms: list[Any] = []
    for idx_u in range(m):
        if has_fill[idx_u]:
            eg = polys[idx_u].buffer(-0.06, quad_segs=3, join_style=2)
            entry_geoms.append(eg if (not eg.is_empty) else polys[idx_u])
        else:
            entry_geoms.append(None)

    def _closest_join_entry(p_from: tuple[float, float], u_idx: int, target_entry: tuple[float, float]) -> tuple[float, tuple[float, float] | None]:
        """Return (effective_dist, closest_interior_point_or_None) for Closest-Join hidden entry into fill unit."""
        d_direct = _dist(p_from, target_entry)
        if not has_fill[u_idx]:
            return d_direct, None
        eg = entry_geoms[u_idx]
        if eg is None:
            return d_direct, None
        # Fast bbox rejection before exact nearest_points
        bx0, by0, bx1, by1 = eg.bounds
        dx_b = max(0.0, bx0 - p_from[0], p_from[0] - bx1)
        dy_b = max(0.0, by0 - p_from[1], p_from[1] - by1)
        if math.hypot(dx_b, dy_b) >= min(d_direct, effective_trim):
            return d_direct, None
        _, p_near = nearest_points(Point(p_from), eg)
        pt_n = (float(p_near.x), float(p_near.y))
        d_cj = _dist(p_from, pt_n)
        if d_cj < effective_trim and d_cj + 0.35 < d_direct:
            return d_cj, pt_n
        return d_direct, None

    orient_internal_costs: list[list[float]] = []
    for ori in orients_list:
        ic_list: list[float] = []
        for o in ori:
            blks = o["blocks"]
            ic = 0.0
            for bk in range(len(blks) - 1):
                ic += _cost_for_dist(_dist(blks[bk][-1], blks[bk + 1][0]))
            ic_list.append(ic)
        orient_internal_costs.append(ic_list)

    # Single unit fast path
    if m == 1:
        or0 = orients_list[0]
        if leftmost_first or min(_dist(start_pos, o["entry"]) for o in or0) >= effective_trim:
            chosen_idx = min(range(len(or0)), key=lambda idx: (orient_internal_costs[0][idx], idx))
            chosen = or0[chosen_idx]
        else:
            chosen_idx = min(
                range(len(or0)),
                key=lambda idx: orient_internal_costs[0][idx] + _cost_for_dist(_dist(start_pos, or0[idx]["entry"])),
            )
            chosen = or0[chosen_idx]
        return list(chosen["blocks"]), chosen["exit"]

    # Precompute exact orientation-to-orientation transition cost matrices (including Closest-Join!)
    # so Viterbi DP inside 2-opt/Or-opt is pure O(1) array indexing with zero distance recomputation.
    min_pair_cost: list[list[float]] = [[0.0] * m for _ in range(m)]
    min_pair_dist: list[list[float]] = [[0.0] * m for _ in range(m)]
    pair_mat: list[list[list[list[float]]]] = [[[] for _ in range(m)] for _ in range(m)]
    cj_cache: dict[tuple[int, int, int], tuple[float, tuple[float, float] | None]] = {}
    for i in range(m):
        ori = orients_list[i]
        for j in range(m):
            if i == j:
                continue
            orj = orients_list[j]
            best_c = float("inf")
            best_d = float("inf")
            mat_ij: list[list[float]] = []
            eg = entry_geoms[j] if has_fill[j] else None
            eg_bounds = eg.bounds if eg is not None else None
            for pi, oi in enumerate(ori):
                ex = oi["exit"]
                cj_hit: tuple[float, tuple[float, float] | None] | None = None
                if eg is not None and eg_bounds is not None:
                    bx0, by0, bx1, by1 = eg_bounds
                    dx_b = max(0.0, bx0 - ex[0], ex[0] - bx1)
                    dy_b = max(0.0, by0 - ex[1], ex[1] - by1)
                    if math.hypot(dx_b, dy_b) < effective_trim:
                        _, p_near = nearest_points(Point(ex), eg)
                        pt_n = (float(p_near.x), float(p_near.y))
                        d_cj_j = _dist(ex, pt_n)
                        if d_cj_j < effective_trim:
                            cj_hit = (d_cj_j, pt_n)
                            cj_cache[(i, pi, j)] = cj_hit
                row_costs: list[float] = []
                for oj in orj:
                    d_dir = _dist(ex, oj["entry"])
                    d_eff = cj_hit[0] if (cj_hit is not None and cj_hit[0] + 0.35 < d_dir) else d_dir
                    if d_eff < best_d:
                        best_d = d_eff
                    c = _cost_for_dist(d_eff)
                    if c < best_c:
                        best_c = c
                    row_costs.append(c)
                mat_ij.append(row_costs)
            pair_mat[i][j] = mat_ij
            min_pair_cost[i][j] = best_c
            min_pair_dist[i][j] = best_d

    start_or_costs: list[list[float]] = [
        [_cost_for_dist(_closest_join_entry(start_pos, i, o["entry"])[0]) for o in orients_list[i]]
        for i in range(m)
    ]
    start_costs: list[float] = [min(rc) for rc in start_or_costs]
    start_min_dists: list[float] = [
        min(_closest_join_entry(start_pos, i, o["entry"])[0] for o in orients_list[i])
        for i in range(m)
    ]

    # Fast exact Viterbi DP over a given piece order using precomputed pair_mat
    def _dp_evaluate(order: list[int], isolate_mandatory_trims: bool = False) -> tuple[float, list[int]]:
        n_ord = len(order)
        u0 = order[0]
        k0 = len(orients_list[u0])
        ic0 = orient_internal_costs[u0]
        if leftmost_first or (isolate_mandatory_trims and start_min_dists[u0] >= effective_trim):
            dp = [ic0[oi_idx] + 1e-4 * oi_idx for oi_idx in range(k0)]
        else:
            s0 = start_or_costs[u0]
            dp = [s0[oi_idx] + ic0[oi_idx] + 1e-4 * oi_idx for oi_idx in range(k0)]
        backptrs: list[list[int]] = []

        for step in range(1, n_ord):
            prev_u = order[step - 1]
            curr_u = order[step]
            curr_ic = orient_internal_costs[curr_u]
            mat = pair_mat[prev_u][curr_u]
            kp = len(mat)
            kc = len(mat[0])
            if isolate_mandatory_trims and (min_pair_dist[prev_u][curr_u] >= effective_trim):
                # Trim occurs regardless of orientation: decouple curr_u's orientation from prev_u's exit
                best_prev_idx = 0
                best_prev_val = dp[0]
                for pi in range(1, kp):
                    if dp[pi] < best_prev_val:
                        best_prev_val = dp[pi]
                        best_prev_idx = pi
                base_c = best_prev_val + effective_trim + trim_penalty
                new_dp = [base_c + curr_ic[ci] + 1e-4 * ci for ci in range(kc)]
                bp = [best_prev_idx] * kc
            else:
                new_dp = [0.0] * kc
                bp = [0] * kc
                for ci in range(kc):
                    best_val = dp[0] + mat[0][ci]
                    best_pi = 0
                    for pi in range(1, kp):
                        val = dp[pi] + mat[pi][ci]
                        if val < best_val:
                            best_val = val
                            best_pi = pi
                    new_dp[ci] = best_val + curr_ic[ci] + 1e-4 * ci
                    bp[ci] = best_pi
            dp = new_dp
            backptrs.append(bp)

        best_last = 0
        best_last_val = dp[0]
        for idx in range(1, len(dp)):
            if dp[idx] < best_last_val:
                best_last_val = dp[idx]
                best_last = idx
        chosen = [0] * n_ord
        chosen[-1] = best_last
        for step in range(n_ord - 2, -1, -1):
            chosen[step] = backptrs[step][chosen[step + 1]]
        return best_last_val, chosen

    # Step 1: Multi-start Orientation + Closest-Join aware Nearest Neighbor (NN) initial tour
    def _build_nn_tour(first_idx: int) -> list[int]:
        unvisited = set(range(m))
        unvisited.remove(first_idx)
        tour = [first_idx]
        cur_u = first_idx
        if leftmost_first:
            cur_o_idx = 0
        else:
            s0 = start_or_costs[first_idx]
            cur_o_idx = min(range(len(s0)), key=lambda oi: s0[oi])
        while unvisited:
            best_u = -1
            best_c = float("inf")
            best_oi = 0
            pm_cur = pair_mat[cur_u]
            for cand_u in unvisited:
                row = pm_cur[cand_u][cur_o_idx]
                for oi, c in enumerate(row):
                    if c < best_c:
                        best_c = c
                        best_u = cand_u
                        best_oi = oi
            tour.append(best_u)
            unvisited.remove(best_u)
            cur_u = best_u
            cur_o_idx = best_oi
        return tour

    if leftmost_first:
        order = _build_nn_tour(min(range(m), key=lambda idx: units_meta[idx]["min_x"]))
        best_cost, _ = _dp_evaluate(order, isolate_mandatory_trims=False)
    else:
        seed_starts = [min(range(m), key=lambda idx: start_costs[idx])]
        if m >= 6:
            for ext_idx in (
                min(range(m), key=lambda idx: units_meta[idx]["min_x"]),
                max(range(m), key=lambda idx: units_meta[idx]["max_x"]),
                min(range(m), key=lambda idx: units_meta[idx]["min_y"]),
                max(range(m), key=lambda idx: units_meta[idx]["max_y"]),
            ):
                if ext_idx not in seed_starts:
                    seed_starts.append(ext_idx)
        order = _build_nn_tour(seed_starts[0])
        best_cost, _ = _dp_evaluate(order, isolate_mandatory_trims=False)
        for s_idx in seed_starts[1:]:
            cand_tour = _build_nn_tour(s_idx)
            cand_c, _ = _dp_evaluate(cand_tour, isolate_mandatory_trims=False)
            if cand_c + 1e-3 < best_cost:
                order = cand_tour
                best_cost = cand_c

    # Step 2: 2-opt improvement (keep index 0 fixed when leftmost_first so text stays left-to-right)
    start_a = 1 if leftmost_first else 0
    improved = True
    max_passes = 25
    pass_cnt = 0
    while improved and pass_cnt < max_passes:
        improved = False
        pass_cnt += 1
        for a in range(start_a, m - 1):
            for b in range(a + 1, m):
                if m > 12:
                    old_edge = (start_costs[order[a]] if a == 0 else min_pair_cost[order[a - 1]][order[a]])
                    new_edge = (start_costs[order[b]] if a == 0 else min_pair_cost[order[a - 1]][order[b]])
                    if b + 1 < m:
                        old_edge += min_pair_cost[order[b]][order[b + 1]]
                        new_edge += min_pair_cost[order[a]][order[b + 1]]
                    if new_edge > old_edge + 14.0:
                        continue
                cand_order = order[:a] + list(reversed(order[a : b + 1])) + order[b + 1 :]
                cand_cost, _ = _dp_evaluate(cand_order, isolate_mandatory_trims=False)
                if cand_cost + 1e-3 < best_cost:
                    order = cand_order
                    best_cost = cand_cost
                    improved = True
                    break
            if improved:
                break

    # Step 3: Or-opt (single-piece relocation) to clean up stranded pieces missed by 2-opt
    if m <= 120:
        for _ in range(4):
            or_improved = False
            for i in range(start_a, m):
                u_move = order[i]
                prev_u = order[i - 1] if i > 0 else -1
                next_u = order[i + 1] if i + 1 < m else -1
                rem_gain = (
                    (start_costs[u_move] if prev_u < 0 else min_pair_cost[prev_u][u_move])
                    + (min_pair_cost[u_move][next_u] if next_u >= 0 else 0.0)
                    - (
                        (start_costs[next_u] if prev_u < 0 else min_pair_cost[prev_u][next_u])
                        if next_u >= 0
                        else 0.0
                    )
                )
                base_without = order[:i] + order[i + 1 :]
                for j in range(start_a, m):
                    if j == i:
                        continue
                    ins_prev = base_without[j - 1] if j > 0 else -1
                    ins_next = base_without[j] if j < len(base_without) else -1
                    ins_cost = (
                        (start_costs[u_move] if ins_prev < 0 else min_pair_cost[ins_prev][u_move])
                        + (min_pair_cost[u_move][ins_next] if ins_next >= 0 else 0.0)
                        - (
                            (start_costs[ins_next] if ins_prev < 0 else min_pair_cost[ins_prev][ins_next])
                            if ins_next >= 0
                            else 0.0
                        )
                    )
                    if ins_cost > rem_gain + 14.0:
                        continue
                    cand_order = base_without[:j] + [u_move] + base_without[j:]
                    cand_cost, _ = _dp_evaluate(cand_order, isolate_mandatory_trims=False)
                    if cand_cost + 1e-3 < best_cost:
                        order = cand_order
                        best_cost = cand_cost
                        or_improved = True
                        break
                if or_improved:
                    break
            if not or_improved:
                break

    # Step 4: Final Viterbi DP choosing exact optimal entry/exit per piece
    # (decoupling orientations across mandatory-trim gaps so FASE 1 piece isolation holds)
    _, chosen_orients = _dp_evaluate(order, isolate_mandatory_trims=True)

    combined_blocks: list[list[tuple[float, float]]] = []
    final_exit = start_pos
    prev_u_idx = -1
    prev_o_idx = -1
    for step_idx, (u_idx, o_idx) in enumerate(zip(order, chosen_orients)):
        chosen = orients_list[u_idx][o_idx]
        blks = [list(b) for b in chosen["blocks"]]

        # Apply Closest-Join hidden underlay entry ONLY when it avoids a trim/jump and piece has top fill
        if has_fill[u_idx] and blks and blks[0]:
            p_src = final_exit if step_idx > 0 else (None if leftmost_first else start_pos)
            if p_src is not None:
                d_dir = _dist(p_src, blks[0][0])
                cj_hit = cj_cache.get((prev_u_idx, prev_o_idx, u_idx)) if step_idx > 0 else _closest_join_entry(p_src, u_idx, blks[0][0])
                if cj_hit is not None and cj_hit[1] is not None and cj_hit[0] < effective_trim and cj_hit[0] + 0.35 < d_dir:
                    p_enter = cj_hit[1]
                    travel = _travel_path_inside_polygon(
                        p_enter,
                        blks[0][0],
                        polys[u_idx],
                        allow_direct=True,
                    )
                    if travel and len(travel) <= 28:
                        # Prepend hidden underlay travel from p_enter to blks[0][0] (covered by top satin/tatami)
                        blks[0] = [p_enter] + travel[:-1] + blks[0]

        combined_blocks.extend(blks)
        final_exit = blks[-1][-1] if (blks and blks[-1]) else chosen["exit"]
        prev_u_idx = u_idx
        prev_o_idx = o_idx

    return combined_blocks, final_exit


def generate_stitch_plan(
    analysis_result: dict[str, Any],
    active_color_ids: list[str] | None = None,
    hoop_id: str = "140x200",
    density_mm: float = 0.32,
    stitch_length_mm: float = 3.8,
    pull_comp_mm: float = 0.30,
    angle_deg: float = 45.0,
    underlay_enabled: bool = True,
    add_contour: bool = False,
    contour_type: str = "triple",
    satin_width_mm: float = 1.6,
    stitch_mode: str = "auto",
    target_width_mm: float | None = None,
    target_height_mm: float | None = None,
    trim_distance_mm: float = DEFAULT_TRIM_DISTANCE_MM,
    min_area_mm2: float = 0.6,
    layer_overrides: list[dict[str, Any]] | None = None,
    object_overrides: list[dict[str, Any]] | None = None,
    design_offset_x_mm: float = 0.0,
    design_offset_y_mm: float = 0.0,
) -> dict[str, Any]:
    """Run full professional digitizing pipeline with optional per-layer & per-object Wilcom overrides."""
    design_offset_x_mm = max(-150.0, min(150.0, float(design_offset_x_mm)))
    design_offset_y_mm = max(-150.0, min(150.0, float(design_offset_y_mm)))
    width_cache: dict[Any, float] = {}
    density_mm = max(0.18, min(1.20, float(density_mm)))
    stitch_length_mm = max(1.8, min(6.5, float(stitch_length_mm)))
    pull_comp_mm = max(0.0, min(1.0, float(pull_comp_mm)))
    angle_deg = float(angle_deg) % 180.0
    satin_width_mm = max(SATIN_MIN_WIDTH_MM, min(SATIN_MAX_WIDTH_MM, float(satin_width_mm)))
    trim_distance_mm = max(1.5, min(60.0, float(trim_distance_mm)))
    min_area_mm2 = max(0.3, min(5.0, float(min_area_mm2)))
    contour_type = "satin" if contour_type == "satin" else "triple"
    global_stitch_mode = stitch_mode if stitch_mode in ("auto", "plumetis", "tatami", "run", "triple_run") else "auto"
    valid_layer_modes = ("auto", "plumetis", "tatami", "run", "triple_run")
    obj_override_by_id: dict[str, dict[str, Any]] = {
        str(ov["id"]): ov
        for ov in (object_overrides or [])
        if isinstance(ov, dict) and ov.get("id")
    }
    raw_objects_meta: list[dict[str, Any]] = []
    hoop = get_hoop_spec(hoop_id)

    all_layers = analysis_result["color_layers"]
    override_by_id: dict[str, dict[str, Any]] = {
        str(ov["id"]): ov
        for ov in (layer_overrides or [])
        if isinstance(ov, dict) and ov.get("id")
    }

    selected_layers: list[dict[str, Any]] = []
    if override_by_id:
        for lyr in all_layers:
            ov = override_by_id.get(lyr["id"])
            if ov is not None:
                if not ov.get("active", True):
                    continue
                copy_lyr = {**lyr, "polygons": list(lyr["polygons"])}
                ov_code = ov.get("thread_code")
                if ov_code:
                    matched_th = _lookup_thread_by_code(str(ov_code))
                    if matched_th is not None:
                        copy_lyr["thread"] = matched_th
                ov_mode = ov.get("stitch_mode")
                copy_lyr["_override_mode"] = ov_mode if ov_mode in valid_layer_modes else None
                ov_ang = ov.get("angle_deg")
                copy_lyr["_override_angle"] = float(ov_ang) % 180.0 if ov_ang is not None else None
                ov_ord = ov.get("order")
                copy_lyr["_override_order"] = int(ov_ord) if ov_ord is not None else None
                copy_lyr["_offset_x_mm"] = max(-150.0, min(150.0, float(ov.get("offset_x_mm") or 0.0)))
                copy_lyr["_offset_y_mm"] = max(-150.0, min(150.0, float(ov.get("offset_y_mm") or 0.0)))
                selected_layers.append(copy_lyr)
            elif lyr.get("active", True):
                selected_layers.append({**lyr, "polygons": list(lyr["polygons"])})
    elif active_color_ids is not None:
        active_set = set(active_color_ids)
        selected_layers = [{**lyr, "polygons": list(lyr["polygons"])} for lyr in all_layers if lyr["id"] in active_set]
    else:
        selected_layers = [{**lyr, "polygons": list(lyr["polygons"])} for lyr in all_layers if lyr.get("active", True)]

    if not selected_layers:
        raise ValueError("Debes mantener al menos un color activado para generar el picaje.")

    # Rule 1: group identical thread colors ONLY when neither layer carries distinct explicit overrides
    def _has_explicit_override(lyr: dict[str, Any]) -> bool:
        return (
            lyr.get("_override_mode") not in (None, "auto")
            or lyr.get("_override_angle") is not None
            or lyr.get("_override_order") is not None
            or abs(float(lyr.get("_offset_x_mm") or 0.0)) > 1e-4
            or abs(float(lyr.get("_offset_y_mm") or 0.0)) > 1e-4
        )

    merged_layers: list[dict[str, Any]] = []
    merged_by_code: dict[str, dict[str, Any]] = {}
    for lyr in selected_layers:
        code = str(lyr["thread"].get("code", lyr["id"]))
        if _has_explicit_override(lyr):
            merged_layers.append(lyr)
            continue
        if code in merged_by_code:
            merged_by_code[code]["polygons"] = list(merged_by_code[code]["polygons"]) + list(lyr["polygons"])
            merged_by_code[code]["area_mm2"] = merged_by_code[code].get("area_mm2", 0.0) + lyr.get("area_mm2", 0.0)
        else:
            item = {**lyr, "polygons": list(lyr["polygons"])}
            merged_by_code[code] = item
            merged_layers.append(item)

    selected_layers = merged_layers

    def _luminance(lyr: dict[str, Any]) -> float:
        r, g, b = lyr["thread"].get("rgb", (0, 0, 0))
        return 0.2126 * r + 0.7152 * g + 0.0722 * b

    def _layer_is_outline_web(lyr: dict[str, Any]) -> bool:
        polys = lyr.get("polygons") or []
        if not polys:
            return False
        total_a = sum(p.area for p in polys) or 1.0
        web_a = 0.0
        for p in polys:
            sw = _estimate_stroke_width_mm(p, cache=width_cache)
            if _is_thin_outline_web(p, sw):
                web_a += p.area
        return (web_a / total_a) >= 0.60

    has_explicit_order = any(lyr.get("_override_order") is not None for lyr in selected_layers)
    if has_explicit_order:
        selected_layers = sorted(
            selected_layers,
            key=lambda lyr: (
                lyr.get("_override_order") if lyr.get("_override_order") is not None else 9999
            ),
        )
    else:
        # Enclosure-aware automatic Z-order: background quadrants with holes ALWAYS sew before motifs inside them,
        # satin/columns sew next, and thin dark outline webs ALWAYS sew last.
        n_lyr = len(selected_layers)
        hole_unions: list[Any] = []
        is_outline_flags: list[bool] = []
        tiers: list[int] = []
        for lyr in selected_layers:
            polys = lyr.get("polygons") or []
            total_a = sum(p.area for p in polys) or 1.0
            thin_a = 0.0
            tatami_a = 0.0
            weighted_w = 0.0
            holes_list = []
            for p in polys:
                sw = _estimate_stroke_width_mm(p, cache=width_cache)
                weighted_w += sw * p.area
                if _is_thin_outline_web(p, sw) or sw < 1.1:
                    thin_a += p.area
                elif sw > RASTER_AUTO_SATIN_MAX_WIDTH_MM and not _is_true_concentric_ring(p):
                    tatami_a += p.area
                for h in p.interiors:
                    hp = Polygon(h)
                    if hp.area >= TATAMI_CLOSE_HOLE_AREA_MM2:
                        holes_list.append(hp)
            dom_w = weighted_w / total_a
            lum = _luminance(lyr)
            is_web = _layer_is_outline_web(lyr)
            is_outline = is_web or (thin_a / total_a) >= 0.65 or (lum < 85.0 and dom_w < 1.8)
            is_outline_flags.append(is_outline)
            hole_unions.append(unary_union(holes_list) if (holes_list and not is_outline) else None)
            if is_outline:
                tiers.append(2)
            elif tatami_a > 0.0 and (tatami_a / total_a) >= 0.30:
                tiers.append(0)
            else:
                tiers.append(1)

        # Count how many other non-outline layers enclose layer j in their holes
        enclosed_by_count = [0] * n_lyr
        for i in range(n_lyr):
            hu = hole_unions[i]
            if hu is None or hu.is_empty:
                continue
            for j in range(n_lyr):
                if i == j or is_outline_flags[j]:
                    continue
                j_polys = selected_layers[j].get("polygons") or []
                j_area = sum(p.area for p in j_polys) or 1.0
                inter_area = 0.0
                for jp in j_polys:
                    if hu.intersects(jp):
                        inter_area += hu.intersection(jp).area
                if (inter_area / j_area) >= 0.15 or (inter_area >= 12.0 and (inter_area / j_area) >= 0.05):
                    enclosed_by_count[j] += 1

        # Promote enclosing backgrounds into tier 0 so motifs inside their holes always follow them
        for i in range(n_lyr):
            if tiers[i] == 1 and hole_unions[i] is not None and not hole_unions[i].is_empty:
                # Check if it encloses any layer
                if any(
                    i != j and not is_outline_flags[j] and hole_unions[i].intersects(unary_union(selected_layers[j]["polygons"]))
                    for j in range(n_lyr)
                    if selected_layers[j].get("polygons")
                ):
                    tiers[i] = 0

        order_indices = sorted(
            range(n_lyr),
            key=lambda i: (
                tiers[i],
                enclosed_by_count[i],
                -float(selected_layers[i].get("area_mm2", 0.0)) if tiers[i] == 0 else -round(_luminance(selected_layers[i]), 1),
                -float(selected_layers[i].get("area_mm2", 0.0)),
            ),
        )
        selected_layers = [selected_layers[i] for i in order_indices]

    # Compute optional non-destructive polygon rescaling factors in millimeter space
    sx, sy = 1.0, 1.0
    scale_origin = (0.0, 0.0)
    if target_width_mm is not None or target_height_mm is not None:
        all_sel_polys = [p for lyr in selected_layers for p in lyr["polygons"]]
        if all_sel_polys:
            bxs = [b for p in all_sel_polys for b in (p.bounds[0], p.bounds[2])]
            bys = [b for p in all_sel_polys for b in (p.bounds[1], p.bounds[3])]
            orig_w = max(0.5, max(bxs) - min(bxs))
            orig_h = max(0.5, max(bys) - min(bys))
            scale_origin = ((min(bxs) + max(bxs)) * 0.5, (min(bys) + max(bys)) * 0.5)
            if target_width_mm is not None and target_height_mm is not None:
                sx = max(0.05, min(20.0, float(target_width_mm) / orig_w))
                sy = max(0.05, min(20.0, float(target_height_mm) / orig_h))
            elif target_width_mm is not None:
                sx = max(0.05, min(20.0, float(target_width_mm) / orig_w))
                sy = sx
            else:
                sy = max(0.05, min(20.0, float(target_height_mm) / orig_h))
                sx = sy

    all_commands: list[dict[str, Any]] = []
    threads_meta: list[dict[str, Any]] = []
    cur_pos = (0.0, 0.0)
    total_tatami_blocks = 0
    total_satin_blocks = 0
    total_run_blocks = 0
    tatami_layer_seq = 0
    src_min_x = float("inf")
    src_max_x = float("-inf")
    src_min_y = float("inf")
    src_max_y = float("-inf")
    auto_angles = (angle_deg, (angle_deg + 90.0) % 180.0, (angle_deg + 45.0) % 180.0, (angle_deg + 135.0) % 180.0)
    sewn_union: Any = None  # exact footprint of every non-outline fill already sewn (smart knock-out)

    # Precompute dark outline trap zone so fills expand slightly beneath the final outline (prevents white fabric gaps)
    outline_trap_zone: Any = None
    if len(selected_layers) >= 2:
        last_lyr = selected_layers[-1]
        if (
            _luminance(last_lyr) < 85.0
            and _layer_is_outline_web(last_lyr)
            and last_lyr.get("_override_mode") not in ("tatami", "plumetis")
            and global_stitch_mode not in ("tatami", "plumetis")
        ):
            last_scaled: list[Polygon] = []
            for op in last_lyr["polygons"]:
                if abs(sx - 1.0) > 1e-4 or abs(sy - 1.0) > 1e-4:
                    sg = scale(op, xfact=sx, yfact=sy, origin=scale_origin)
                    if not sg.is_valid:
                        sg = make_valid(sg)
                    last_scaled.extend(_flatten_polys(sg))
                else:
                    last_scaled.append(op)
            valid_last = [p if p.is_valid else make_valid(p) for p in last_scaled if p.area > 0]
            if valid_last:
                outline_trap_zone = unary_union(valid_last)

    # Precompute upper solid overlay footprints per layer for Wilcom Remove Overlaps (keep 0.60 mm underlap)
    solid_layer_unions: list[Any] = []
    for j, lyr_j in enumerate(selected_layers):
        ov_m = lyr_j.get("_override_mode")
        eff_m = str(ov_m) if (ov_m in valid_layer_modes and ov_m != "auto") else (
            global_stitch_mode if global_stitch_mode != "auto" else lyr_j.get("stitch_mode", "auto")
        )
        is_last_ow = (
            j == len(selected_layers) - 1
            and _luminance(lyr_j) < 85.0
            and _layer_is_outline_web(lyr_j)
            and ov_m not in ("tatami", "plumetis")
            and global_stitch_mode not in ("tatami", "plumetis")
        )
        if eff_m in ("run", "triple_run") or is_last_ow:
            solid_layer_unions.append(None)
            continue
        lx_j = float(lyr_j.get("_offset_x_mm") or 0.0)
        ly_j = float(lyr_j.get("_offset_y_mm") or 0.0)
        j_polys: list[Polygon] = []
        for op in lyr_j.get("polygons", []):
            sg = scale(op, xfact=sx, yfact=sy, origin=scale_origin) if (abs(sx - 1.0) > 1e-4 or abs(sy - 1.0) > 1e-4) else op
            if abs(lx_j) > 1e-4 or abs(ly_j) > 1e-4:
                sg = translate(sg, xoff=lx_j, yoff=ly_j)
            if not sg.is_valid:
                sg = make_valid(sg)
            j_polys.extend([q for q in _flatten_polys(sg) if q.area > 0])
        solid_layer_unions.append(unary_union(j_polys) if j_polys else None)

    upper_overlay_zones: list[Any] = []
    for i_uz in range(len(selected_layers)):
        above = [u for u in solid_layer_unions[i_uz + 1 :] if u is not None and not u.is_empty]
        if above:
            er = unary_union(above).buffer(-0.60, quad_segs=3, join_style=2)
            if not er.is_empty and not er.is_valid:
                er = make_valid(er)
            upper_overlay_zones.append(er if not er.is_empty else None)
        else:
            upper_overlay_zones.append(None)

    for color_idx, layer in enumerate(selected_layers):
        ov_mode = layer.get("_override_mode")
        if ov_mode in valid_layer_modes and ov_mode != "auto":
            layer_mode = str(ov_mode)
        else:
            layer_mode = global_stitch_mode if global_stitch_mode != "auto" else layer.get("stitch_mode", "auto")

        ov_angle = layer.get("_override_angle")
        if ov_angle is not None:
            layer_angle = float(ov_angle) % 180.0
        else:
            layer_angle = auto_angles[tatami_layer_seq % len(auto_angles)]

        is_text_source = (analysis_result.get("source_type") == "text") or bool(layer.get("font_id"))
        is_last_dark_outline = (color_idx == len(selected_layers) - 1) and (_luminance(layer) < 85.0)
        is_run_layer = layer_mode in ("run", "triple_run")

        # Build per-polygon units so each shape finishes its underlay + fill/satin before moving on
        polygon_units: list[dict[str, Any]] = []

        # Rescale polygons in mm (every re-size re-runs the whole geometric engine)
        scaled_polys: list[Polygon] = []
        for orig_poly in layer["polygons"]:
            if abs(sx - 1.0) > 1e-4 or abs(sy - 1.0) > 1e-4:
                scaled_geom = scale(orig_poly, xfact=sx, yfact=sy, origin=scale_origin)
                if not scaled_geom.is_valid:
                    scaled_geom = make_valid(scaled_geom)
                scaled_polys.extend(_flatten_polys(scaled_geom))
            else:
                scaled_polys.append(orig_poly)

        # Accumulate bbox of scaled source polygons (before per-layer move, pull_comp, underlay, or object overrides)
        src_area_thresh = min(0.3, min_area_mm2) if is_text_source else min_area_mm2
        src_candidates = [p for p in scaled_polys if p.area >= src_area_thresh]
        if not src_candidates:
            src_candidates = [p for p in scaled_polys if p.area > 0]
        for sp in src_candidates:
            sb0, sb1, sb2, sb3 = sp.bounds
            if sb0 < src_min_x:
                src_min_x = sb0
            if sb1 < src_min_y:
                src_min_y = sb1
            if sb2 > src_max_x:
                src_max_x = sb2
            if sb3 > src_max_y:
                src_max_y = sb3

        lx_off = float(layer.get("_offset_x_mm") or 0.0)
        ly_off = float(layer.get("_offset_y_mm") or 0.0)
        if abs(lx_off) > 1e-4 or abs(ly_off) > 1e-4:
            scaled_polys = [translate(p, xoff=lx_off, yoff=ly_off) for p in scaled_polys]

        layer_was_outline_trapped = (
            not is_text_source
            and not is_run_layer
            and not is_last_dark_outline
            and outline_trap_zone is not None
            and not outline_trap_zone.is_empty
        )
        if layer_was_outline_trapped:
            trapped_scaled: list[Polygon] = []
            for p in scaled_polys:
                pv = p if p.is_valid else make_valid(p)
                sw0 = _estimate_stroke_width_mm(pv, cache=width_cache)
                if not _is_thin_outline_web(pv, sw0):
                    ext_trap = pv.buffer(0.18, quad_segs=3, join_style=2).intersection(outline_trap_zone)
                    if not ext_trap.is_empty:
                        merged_p = unary_union([pv, ext_trap])
                        if not merged_p.is_valid:
                            merged_p = make_valid(merged_p)
                        trapped_scaled.extend(_flatten_polys(merged_p))
                        continue
                trapped_scaled.append(pv)
            scaled_polys = trapped_scaled

        if not is_text_source:
            # Consolidation: fuse touching / overlapping regions without closing interior holes
            fused = unary_union([p if p.is_valid else make_valid(p) for p in scaled_polys if p.area > 0])
            scaled_polys = [q for q in _flatten_polys(fused) if not q.is_empty] or scaled_polys
            # Hygiene: drop specks < min_area_mm2 unless nothing else of this colour remains
            kept = [p for p in scaled_polys if p.area >= min_area_mm2]
            if not kept:
                kept = sorted([p for p in scaled_polys if p.area >= 0.25], key=lambda p: -p.area)[:1]
            scaled_polys = kept
        else:
            scaled_polys = [p for p in scaled_polys if p.area >= min(0.3, min_area_mm2)]

        # Smart knock-out with 0.25-0.30 mm color-to-color seam trapping; NEVER knock out run modes or thin outline webs
        knockout_polys: list[Polygon] = []
        if (
            sewn_union is not None
            and not sewn_union.is_empty
            and scaled_polys
            and not is_last_dark_outline
            and not is_run_layer
            and not is_text_source
        ):
            min_keep = min(0.3, min_area_mm2) if is_text_source else min_area_mm2
            sewn_inner = sewn_union.buffer(-0.30, quad_segs=3, join_style=2)
            if not sewn_inner.is_empty and not sewn_inner.is_valid:
                sewn_inner = make_valid(sewn_inner)
            knocked: list[Polygon] = []
            for p in scaled_polys:
                pv = p if p.is_valid else make_valid(p)
                sw = _estimate_stroke_width_mm(pv, cache=width_cache)
                if sw < 1.2 or _is_thin_outline_web(pv, sw):
                    knocked.append(pv)
                    continue
                # Expand by 0.25 mm ONLY where this shape touches previously sewn thread (never bloats outer silhouette)
                if not is_text_source:
                    seam_trap = pv.buffer(0.25, quad_segs=3, join_style=2).intersection(sewn_union)
                    if not seam_trap.is_empty:
                        trapped = unary_union([pv, seam_trap])
                        if not trapped.is_valid:
                            trapped = make_valid(trapped)
                        pv = trapped
                diff = pv if sewn_inner.is_empty else pv.difference(sewn_inner)
                if diff.is_empty:
                    continue
                diff = diff.buffer(-0.12, quad_segs=3, join_style=2).buffer(0.12, quad_segs=3, join_style=2)  # drop slivers
                if not diff.is_empty and not sewn_inner.is_empty:
                    if not diff.is_valid:
                        diff = make_valid(diff)
                    diff = diff.difference(sewn_inner)
                if diff.is_empty:
                    continue
                for q in _flatten_polys(diff):
                    if q.area >= min_keep:
                        knocked.append(q)
                        knockout_polys.append(q)
            scaled_polys = knocked
        elif not is_run_layer:
            knockout_polys = [
                p
                for p in scaled_polys
                if (sw := _estimate_stroke_width_mm(p, cache=width_cache)) >= 1.5 and not _is_thin_outline_web(p, sw)
            ]

        if knockout_polys and not is_last_dark_outline and not is_run_layer:
            layer_footprint = unary_union([p if p.is_valid else make_valid(p) for p in knockout_polys])
            if not layer_footprint.is_empty:
                sewn_union = layer_footprint if sewn_union is None else unary_union([sewn_union, layer_footprint])

        layer_is_tatami_dominant = False
        if not is_text_source and layer_mode == "auto" and scaled_polys:
            total_layer_area = sum(p.area for p in scaled_polys)
            tatami_layer_area = sum(
                p.area
                for p in scaled_polys
                if _estimate_stroke_width_mm(p, cache=width_cache) > RASTER_AUTO_SATIN_MAX_WIDTH_MM
                and not _is_true_concentric_ring(p)
            )
            layer_is_tatami_dominant = total_layer_area > 0.0 and (tatami_layer_area / total_layer_area) >= 0.55

        # Deterministic ordering so per-object IDs remain stable across re-digitizes
        scaled_polys = sorted(
            scaled_polys,
            key=lambda p: (round(p.bounds[0], 1), round(p.bounds[1], 1), -round(p.area, 1)),
        )

        layer_used_tatami = False
        pending_layer_objs: list[dict[str, Any]] = []
        for poly_idx, raw_poly in enumerate(scaled_polys):
            obj_id = f"{layer['id']}__o{poly_idx}"
            o_ov = obj_override_by_id.get(obj_id)
            if o_ov and o_ov.get("deleted"):
                continue

            has_obj_override = bool(o_ov)
            ov_o_mode = o_ov.get("stitch_mode") if o_ov else None
            obj_mode = ov_o_mode if (ov_o_mode in valid_layer_modes and ov_o_mode != "auto") else layer_mode
            obj_angle = (
                float(o_ov["angle_deg"]) % 180.0
                if (o_ov and o_ov.get("angle_deg") is not None)
                else layer_angle
            )
            obj_density = (
                max(0.18, min(1.20, float(o_ov["density_mm"])))
                if (o_ov and o_ov.get("density_mm") is not None)
                else density_mm
            )
            obj_pull = (
                max(0.0, min(1.0, float(o_ov["pull_comp_mm"])))
                if (o_ov and o_ov.get("pull_comp_mm") is not None)
                else pull_comp_mm
            )
            obj_underlay = (
                bool(o_ov["underlay_enabled"])
                if (o_ov and o_ov.get("underlay_enabled") is not None)
                else underlay_enabled
            )

            stroke_w = _estimate_stroke_width_mm(raw_poly, cache=width_cache)
            obj_stitch_type: str | None = None
            unit_added = False

            if obj_mode == "run":
                r_blks = _generate_single_run_blocks(raw_poly, stitch_length_mm=stitch_length_mm)
                if r_blks:
                    polygon_units.append(
                        {"poly": raw_poly, "underlay": [], "tatami": [], "satin": [], "run": r_blks, "contour": []}
                    )
                    obj_stitch_type = "run"
                    unit_added = True
            elif obj_mode == "triple_run":
                r_blks = _generate_triple_run_blocks(raw_poly, stitch_length_mm=stitch_length_mm)
                if r_blks:
                    polygon_units.append(
                        {"poly": raw_poly, "underlay": [], "tatami": [], "satin": [], "run": r_blks, "contour": []}
                    )
                    obj_stitch_type = "triple_run"
                    unit_added = True
            elif obj_mode == "auto" and (
                (is_last_dark_outline and (_is_thin_outline_web(raw_poly, stroke_w) or (raw_poly.area < 8.5 and stroke_w <= 1.85)))
                or (
                    not is_text_source
                    and not is_last_dark_outline
                    and _is_thin_outline_web(raw_poly, stroke_w)
                    and stroke_w < 0.70
                )
                or (
                    not is_text_source
                    and stroke_w < 0.55
                    and raw_poly.area < 25.0
                    and (
                        (raw_poly.length * raw_poly.length) / (4.0 * math.pi * max(1e-6, raw_poly.area)) >= 2.6
                        or raw_poly.area < 0.45
                    )
                )
            ):
                # Tiny 2-3 mm micro-letters/accents stay crisp with 1x single run; full outlines use Bean Stitch (3x)
                if raw_poly.area < 5.5 and raw_poly.length < 22.0:
                    r_blks = _generate_single_run_blocks(raw_poly, stitch_length_mm=min(1.8, stitch_length_mm))
                    obj_stitch_type = "run"
                else:
                    r_blks = _generate_triple_run_blocks(raw_poly, stitch_length_mm=stitch_length_mm)
                    obj_stitch_type = "triple_run"
                if r_blks:
                    polygon_units.append(
                        {
                            "poly": raw_poly,
                            "underlay": [],
                            "tatami": [],
                            "satin": [],
                            "run": r_blks,
                            "contour": [],
                        }
                    )
                    unit_added = True
            else:
                # Complex multi-hole or deeply branched raster artwork (e.g. striped tiger face) sews much cleaner
                # and with far fewer cuts as unified Tatami instead of fragmented multi-branch Voronoi satin.
                is_concentric_ring = _is_true_concentric_ring(raw_poly)
                isoperimetric_ratio = (raw_poly.length * raw_poly.length) / max(1.0, 4.0 * math.pi * raw_poly.area)
                is_complex_holed_artwork = (
                    not is_text_source
                    and raw_poly.area >= 45.0
                    and not is_concentric_ring
                    and (len(raw_poly.interiors) >= 3 or (raw_poly.area >= 60.0 and isoperimetric_ratio > 12.0))
                )
                if obj_mode == "plumetis":
                    use_plumetis = True
                elif obj_mode == "tatami":
                    use_plumetis = False
                elif is_text_source:
                    use_plumetis = stroke_w <= SATIN_MAX_WIDTH_MM or _is_plumetis_polygon(raw_poly, is_text_source=True)
                elif is_concentric_ring:
                    use_plumetis = True
                elif is_complex_holed_artwork:
                    use_plumetis = False
                elif layer_is_tatami_dominant:
                    use_plumetis = stroke_w < 1.5
                else:
                    use_plumetis = stroke_w <= RASTER_AUTO_SATIN_MAX_WIDTH_MM
                if use_plumetis:
                    is_fine_satin = stroke_w <= 2.2
                    if obj_underlay:
                        if is_fine_satin:
                            # Center-run underlay for fine Satin (1.2-2.2 mm)
                            u_blks = _generate_center_run_underlay(raw_poly) if stroke_w >= 1.2 else []
                        else:
                            # Edge-run underlay for wide Satin (> 2.2 mm)
                            u_blks = _generate_plumetis_underlay(raw_poly)
                    else:
                        u_blks = []
                    has_manual_pull = bool(o_ov and o_ov.get("pull_comp_mm") is not None)
                    has_manual_density = bool(o_ov and o_ov.get("density_mm") is not None)
                    has_manual_angle = bool(o_ov and o_ov.get("angle_deg") is not None)
                    if has_manual_pull:
                        eff_density = obj_density
                        eff_pull = obj_pull
                    elif stroke_w < 1.2:
                        # Wilcom Micro-Satin (p50=0.78 mm, p90=1.08 mm): plump fill without underlay
                        eff_density = max(0.38, obj_density)
                        eff_pull = min(0.26, max(0.18, obj_pull)) if obj_pull > 0.0 else 0.0
                    elif stroke_w < 1.8:
                        eff_density = max(0.42, obj_density)
                        eff_pull = min(0.20, max(0.10, obj_pull * 0.5)) if obj_pull > 0.0 else 0.0
                    else:
                        eff_density = obj_density
                        eff_pull = min(0.30, max(0.20, obj_pull)) if obj_pull > 0.0 else 0.0
                    if has_manual_density:
                        eff_density = obj_density
                    if has_manual_pull:
                        eff_pull = obj_pull
                    if layer_was_outline_trapped and not has_manual_pull:
                        eff_pull = min(0.12, eff_pull)
                    f_blks = _generate_plumetis_branches(
                        raw_poly,
                        density_mm=eff_density,
                        stitch_length_mm=stitch_length_mm,
                        pull_comp_mm=eff_pull,
                        directional=DIRECTIONAL_SATIN_ENABLED,
                        fine_satin=(stroke_w < 1.8),
                        width_cache=width_cache,
                        forced_angle_deg=(obj_angle if has_manual_angle else None),
                    )
                    c_blks = (
                        _generate_contour_blocks(
                            raw_poly,
                            contour_type=contour_type,
                            satin_width_mm=satin_width_mm,
                            density_mm=obj_density,
                        )
                        if add_contour
                        else []
                    )
                    if f_blks or c_blks:
                        polygon_units.append(
                            {
                                "poly": raw_poly,
                                "underlay": u_blks,
                                "tatami": [],
                                "satin": f_blks,
                                "run": [],
                                "contour": c_blks,
                            }
                        )
                        obj_stitch_type = "plumetis"
                        unit_added = True
                    else:
                        r_fb = _generate_triple_run_blocks(raw_poly, stitch_length_mm=stitch_length_mm)
                        if r_fb:
                            polygon_units.append(
                                {
                                    "poly": raw_poly,
                                    "underlay": [],
                                    "tatami": [],
                                    "satin": [],
                                    "run": r_fb,
                                    "contour": [],
                                }
                            )
                            obj_stitch_type = "triple_run"
                            unit_added = True
                else:
                    # Remove Overlaps: punch upper solid layers out of lower Tatami (keeping 0.60 mm underlap)
                    tatami_targets = [raw_poly]
                    uz = upper_overlay_zones[color_idx]
                    if not is_text_source and uz is not None and not uz.is_empty:
                        ko_t = raw_poly.difference(uz)
                        if not ko_t.is_empty:
                            if not ko_t.is_valid:
                                ko_t = make_valid(ko_t)
                            ko_t = ko_t.buffer(-0.10, quad_segs=2, join_style=2).buffer(0.10, quad_segs=2, join_style=2)
                            if not ko_t.is_valid:
                                ko_t = make_valid(ko_t)
                        if ko_t.is_empty:
                            tatami_targets = []
                        elif ko_t.area < raw_poly.area - 0.5:
                            tatami_targets = [q for q in _flatten_polys(ko_t) if q.area >= min_area_mm2]
                    if not tatami_targets:
                        continue

                    # Smart Auto-Angle for elongated Tatami shapes (petals, sails, long panels)
                    tatami_angle = obj_angle
                    if ov_angle is None and not (o_ov and o_ov.get("angle_deg") is not None) and raw_poly.area >= 12.0:
                        rect_t = raw_poly.minimum_rotated_rectangle
                        rc_t = list(rect_t.exterior.coords)
                        if len(rc_t) >= 4:
                            d1_t = _dist(rc_t[0], rc_t[1])
                            d2_t = _dist(rc_t[1], rc_t[2])
                            if max(d1_t, d2_t) >= 2.2 * max(0.1, min(d1_t, d2_t)):
                                a_t, b_t = (rc_t[0], rc_t[1]) if d1_t >= d2_t else (rc_t[1], rc_t[2])
                                tatami_angle = math.degrees(math.atan2(b_t[1] - a_t[1], b_t[0] - a_t[0])) % 180.0

                    layer_used_tatami = True
                    if o_ov and o_ov.get("pull_comp_mm") is not None:
                        tatami_pull = obj_pull
                    else:
                        tatami_pull = (
                            min(TATAMI_PULL_MAX_MM, max(TATAMI_PULL_MIN_MM, obj_pull))
                            if obj_pull > 0.0
                            else 0.0
                        )
                    for t_src in tatami_targets:
                        # Close tiny pinholes only on genuine solid Tatami fills (NEVER on dark outlines or thin webs)
                        if not is_text_source and not is_last_dark_outline and stroke_w >= 2.5:
                            tatami_base = _close_small_tatami_holes(t_src, width_cache=width_cache)
                        else:
                            tatami_base = t_src
                        comp_polys = _apply_pull_compensation(
                            tatami_base,
                            pull_comp_mm=tatami_pull,
                            angle_deg=tatami_angle,
                        )
                        for poly in comp_polys:
                            u_blks = _generate_underlay_blocks(poly, angle_deg=tatami_angle) if obj_underlay else []
                            f_blks = _generate_scanline_branches(
                                poly,
                                density_mm=obj_density,
                                stitch_length_mm=stitch_length_mm,
                                angle_deg=tatami_angle,
                            )
                            c_blks = (
                                _generate_contour_blocks(
                                    poly,
                                    contour_type=contour_type,
                                    satin_width_mm=satin_width_mm,
                                    density_mm=obj_density,
                                )
                                if add_contour
                                else []
                            )
                            if f_blks or c_blks:
                                polygon_units.append(
                                    {
                                        "poly": poly,
                                        "underlay": u_blks,
                                        "tatami": f_blks,
                                        "satin": [],
                                        "run": [],
                                        "contour": c_blks,
                                    }
                                )
                                obj_stitch_type = "tatami"
                                unit_added = True

            if unit_added and obj_stitch_type is not None:
                ext_simp = raw_poly.exterior.simplify(0.25, preserve_topology=False)
                outline_coords = list(ext_simp.coords)
                if len(outline_coords) > 44:
                    step_o = max(1, len(outline_coords) // 42)
                    outline_coords = outline_coords[::step_o]
                    if outline_coords[0] != outline_coords[-1]:
                        outline_coords.append(outline_coords[0])
                b = raw_poly.bounds
                pending_layer_objs.append(
                    {
                        "id": obj_id,
                        "layer_id": layer["id"],
                        "thread_code": layer["thread"]["code"],
                        "thread_name": layer["thread"]["name"],
                        "hex": layer["thread"]["hex"],
                        "stitch_type": obj_stitch_type,
                        "area_mm2": round(float(raw_poly.area), 2),
                        "stroke_w_mm": round(float(stroke_w), 2),
                        "holes": len(raw_poly.interiors),
                        "bbox": [float(b[0]), float(b[1]), float(b[2]), float(b[3])],
                        "cx": float(raw_poly.centroid.x),
                        "cy": float(raw_poly.centroid.y),
                        "outline": [(float(x), float(y)) for x, y in outline_coords],
                        "has_override": has_obj_override,
                    }
                )

        if not polygon_units:
            continue
        if layer_used_tatami and ov_angle is None:
            tatami_layer_seq += 1

        # Build physically valid entry/exit orientations per piece, then optimize piece order &
        # entry/exit via Nearest-Neighbor + 2-opt/Or-opt + Viterbi DP within this color layer.
        layer_tatami_cnt = 0
        layer_satin_cnt = 0
        layer_run_cnt = 0
        units_with_orients: list[dict[str, Any]] = []
        for unit in polygon_units:
            orients, t_cnt, s_cnt, r_cnt = _build_unit_orientations(
                unit,
                trim_distance_mm=trim_distance_mm,
                add_contour=add_contour,
                contour_type=contour_type,
            )
            if not orients:
                continue
            layer_tatami_cnt += t_cnt
            layer_satin_cnt += s_cnt
            layer_run_cnt += r_cnt
            # If a pure-run (no-underlay, no-contour) outline web split into multiple disconnected
            # sub-blocks, route each disconnected sub-block independently so NN + 2-opt can interleave
            # neighboring outline pieces instead of jumping back and forth across the entire design.
            if (
                not unit["underlay"]
                and not unit["contour"]
                and not unit["tatami"]
                and not unit["satin"]
                and len(orients[0]["blocks"]) > 1
            ):
                for sub_blk in orients[0]["blocks"]:
                    if len(sub_blk) < 2:
                        continue
                    xs_b = [pt[0] for pt in sub_blk]
                    ys_b = [pt[1] for pt in sub_blk]
                    sub_orients = [
                        {"entry": sub_blk[0], "exit": sub_blk[-1], "blocks": [sub_blk]},
                    ]
                    rev_sub = list(reversed(sub_blk))
                    if _dist(sub_blk[0], sub_blk[-1]) > 0.25:
                        sub_orients.append({"entry": rev_sub[0], "exit": rev_sub[-1], "blocks": [rev_sub]})
                    units_with_orients.append(
                        {
                            "orientations": sub_orients,
                            "poly": unit["poly"],
                            "has_fill": False,
                            "min_x": float(min(xs_b)),
                            "max_x": float(max(xs_b)),
                            "min_y": float(min(ys_b)),
                            "max_y": float(max(ys_b)),
                        }
                    )
            else:
                ub = unit["poly"].bounds
                units_with_orients.append(
                    {
                        "orientations": orients,
                        "poly": unit["poly"],
                        "has_fill": bool(unit["satin"] or unit["tatami"]),
                        "min_x": float(ub[0]),
                        "max_x": float(ub[2]),
                        "min_y": float(ub[1]),
                        "max_y": float(ub[3]),
                    }
                )

        if not units_with_orients:
            continue

        is_pure_run_layer = (layer_tatami_cnt == 0 and layer_satin_cnt == 0 and layer_run_cnt > 0)
        layer_short_jump = 0.65 if is_pure_run_layer else SHORT_JUMP_THRESHOLD_MM
        leftmost_first = _dist(cur_pos, (0.0, 0.0)) < 1e-3 and len(units_with_orients) > 1
        combined_blocks, _ = _optimize_color_unit_route(
            units_with_orients,
            start_pos=cur_pos,
            trim_distance_mm=trim_distance_mm,
            short_jump_threshold_mm=layer_short_jump,
            leftmost_first=leftmost_first,
        )

        if not combined_blocks:
            continue

        actual_color_idx = len(threads_meta)
        color_cmds, next_pos = _compile_color_blocks(
            combined_blocks,
            color_idx=actual_color_idx,
            first_design_color=(actual_color_idx == 0),
            current_pos=cur_pos,
            trim_distance_mm=max(trim_distance_mm, 2.5),
            last_design_color=(color_idx == len(selected_layers) - 1),
            short_jump_threshold_mm=layer_short_jump,
            inline_ties=is_pure_run_layer,
        )
        stitch_cnt = sum(1 for c in color_cmds if c["cmd"] == "STITCH")
        # Always preserve user-enabled colors that have stitches (noise filtering applies only to < min_area_mm2)
        if stitch_cnt == 0:
            continue

        cur_pos = next_pos
        total_tatami_blocks += layer_tatami_cnt
        total_satin_blocks += layer_satin_cnt
        total_run_blocks += layer_run_cnt

        if color_cmds:
            all_commands.extend(color_cmds)
            for om in pending_layer_objs:
                om["color_idx"] = actual_color_idx
                raw_objects_meta.append(om)
            threads_meta.append(
                {
                    "color_idx": actual_color_idx,
                    "id": layer["id"],
                    "code": layer["thread"]["code"],
                    "name": layer["thread"]["name"],
                    "rgb": layer["thread"]["rgb"],
                    "hex": layer["thread"]["hex"],
                    "jef_index": layer["thread"]["jef_index"],
                    "stitch_count": stitch_cnt,
                    "tatami_blocks": layer_tatami_cnt,
                    "satin_blocks": layer_satin_cnt,
                    "run_blocks": layer_run_cnt,
                }
            )

    if not all_commands:
        raise ValueError("No se pudieron generar puntadas con los parámetros actuales.")

    all_commands.append({"x": cur_pos[0], "y": cur_pos[1], "cmd": "END", "color_idx": max(0, len(threads_meta) - 1)})

    # Center design at (0, 0) using scaled source polygon bbox (before pull_comp / underlay / object overrides),
    # shifted by requested (design_offset_x_mm, design_offset_y_mm)
    stitch_only_pts = [c for c in all_commands if c["cmd"] == "STITCH"]
    xs = [c["x"] for c in stitch_only_pts]
    ys = [c["y"] for c in stitch_only_pts]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    if src_min_x <= src_max_x and src_min_y <= src_max_y:
        cx = (src_min_x + src_max_x) * 0.5 - design_offset_x_mm
        cy = (src_min_y + src_max_y) * 0.5 - design_offset_y_mm
    else:
        cx = (min_x + max_x) * 0.5 - design_offset_x_mm
        cy = (min_y + max_y) * 0.5 - design_offset_y_mm

    for c in all_commands:
        c["x"] = round(c["x"] - cx, 3)
        c["y"] = round(c["y"] - cy, 3)

    objects_meta: list[dict[str, Any]] = []
    for om in raw_objects_meta:
        b0, b1, b2, b3 = om["bbox"]
        objects_meta.append(
            {
                "id": om["id"],
                "layer_id": om["layer_id"],
                "color_idx": om["color_idx"],
                "thread_code": om["thread_code"],
                "thread_name": om["thread_name"],
                "hex": om["hex"],
                "stitch_type": om["stitch_type"],
                "area_mm2": om["area_mm2"],
                "stroke_w_mm": om["stroke_w_mm"],
                "holes": om["holes"],
                "bbox": [round(b0 - cx, 2), round(b1 - cy, 2), round(b2 - cx, 2), round(b3 - cy, 2)],
                "cx": round(om["cx"] - cx, 2),
                "cy": round(om["cy"] - cy, 2),
                "outline": [[round(x - cx, 2), round(y - cy, 2)] for x, y in om["outline"]],
                "has_override": om["has_override"],
            }
        )

    # Rebuild initial JUMP from centered hoop origin (0, 0) to first STITCH in <= MAX_STITCH_MM steps
    first_stitch_idx = next((i for i, c in enumerate(all_commands) if c["cmd"] == "STITCH"), 0)
    if first_stitch_idx > 0 and all(c["cmd"] == "JUMP" for c in all_commands[:first_stitch_idx]):
        all_commands = all_commands[first_stitch_idx:]
    if all_commands and all_commands[0]["cmd"] == "STITCH":
        first_pt = (all_commands[0]["x"], all_commands[0]["y"])
        if _dist((0.0, 0.0), first_pt) > 0.2:
            init_jumps: list[dict[str, Any]] = []
            _emit_subdivided_jump(init_jumps, (0.0, 0.0), first_pt, all_commands[0]["color_idx"])
            for j in init_jumps:
                j["x"] = round(j["x"], 3)
                j["y"] = round(j["y"], 3)
            all_commands = init_jumps + all_commands

    # Final hygiene pass: remove collinear micro-STITCHes < 0.4 mm while preserving tie-ins/tie-offs
    # and sharp corner/row-turn anchors (>= 0.15 mm) so Tatami rows at density 0.18-0.38 mm stay parallel,
    # strip consecutive TRIMs or TRIMs adjacent to COLOR_CHANGE, and remove internal markers.
    cleaned_commands: list[dict[str, Any]] = []
    last_st: tuple[float, float] | None = None
    n_cmds = len(all_commands)
    for idx, cmd in enumerate(all_commands):
        ctype = cmd["cmd"]
        if ctype == "STITCH":
            pt = (cmd["x"], cmd["y"])
            is_tie = bool(cmd.get("is_tie"))
            if last_st is not None and not is_tie:
                d_st = _dist(last_st, pt)
                if d_st < 0.4:
                    nxt_cmd = all_commands[idx + 1] if idx + 1 < n_cmds else None
                    nxt_pt = (
                        (nxt_cmd["x"], nxt_cmd["y"])
                        if (nxt_cmd is not None and nxt_cmd["cmd"] == "STITCH")
                        else None
                    )
                    if not _is_sharp_turn_anchor(last_st, pt, nxt_pt):
                        continue
            last_st = pt
            cleaned_commands.append({"x": cmd["x"], "y": cmd["y"], "cmd": "STITCH", "color_idx": cmd["color_idx"]})
        elif ctype == "TRIM":
            last_st = None
            prev_cmd = cleaned_commands[-1]["cmd"] if cleaned_commands else None
            next_cmd = all_commands[idx + 1]["cmd"] if idx + 1 < len(all_commands) else None
            if prev_cmd in ("TRIM", "COLOR_CHANGE") or next_cmd == "COLOR_CHANGE":
                continue
            cleaned_commands.append({"x": cmd["x"], "y": cmd["y"], "cmd": "TRIM", "color_idx": cmd["color_idx"]})
        else:
            last_st = None
            cleaned_commands.append({"x": cmd["x"], "y": cmd["y"], "cmd": ctype, "color_idx": cmd["color_idx"]})

    all_commands = cleaned_commands

    design_width_mm = round(max_x - min_x, 2)
    design_height_mm = round(max_y - min_y, 2)
    pos_min_x = round(min_x - cx, 2)
    pos_max_x = round(max_x - cx, 2)
    pos_min_y = round(min_y - cy, 2)
    pos_max_y = round(max_y - cy, 2)
    pos_center_x = round((pos_min_x + pos_max_x) * 0.5, 2)
    pos_center_y = round((pos_min_y + pos_max_y) * 0.5, 2)

    total_stitches = sum(1 for c in all_commands if c["cmd"] == "STITCH")
    # Count logical jumps (a long jump is split in <=7 mm machine segments, but it is one movement)
    jump_count = sum(
        1
        for i, c in enumerate(all_commands)
        if c["cmd"] == "JUMP" and (i == 0 or all_commands[i - 1]["cmd"] != "JUMP")
    )
    trim_count = sum(1 for c in all_commands if c["cmd"] == "TRIM")
    color_changes = max(0, len(threads_meta) - 1)
    half_hoop_w = hoop["width_mm"] * 0.5 + 1e-6
    half_hoop_h = hoop["height_mm"] * 0.5 + 1e-6
    fits_hoop = (
        pos_min_x >= -half_hoop_w
        and pos_max_x <= half_hoop_w
        and pos_min_y >= -half_hoop_h
        and pos_max_y <= half_hoop_h
    )

    # Estimated time at ~600 stitches/min + 12s per thread change + ~7s per trim cut + ~0.6s per silent jump
    est_seconds = int(
        round((total_stitches / 600.0) * 60.0 + color_changes * 12.0 + trim_count * 7.0 + jump_count * 0.6)
    )

    stats_payload = {
        "total_stitches": total_stitches,
        "color_count": len(threads_meta),
        "color_changes": color_changes,
        "jump_count": jump_count,
        "trim_count": trim_count,
        "tatami_blocks_count": total_tatami_blocks,
        "satin_blocks_count": total_satin_blocks,
        "run_blocks_count": total_run_blocks,
        "width_mm": design_width_mm,
        "height_mm": design_height_mm,
        "center_x_mm": pos_center_x,
        "center_y_mm": pos_center_y,
        "bbox_mm": {
            "min_x": pos_min_x,
            "min_y": pos_min_y,
            "max_x": pos_max_x,
            "max_y": pos_max_y,
        },
        "fits_hoop": fits_hoop,
        "estimated_seconds": est_seconds,
    }
    diagnostics = _analyze_plan_diagnostics(
        objects_meta=objects_meta,
        threads_meta=threads_meta,
        stats=stats_payload,
        hoop=hoop,
        density_mm=density_mm,
        trim_distance_mm=trim_distance_mm,
        min_area_mm2=min_area_mm2,
    )

    return {
        "hoop": hoop,
        "threads": threads_meta,
        "commands": all_commands,
        "objects": objects_meta,
        "diagnostics": diagnostics,
        "stats": stats_payload,
        "params": {
            "density_mm": density_mm,
            "stitch_length_mm": stitch_length_mm,
            "pull_comp_mm": pull_comp_mm,
            "angle_deg": angle_deg,
            "underlay_enabled": underlay_enabled,
            "add_contour": add_contour,
            "contour_type": contour_type,
            "satin_width_mm": satin_width_mm,
            "stitch_mode": global_stitch_mode,
            "trim_distance_mm": trim_distance_mm,
        },
    }
