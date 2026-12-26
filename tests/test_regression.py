"""Regression test suite for Elna eXpressive 850 embroidery digitizer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from backend.image_processor import analyze_and_quantize
from backend.stitch_engine import generate_stitch_plan
from backend.text_generator import generate_text_monogram_layers

TESTS_DIR = Path(__file__).resolve().parent
FIXTURES_DIR = TESTS_DIR / "fixtures"
BASELINE_PATH = TESTS_DIR / "baseline.json"
HOST_UPLOADS_DIR = Path(
    "/home/jcgm-dev/.gemini/antigravity/brain/c881941f-3b4a-40f7-9bf9-8edc2460ee79/.user_uploaded"
)

IMAGE_CASES: list[dict[str, Any]] = [
    {
        "id": "escudo_80_3mm",
        "filename": "media_1797957608951_0347a6ce.jpg",
        "target_width_mm": 80.3,
    },
    {
        "id": "logo_100mm",
        "filename": "media_1798228863562_2f7af2b8.jpg",
        "target_width_mm": 100.0,
    },
]

TEXT_CASES: list[dict[str, Any]] = [
    {
        "id": "texto_defasd_palladio_22mm",
        "text": "defasd",
        "font_id": "palladio_bold",
        "letter_height_mm": 22.0,
    },
    {
        "id": "texto_fsda_lato_22mm",
        "text": "fsda",
        "font_id": "lato_black",
        "letter_height_mm": 22.0,
    },
    {
        "id": "texto_HOLA_palladio_22mm",
        "text": "HOLA",
        "font_id": "palladio_bold",
        "letter_height_mm": 22.0,
    },
]


def _resolve_fixture(filename: str) -> Path:
    local = FIXTURES_DIR / filename
    if local.exists():
        return local
    host = HOST_UPLOADS_DIR / filename
    if host.exists():
        return host
    raise FileNotFoundError(f"Fixture no encontrada ni en {local} ni en {host}")


def _run_image_case(case: dict[str, Any]) -> dict[str, Any]:
    path = _resolve_fixture(case["filename"])
    file_bytes = path.read_bytes()
    analysis = analyze_and_quantize(
        file_bytes=file_bytes,
        filename=case["filename"],
        target_width_mm=case["target_width_mm"],
        num_colors=4,
        remove_white_bg=True,
        auto_colors=True,
    )
    return generate_stitch_plan(
        analysis_result=analysis,
        target_width_mm=case["target_width_mm"],
    )


def _run_text_case(case: dict[str, Any]) -> dict[str, Any]:
    analysis = generate_text_monogram_layers(
        text=case["text"],
        font_id=case["font_id"],
        letter_height_mm=case["letter_height_mm"],
    )
    return generate_stitch_plan(analysis_result=analysis)


def _extract_metrics(plan: dict[str, Any]) -> dict[str, Any]:
    stats = plan["stats"]
    return {
        "fits_hoop": bool(stats["fits_hoop"]),
        "total_stitches": int(stats["total_stitches"]),
        "tatami_blocks_count": int(stats["tatami_blocks_count"]),
        "satin_blocks_count": int(stats["satin_blocks_count"]),
        "run_blocks_count": int(stats["run_blocks_count"]),
        "color_count": int(stats["color_count"]),
        "jump_count": int(stats["jump_count"]),
        "trim_count": int(stats["trim_count"]),
        "width_mm": float(stats["width_mm"]),
        "height_mm": float(stats["height_mm"]),
    }


def _assert_within_pct(actual: int, expected: int, pct: float = 0.05, label: str = "") -> None:
    if expected == 0:
        assert actual == 0, f"{label}: esperado 0, obtenido {actual}"
        return
    tol = expected * pct
    low = expected - tol
    high = expected + tol
    assert low <= actual <= high, (
        f"{label}: obtenido {actual}, fuera de ±{pct * 100:.0f}% de baseline {expected} "
        f"(rango [{low:.2f}, {high:.2f}])"
    )


def _load_baseline() -> dict[str, dict[str, Any]]:
    assert BASELINE_PATH.exists(), f"Falta el archivo de baseline: {BASELINE_PATH}"
    return json.loads(BASELINE_PATH.read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", IMAGE_CASES, ids=[c["id"] for c in IMAGE_CASES])
def test_image_regression(case: dict[str, Any]) -> None:
    baseline = _load_baseline()
    assert case["id"] in baseline, f"Caso {case['id']} no existe en baseline.json"
    expected = baseline[case["id"]]

    plan = _run_image_case(case)
    actual = _extract_metrics(plan)

    assert actual["fits_hoop"] is True, (
        f"{case['id']}: fits_hoop es False "
        f"(size={actual['width_mm']}x{actual['height_mm']} mm)"
    )
    _assert_within_pct(actual["total_stitches"], expected["total_stitches"], 0.05, f"{case['id']}.total_stitches")
    _assert_within_pct(
        actual["tatami_blocks_count"], expected["tatami_blocks_count"], 0.05, f"{case['id']}.tatami_blocks_count"
    )
    _assert_within_pct(
        actual["satin_blocks_count"], expected["satin_blocks_count"], 0.05, f"{case['id']}.satin_blocks_count"
    )
    _assert_within_pct(
        actual["run_blocks_count"], expected["run_blocks_count"], 0.05, f"{case['id']}.run_blocks_count"
    )


@pytest.mark.parametrize("case", TEXT_CASES, ids=[c["id"] for c in TEXT_CASES])
def test_text_regression(case: dict[str, Any]) -> None:
    baseline = _load_baseline()
    assert case["id"] in baseline, f"Caso {case['id']} no existe en baseline.json"
    expected = baseline[case["id"]]

    plan = _run_text_case(case)
    actual = _extract_metrics(plan)

    assert actual["fits_hoop"] is True, (
        f"{case['id']}: fits_hoop es False "
        f"(size={actual['width_mm']}x{actual['height_mm']} mm)"
    )
    _assert_within_pct(actual["total_stitches"], expected["total_stitches"], 0.05, f"{case['id']}.total_stitches")
    _assert_within_pct(
        actual["tatami_blocks_count"], expected["tatami_blocks_count"], 0.05, f"{case['id']}.tatami_blocks_count"
    )
    _assert_within_pct(
        actual["satin_blocks_count"], expected["satin_blocks_count"], 0.05, f"{case['id']}.satin_blocks_count"
    )
    _assert_within_pct(
        actual["run_blocks_count"], expected["run_blocks_count"], 0.05, f"{case['id']}.run_blocks_count"
    )


def _split_stitch_groups(commands: list[dict[str, Any]]) -> list[list[tuple[float, float]]]:
    """Split STITCH commands into per-piece sequences separated by TRIM / COLOR_CHANGE / END."""
    groups: list[list[tuple[float, float]]] = []
    current: list[tuple[float, float]] = []
    for cmd in commands:
        if cmd["cmd"] == "STITCH":
            current.append((float(cmd["x"]), float(cmd["y"])))
        elif cmd["cmd"] in ("TRIM", "COLOR_CHANGE", "END"):
            if current:
                groups.append(current)
                current = []
    if current:
        groups.append(current)
    return groups


def test_single_object_override_does_not_shift_other_letters() -> None:
    """FASE 1: editing only the first letter of HOLA 20 mm must leave all other letters' stitches exact."""
    analysis = generate_text_monogram_layers(
        text="HOLA",
        font_id="palladio_bold",
        letter_height_mm=20.0,
    )
    base_plan = generate_stitch_plan(analysis_result=analysis)
    assert len(base_plan["objects"]) == 4, f"Esperadas 4 piezas en HOLA, obtenidas {len(base_plan['objects'])}"
    first_obj_id = base_plan["objects"][0]["id"]

    mod_plan = generate_stitch_plan(
        analysis_result=analysis,
        object_overrides=[
            {
                "id": first_obj_id,
                "density_mm": 0.22,
                "pull_comp_mm": 0.50,
            }
        ],
    )

    base_groups = _split_stitch_groups(base_plan["commands"])
    mod_groups = _split_stitch_groups(mod_plan["commands"])
    assert len(base_groups) == 4, f"Baseline esperaba 4 grupos de puntadas, obtuvo {len(base_groups)}"
    assert len(mod_groups) == 4, f"Modificado esperaba 4 grupos de puntadas, obtuvo {len(mod_groups)}"

    # Confirm the override actually changed the first letter
    assert base_groups[0] != mod_groups[0], "El override sobre la primera pieza no produjo cambios en o0"

    # All remaining letters (O, L, A) must have bit-for-bit identical stitch coordinates
    for idx in range(1, 4):
        assert mod_groups[idx] == base_groups[idx], (
            f"La pieza {idx} ({base_plan['objects'][idx]['id']}) cambió sus puntadas al editar solo {first_obj_id}: "
            f"len base={len(base_groups[idx])}, len mod={len(mod_groups[idx])}"
        )
        assert mod_plan["objects"][idx]["bbox"] == base_plan["objects"][idx]["bbox"]
        assert mod_plan["objects"][idx]["cx"] == base_plan["objects"][idx]["cx"]
        assert mod_plan["objects"][idx]["cy"] == base_plan["objects"][idx]["cy"]


def test_design_offset_preserved_with_source_bbox_centering() -> None:
    """FASE 1: design_offset_x_mm and design_offset_y_mm must shift all stitches exactly."""
    analysis = generate_text_monogram_layers(
        text="HOLA",
        font_id="palladio_bold",
        letter_height_mm=20.0,
    )
    dx, dy = 12.5, -7.25
    base_plan = generate_stitch_plan(analysis_result=analysis)
    off_plan = generate_stitch_plan(
        analysis_result=analysis,
        design_offset_x_mm=dx,
        design_offset_y_mm=dy,
    )
    base_st = [(c["x"], c["y"]) for c in base_plan["commands"] if c["cmd"] == "STITCH"]
    off_st = [(c["x"], c["y"]) for c in off_plan["commands"] if c["cmd"] == "STITCH"]
    assert len(base_st) == len(off_st)
    for (bx, by), (ox, oy) in zip(base_st, off_st):
        assert round(ox - bx, 3) == dx
        assert round(oy - by, 3) == dy


def test_phase4_escudo_reduces_trims_preserving_color_order() -> None:
    """FASE 4 + clean travels: escudo_80_3mm keeps its 6-color order and cuts trims >= 20% vs pre-FASE-4 (150)."""
    baseline = _load_baseline()
    pre_trims = int(baseline["escudo_80_3mm"]["trim_count"])
    plan = _run_image_case(IMAGE_CASES[0])
    stats = plan["stats"]
    color_ids = [t["id"] for t in plan["threads"]]
    assert color_ids == [
        "color_3_244",
        "color_4_231",
        "color_5_253",
        "color_1_003",
        "color_2_226",
        "color_0_002",
    ], f"El orden de colores cambió: {color_ids}"
    assert stats["trim_count"] <= int(pre_trims * 0.80), (
        f"Cortes del escudo ({stats['trim_count']}) no reducen >=20% respecto a {pre_trims}"
    )


def test_tatami_row_turns_preserve_uniform_density() -> None:
    """Tatami row-turn anchors (< 0.4 mm at density 0.25-0.32 mm) must not be dropped into slanted double-gaps."""
    from shapely.geometry import box

    # Horizontal rectangle filled at 0 deg: every row turn is perpendicular (length == density_mm < 0.40 mm)
    rect = box(-10.0, -10.0, 10.0, 10.0)
    analysis = {
        "source_type": "raster",
        "width_mm": 20.0,
        "height_mm": 20.0,
        "color_layers": [
            {
                "id": "tatami_test",
                "active": True,
                "area_mm2": float(rect.area),
                "stitch_mode": "tatami",
                "thread": {"code": "232", "name": "Navy", "rgb": [20, 35, 80], "hex": "#142350", "jef_index": 1},
                "polygons": [rect],
            }
        ],
    }
    for dens in (0.32, 0.25):
        plan = generate_stitch_plan(
            analysis_result=analysis,
            density_mm=dens,
            angle_deg=0.0,
            underlay_enabled=False,
        )
        pts = [(c["x"], c["y"]) for c in plan["commands"] if c["cmd"] == "STITCH"]
        cross_ys = []
        for i in range(len(pts) - 1):
            x1, y1 = pts[i]
            x2, y2 = pts[i + 1]
            if (x1 <= 0.0 <= x2) or (x2 <= 0.0 <= x1):
                if abs(x2 - x1) >= 1.0:
                    t = -x1 / (x2 - x1)
                    cross_ys.append(y1 + t * (y2 - y1))
        cross_ys.sort()
        gaps = [cross_ys[i + 1] - cross_ys[i] for i in range(len(cross_ys) - 1)]
        assert len(gaps) >= int(18.0 / dens), f"Muy pocas filas Tatami a density={dens}: {len(gaps)}"
        max_gap = max(gaps)
        assert max_gap <= dens + 0.08, (
            f"Hueco Tatami anormal a density={dens} mm: max_gap={max_gap:.3f} mm (esperado <= {dens + 0.08:.2f} mm)"
        )


def generate_baseline() -> dict[str, dict[str, Any]]:
    data: dict[str, dict[str, Any]] = {}
    for case in IMAGE_CASES:
        data[case["id"]] = _extract_metrics(_run_image_case(case))
    for case in TEXT_CASES:
        data[case["id"]] = _extract_metrics(_run_text_case(case))
    return data


if __name__ == "__main__":
    result = generate_baseline()
    print(json.dumps(result, indent=2, ensure_ascii=False))
