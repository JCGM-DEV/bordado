"""FastAPI backend for the Elna eXpressive 830 Automatic Embroidery Digitizer."""

from __future__ import annotations

import re
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.image_processor import analyze_and_quantize
from backend.jpx_exporter import (
    clear_reference_jpx,
    export_jef_bytes,
    export_jpx_bytes,
    inspect_jpx_bytes,
    load_reference_jpx,
    save_reference_jpx,
)
from backend.palette import ELNA_830_HOOPS, JANOME_ELNA_PALETTE
from backend.stitch_engine import generate_stitch_plan
from backend.text_generator import (
    _render_layers_preview,
    generate_text_monogram_layers,
    list_available_fonts,
    save_custom_font,
)

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
MAX_SESSIONS = 20

app = FastAPI(
    title="Elna eXpressive 830 Picaje Automático",
    description="Digitalizador de bordado industrial optimizado para Elna eXpressive 830 (.JPX / .JEF)",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Bounded LRU session store: session_id -> {file_bytes, filename, analysis, stitch_plan, ...}
SESSIONS: OrderedDict[str, dict[str, Any]] = OrderedDict()


class LayerOverride(BaseModel):
    id: str
    active: bool = True
    order: int | None = None
    stitch_mode: str = Field(default="auto")
    angle_deg: float | None = Field(default=None, ge=0.0, le=180.0)
    thread_code: str | None = None
    offset_x_mm: float = Field(default=0.0, ge=-150.0, le=150.0)
    offset_y_mm: float = Field(default=0.0, ge=-150.0, le=150.0)


class ObjectOverride(BaseModel):
    id: str
    deleted: bool = False
    stitch_mode: str = Field(default="auto")
    angle_deg: float | None = Field(default=None, ge=0.0, le=180.0)
    density_mm: float | None = Field(default=None, ge=0.18, le=1.20)
    pull_comp_mm: float | None = Field(default=None, ge=0.0, le=1.0)
    underlay_enabled: bool | None = None


class DigitizeRequest(BaseModel):
    session_id: str
    target_width_mm: float = Field(default=80.0, ge=5.0, le=300.0)
    target_height_mm: float | None = Field(default=None, ge=5.0, le=300.0)
    lock_aspect: bool = True
    hoop_id: str = Field(default="140x200")
    auto_colors: bool = True
    num_colors: int = Field(default=4, ge=1, le=12)
    density_mm: float = Field(default=0.32, ge=0.18, le=1.20)
    stitch_length_mm: float = Field(default=3.8, ge=1.8, le=6.5)
    pull_comp_mm: float = Field(default=0.30, ge=0.0, le=1.0)
    angle_deg: float = Field(default=45.0, ge=0.0, le=180.0)
    underlay_enabled: bool = True
    add_contour: bool = False
    contour_type: str = Field(default="triple")
    satin_width_mm: float = Field(default=1.6, ge=1.2, le=6.0)
    stitch_mode: str = Field(default="auto")
    trim_distance_mm: float = Field(default=3.0, ge=1.5, le=60.0)
    min_area_mm2: float = Field(default=0.6, ge=0.3, le=5.0)
    remove_white_bg: bool = True
    active_color_ids: list[str] | None = None
    layer_overrides: list[LayerOverride] | None = None
    object_overrides: list[ObjectOverride] | None = None
    design_offset_x_mm: float = Field(default=0.0, ge=-150.0, le=150.0)
    design_offset_y_mm: float = Field(default=0.0, ge=-150.0, le=150.0)


class TextDesignRequest(BaseModel):
    session_id: str | None = None
    text: str = Field(min_length=1, max_length=120)
    font_id: str = Field(default="palladio_bold")
    letter_height_mm: float = Field(default=22.0, ge=5.0, le=150.0)
    letter_spacing_mm: float = Field(default=1.5, ge=-3.0, le=25.0)
    layout_mode: str = Field(default="horizontal")
    frame_type: str = Field(default="none")
    thread_code: str = Field(default="207")
    frame_thread_code: str | None = None
    stitch_mode: str = Field(default="plumetis")
    composition_mode: str = Field(default="replace")
    offset_x_mm: float = Field(default=0.0, ge=-150.0, le=150.0)
    offset_y_mm: float = Field(default=0.0, ge=-150.0, le=150.0)
    text_align: str = Field(default="center")
    rotation_deg: float = Field(default=0.0, ge=-180.0, le=180.0)
    scale_x_pct: float = Field(default=100.0, ge=30.0, le=300.0)
    scale_y_pct: float = Field(default=100.0, ge=30.0, le=300.0)
    hoop_id: str = Field(default="140x200")
    density_mm: float = Field(default=0.32, ge=0.18, le=1.20)
    stitch_length_mm: float = Field(default=3.8, ge=1.8, le=6.5)
    pull_comp_mm: float = Field(default=0.30, ge=0.0, le=1.0)
    angle_deg: float = Field(default=45.0, ge=0.0, le=180.0)
    underlay_enabled: bool = True
    add_contour: bool = False
    contour_type: str = Field(default="triple")
    satin_width_mm: float = Field(default=1.6, ge=1.2, le=6.0)
    trim_distance_mm: float = Field(default=3.0, ge=1.5, le=60.0)
    min_area_mm2: float = Field(default=0.6, ge=0.3, le=5.0)


def _store_session(session_id: str, data: dict[str, Any]) -> None:
    if session_id in SESSIONS:
        SESSIONS.move_to_end(session_id)
    SESSIONS[session_id] = data
    while len(SESSIONS) > MAX_SESSIONS:
        SESSIONS.popitem(last=False)


def _serialize_analysis_summary(analysis: dict[str, Any]) -> dict[str, Any]:
    return {
        "source_type": analysis["source_type"],
        "width_mm": analysis["width_mm"],
        "height_mm": analysis["height_mm"],
        "auto_colors": bool(analysis.get("auto_colors", False)),
        "detected_colors": int(analysis.get("detected_colors", len(analysis["color_layers"]))),
        "preview_data_url": analysis["preview_data_url"],
        "source_preview_url": analysis["source_preview_url"],
        "colors": [
            {
                "id": lyr["id"],
                "thread": lyr["thread"],
                "area_mm2": lyr["area_mm2"],
                "percentage": lyr["percentage"],
                "is_background_candidate": lyr["is_background_candidate"],
                "active": lyr["active"],
                "polygon_count": lyr["polygon_count"],
            }
            for lyr in analysis["color_layers"]
        ],
    }


def _safe_stem(filename: str) -> str:
    stem = Path(filename or "bordado").stem
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", stem).strip("_")
    return cleaned or "bordado"


@app.get("/api/config")
async def get_config() -> dict[str, Any]:
    ref_bytes = load_reference_jpx()
    ref_info = None
    if ref_bytes:
        try:
            ref_info = inspect_jpx_bytes(ref_bytes)
        except Exception:
            ref_info = None
    return {
        "hoops": list(ELNA_830_HOOPS.values()),
        "palette": JANOME_ELNA_PALETTE,
        "has_reference_jpx": ref_info is not None,
        "reference_jpx": ref_info,
    }


@app.get("/api/fonts")
async def get_fonts() -> dict[str, Any]:
    fonts = list_available_fonts()
    return {
        "count": len(fonts),
        "fonts": [
            {
                "id": f["id"],
                "name": f["name"],
                "category": f["category"],
                "is_curated": f["is_curated"],
                "is_custom": bool(f.get("is_custom", False)),
            }
            for f in fonts
        ],
    }


@app.post("/api/fonts/upload")
async def upload_custom_font(file: UploadFile = File(...)) -> dict[str, Any]:
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="El archivo de fuente está vacío.")
    try:
        saved = save_custom_font(data, file.filename or "fuente.ttf")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    fonts = list_available_fonts()
    return {
        "status": "ok",
        "font": {
            "id": saved["id"],
            "name": saved["name"],
            "category": saved["category"],
            "is_curated": saved["is_curated"],
            "is_custom": True,
        },
        "fonts": [
            {
                "id": f["id"],
                "name": f["name"],
                "category": f["category"],
                "is_curated": f["is_curated"],
                "is_custom": bool(f.get("is_custom", False)),
            }
            for f in fonts
        ],
    }


@app.post("/api/analyze")
async def analyze_image(
    file: UploadFile | None = File(default=None),
    session_id: str | None = Form(default=None),
    target_width_mm: float = Form(default=80.0),
    num_colors: int = Form(default=4),
    auto_colors: bool = Form(default=True),
    remove_white_bg: bool = Form(default=True),
) -> dict[str, Any]:
    if file is not None:
        file_bytes = await file.read()
        if not file_bytes:
            raise HTTPException(status_code=400, detail="El archivo subido está vacío.")
        filename = file.filename or "diseno.png"
        sid = session_id or uuid.uuid4().hex[:12]
    elif session_id and session_id in SESSIONS:
        sess = SESSIONS[session_id]
        if not sess.get("file_bytes"):
            payload = _serialize_analysis_summary(sess["analysis"])
            payload["session_id"] = session_id
            payload["filename"] = sess.get("filename", "texto_elna830")
            return payload
        file_bytes = sess["file_bytes"]
        filename = sess["filename"]
        sid = session_id
    else:
        raise HTTPException(status_code=400, detail="Debes subir una imagen (PNG, JPG) o un vector (SVG).")

    try:
        analysis = analyze_and_quantize(
            file_bytes=file_bytes,
            filename=filename,
            target_width_mm=target_width_mm,
            num_colors=num_colors,
            remove_white_bg=remove_white_bg,
            auto_colors=auto_colors,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"No se pudo procesar el archivo: {exc}") from exc

    existing = SESSIONS.get(sid, {})
    _store_session(
        sid,
        {
            "file_bytes": file_bytes,
            "filename": filename,
            "analysis": analysis,
            "base_layers": list(analysis["color_layers"]),
            "text_layers": [],
            "analysis_params": {
                "auto_colors": bool(auto_colors),
                "num_colors": int(num_colors) if not auto_colors else 0,
                "remove_white_bg": bool(remove_white_bg),
            },
            "stitch_plan": existing.get("stitch_plan"),
        },
    )

    payload = _serialize_analysis_summary(analysis)
    payload["session_id"] = sid
    payload["filename"] = filename
    return payload


@app.post("/api/digitize")
async def digitize_design(req: DigitizeRequest) -> dict[str, Any]:
    if req.session_id not in SESSIONS:
        raise HTTPException(status_code=404, detail="Sesión no encontrada. Sube la imagen o genera un texto de nuevo.")

    sess = SESSIONS[req.session_id]
    SESSIONS.move_to_end(req.session_id)

    desired_analysis_params = {
        "auto_colors": bool(req.auto_colors),
        "num_colors": int(req.num_colors) if not req.auto_colors else 0,
        "remove_white_bg": bool(req.remove_white_bg),
    }

    analysis = sess["analysis"]
    reanalyzed = False
    if sess.get("file_bytes") and sess.get("analysis_params") != desired_analysis_params:
        try:
            new_base = analyze_and_quantize(
                file_bytes=sess["file_bytes"],
                filename=sess["filename"],
                target_width_mm=req.target_width_mm,
                num_colors=req.num_colors,
                remove_white_bg=req.remove_white_bg,
                auto_colors=req.auto_colors,
            )
            sess["base_layers"] = list(new_base["color_layers"])
            combined_layers = list(new_base["color_layers"]) + list(sess.get("text_layers") or [])
            new_base["color_layers"] = combined_layers
            sess["analysis"] = new_base
            sess["analysis_params"] = desired_analysis_params
            analysis = new_base
            reanalyzed = True
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    # If re-analyzed, clear stale active_color_ids / layer_overrides if none of the old IDs exist in the new clusters
    valid_ids = {lyr["id"] for lyr in analysis["color_layers"]}
    active_ids = req.active_color_ids
    if active_ids is not None and not any(cid in valid_ids for cid in active_ids):
        active_ids = None

    overrides_payload: list[dict[str, Any]] | None = None
    if req.layer_overrides:
        matching = [ov.model_dump() for ov in req.layer_overrides if ov.id in valid_ids]
        overrides_payload = matching if matching else None

    try:
        stitch_plan = generate_stitch_plan(
            analysis_result=analysis,
            active_color_ids=active_ids,
            hoop_id=req.hoop_id,
            density_mm=req.density_mm,
            stitch_length_mm=req.stitch_length_mm,
            pull_comp_mm=req.pull_comp_mm,
            angle_deg=req.angle_deg,
            underlay_enabled=req.underlay_enabled,
            add_contour=req.add_contour,
            contour_type=req.contour_type,
            satin_width_mm=req.satin_width_mm,
            stitch_mode=req.stitch_mode,
            target_width_mm=req.target_width_mm,
            target_height_mm=None if req.lock_aspect else req.target_height_mm,
            trim_distance_mm=req.trim_distance_mm,
            min_area_mm2=req.min_area_mm2,
            layer_overrides=overrides_payload,
            object_overrides=[ov.model_dump() for ov in req.object_overrides] if req.object_overrides else None,
            design_offset_x_mm=req.design_offset_x_mm,
            design_offset_y_mm=req.design_offset_y_mm,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    sess["stitch_plan"] = stitch_plan

    response: dict[str, Any] = {
        "session_id": req.session_id,
        "reanalyzed": reanalyzed,
        "stitch_plan": stitch_plan,
        "analysis": _serialize_analysis_summary(analysis),
    }
    return response


@app.post("/api/text-design")
async def create_text_design(req: TextDesignRequest) -> dict[str, Any]:
    try:
        text_analysis = generate_text_monogram_layers(
            text=req.text,
            font_id=req.font_id,
            letter_height_mm=req.letter_height_mm,
            letter_spacing_mm=req.letter_spacing_mm,
            layout_mode=req.layout_mode,
            frame_type=req.frame_type,
            thread_code=req.thread_code,
            frame_thread_code=req.frame_thread_code,
            stitch_mode=req.stitch_mode,
            offset_x_mm=req.offset_x_mm,
            offset_y_mm=req.offset_y_mm,
            text_align=req.text_align,
            rotation_deg=req.rotation_deg,
            scale_x_pct=req.scale_x_pct,
            scale_y_pct=req.scale_y_pct,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"No se pudo generar el texto: {exc}") from exc

    if req.composition_mode == "append" and req.session_id and req.session_id in SESSIONS:
        sid = req.session_id
        sess = SESSIONS[sid]
        suffix = uuid.uuid4().hex[:4]
        new_text_layers = []
        for lyr in text_analysis["color_layers"]:
            copy_lyr = dict(lyr)
            copy_lyr["id"] = f"{lyr['id']}_{suffix}"
            new_text_layers.append(copy_lyr)

        base_layers = list(sess.get("base_layers") or [])
        if base_layers:
            combined_layers = base_layers + new_text_layers
            sess["text_layers"] = new_text_layers
        else:
            existing_layers = list(sess["analysis"]["color_layers"])
            combined_layers = existing_layers + new_text_layers
            sess["text_layers"] = list(sess.get("text_layers") or []) + new_text_layers

        preview_url, w_mm, h_mm = _render_layers_preview(combined_layers)
        analysis = {
            "source_type": sess["analysis"].get("source_type", "composite"),
            "width_mm": w_mm,
            "height_mm": h_mm,
            "preview_data_url": preview_url,
            "source_preview_url": preview_url,
            "color_layers": combined_layers,
        }
        sess["analysis"] = analysis
        filename = sess.get("filename", "diseno_con_texto")
    else:
        sid = req.session_id or uuid.uuid4().hex[:12]
        filename = f"texto_{_safe_stem(req.text[:16])}"
        analysis = text_analysis
        _store_session(
            sid,
            {
                "file_bytes": None,
                "filename": filename,
                "analysis": analysis,
                "base_layers": [],
                "text_layers": list(analysis["color_layers"]),
                "analysis_params": None,
                "stitch_plan": None,
            },
        )
        sess = SESSIONS[sid]

    try:
        stitch_plan = generate_stitch_plan(
            analysis_result=analysis,
            active_color_ids=None,
            hoop_id=req.hoop_id,
            density_mm=req.density_mm,
            stitch_length_mm=req.stitch_length_mm,
            pull_comp_mm=req.pull_comp_mm,
            angle_deg=req.angle_deg,
            underlay_enabled=req.underlay_enabled,
            add_contour=req.add_contour,
            contour_type=req.contour_type,
            satin_width_mm=req.satin_width_mm,
            stitch_mode="auto",
            trim_distance_mm=req.trim_distance_mm,
            min_area_mm2=req.min_area_mm2,
            design_offset_x_mm=req.offset_x_mm if req.composition_mode == "replace" else 0.0,
            design_offset_y_mm=req.offset_y_mm if req.composition_mode == "replace" else 0.0,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    sess["stitch_plan"] = stitch_plan
    payload = _serialize_analysis_summary(analysis)
    return {
        "session_id": sid,
        "filename": filename,
        "stitch_plan": stitch_plan,
        "analysis": payload,
    }


@app.get("/api/export/jef/{session_id}")
async def download_jef(session_id: str) -> Response:
    if session_id not in SESSIONS or not SESSIONS[session_id].get("stitch_plan"):
        raise HTTPException(status_code=404, detail="No hay ningún picaje generado para exportar.")
    sess = SESSIONS[session_id]
    jef_bytes = export_jef_bytes(sess["stitch_plan"])
    stem = _safe_stem(sess["filename"])
    return Response(
        content=jef_bytes,
        media_type="application/octet-stream",
        headers={"Content-Disposition": f'attachment; filename="{stem}_elna830.jef"'},
    )


@app.get("/api/export/jpx/{session_id}")
async def download_jpx(session_id: str) -> Response:
    if session_id not in SESSIONS or not SESSIONS[session_id].get("stitch_plan"):
        raise HTTPException(status_code=404, detail="No hay ningún picaje generado para exportar.")
    sess = SESSIONS[session_id]
    jpx_bytes = export_jpx_bytes(sess["stitch_plan"])
    stem = _safe_stem(sess["filename"])
    return Response(
        content=jpx_bytes,
        media_type="application/octet-stream",
        headers={"Content-Disposition": f'attachment; filename="{stem}_elna830.jpx"'},
    )


@app.post("/api/jpx-reference")
async def upload_jpx_reference(file: UploadFile = File(...)) -> dict[str, Any]:
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="El archivo .JPX está vacío.")
    try:
        info = save_reference_jpx(data)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Archivo .JPX inválido: {exc}") from exc
    return {"status": "ok", "reference_jpx": info}


@app.delete("/api/jpx-reference")
async def delete_jpx_reference() -> dict[str, Any]:
    clear_reference_jpx()
    return {"status": "ok"}


if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")

