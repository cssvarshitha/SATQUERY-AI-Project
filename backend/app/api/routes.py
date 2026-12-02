"""HTTP surface for SatQuery AI."""
from __future__ import annotations

import json
import time

import numpy as np
from datetime import date, datetime, timezone
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse, Response, StreamingResponse

from ..agent import controller, nlu, registry
from ..config import settings
from ..datasources import gazetteer, gibs, imagery_io
from ..ml import classifier
from ..processing import scene_validation
from ..processing.indices import CLASS_LABELS, INDEX_META, INDEX_REQUIREMENTS
from ..schemas import QueryRequest, QueryResponse
from .routes_auth import optional_user
from .samples import SAMPLE_QUERIES

router = APIRouter()
_START = time.time()


# --------------------------------------------------------------------------
# Health & metadata
# --------------------------------------------------------------------------
@router.get("/health", tags=["system"])
def health() -> dict:
    info = classifier.model_info()
    return {
        "status": "ok",
        "app": settings.app_name,
        "team": settings.team,
        "problem_statement": settings.problem_statement,
        "version": settings.version,
        "uptime_seconds": round(time.time() - _START, 1),
        "server_date": date.today().isoformat(),
        "offline_mode": settings.offline_mode,
        "cache_enabled": settings.cache_enabled,
        "strict_grounding": settings.strict_grounding,
        "llm": {
            "available": settings.llm_available,
            "model": settings.llm_model if settings.llm_available else None,
            "role": ("query parsing and narration only; it never produces measurements "
                     "and its output is numerically verified against the fact store"),
        },
        "rs_model": {
            "available": info["available"],
            "name": info["name"],
            "adapted_on": info["adapted_on"],
            "test_accuracy": info["test_accuracy"],
            "macro_f1": info["macro_f1"],
            "error": info["error"],
        },
        "tools_registered": len(registry.SPECS),
        "auth": {
            "enabled": True,
            "required_by_api": settings.require_auth,
            "note": ("The console always gates access on sign-in. Set "
                     "SATQUERY_REQUIRE_AUTH=true to make the API refuse anonymous calls too."),
        },
    }


@router.get("/catalog", tags=["system"])
def catalog() -> dict:
    """Everything the system can query, and what it can compute from it."""
    return {
        "layers": gibs.layer_catalog(),
        "indices": [
            {"name": k, **INDEX_META[k], "required_bands": list(v)}
            for k, v in INDEX_REQUIREMENTS.items()
        ],
        "landcover_classes": [{"key": k, "label": v} for k, v in CLASS_LABELS.items()],
        "places": [
            {"name": p.name, "bbox": list(p.bbox), "kind": p.kind, "country": p.country,
             "area_km2": round(gazetteer.bbox_area_km2(p.bbox), 1), "note": p.note}
            for p in gazetteer.all_places()
        ],
        "data_policy": {
            "principle": ("Every number shown is measured from retrieved pixels. The language "
                          "model may phrase results but may not produce them; each numeral it "
                          "writes is matched back to a measured fact before display."),
            "origins": {
                "live_satellite": "Fetched now from a public NASA archive.",
                "cached_satellite": "Real archive imagery served from the local disk cache.",
                "user_upload": "Imagery supplied by the analyst.",
                "bundled_sample": "Real imagery shipped with the repository.",
                "synthetic_demo": "NOT REAL - clearly badged, never mixed with measurements.",
            },
        },
    }


@router.get("/registry", tags=["system"])
def tool_registry() -> dict:
    return {
        "tools": registry.registry_manifest(),
        "workflows": {t.value: names for t, names in controller.WORKFLOWS.items()},
        "stages": list(controller.STAGES),
    }


@router.get("/model", tags=["system"])
def model_card() -> dict:
    """Full model card for the remote-sensing-adapted classifier."""
    info = classifier.model_info()
    if not info["available"]:
        return JSONResponse(status_code=200, content={
            **info,
            "hint": "Train it with: python -m app.ml.train_eurosat --limit-per-class 900",
        })
    return info


@router.get("/samples", tags=["demo"])
def samples() -> dict:
    return {"samples": SAMPLE_QUERIES, "count": len(SAMPLE_QUERIES)}


# --------------------------------------------------------------------------
# Query
# --------------------------------------------------------------------------
@router.post("/query", response_model=QueryResponse, tags=["query"])
def query(req: QueryRequest, user: dict | None = Depends(optional_user)) -> QueryResponse:
    try:
        return controller.run_query(req)
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc


@router.post("/query/stream", tags=["query"])
def query_stream(req: QueryRequest,
                 user: dict | None = Depends(optional_user)) -> StreamingResponse:
    """Server-sent events: one message per pipeline stage, then the result.

    Timings in the stream are the real ones; no stage is delayed for effect.
    """
    def gen():
        try:
            for msg in controller.run_query_streaming(req):
                yield f"data: {json.dumps(msg, default=str)}\n\n"
        except Exception as exc:  # pragma: no cover
            yield f"data: {json.dumps({'event': 'error', 'message': str(exc)})}\n\n"
        yield "data: {\"event\": \"done\"}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream", headers={
        "Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive",
    })


@router.get("/locate", tags=["query"])
def locate(q: str = "") -> dict:
    """Resolve just the place named in a query. Cheap enough to call while typing.

    The console uses this to swing the globe towards the area as the question
    is written, so the visual and the analysis agree on where "Kerala" is. It
    runs the same resolver the pipeline uses - there is no second, looser
    geocoder that could disagree with the analysis.
    """
    text = (q or "").strip()
    if len(text) < 3:
        return {"query": text, "resolved": False, "place": None}
    place = gazetteer.resolve(text)
    if place is None:
        return {"query": text, "resolved": False, "place": None,
                "reason": "No place name was recognised in this text."}
    lon, lat = place.center
    return {
        "query": text,
        "resolved": True,
        "place": {
            "name": place.name,
            "kind": place.kind,
            "country": place.country,
            "bbox": list(place.bbox),
            "center": [lon, lat],
            "area_km2": round(gazetteer.bbox_area_km2(place.bbox), 1),
            "note": place.note,
        },
        "event": nlu.intent.detect_event(text).label if nlu.intent.detect_event(text) else None,
    }


@router.post("/parse", tags=["query"])
def parse_only(req: QueryRequest) -> dict:
    """Expose the NLU stage alone - useful for showing intent extraction live."""
    plan = nlu.parse(req.query, use_llm=req.use_llm)
    rules = nlu.parse_rules(req.query)
    return {
        "plan": plan.model_dump(mode="json"),
        "rule_parser_plan": rules.model_dump(mode="json"),
        "interpretation": plan.interpretation,
        "event": plan.event,
        "unsupported_aspect": plan.unsupported_aspect,
        "llm_used": plan.parser in ("llm", "hybrid"),
        "llm_available": settings.llm_available,
        "eligible_tools": [
            s.name for s in registry.select_tools(
                plan.task, plan.input_configuration, ["optical", "sar"])
        ],
        "workflow": [t for t in controller.WORKFLOWS.get(plan.task, [])],
    }


# --------------------------------------------------------------------------
# Scenes
# --------------------------------------------------------------------------
@router.get("/scenes", tags=["scenes"])
def list_scenes() -> dict:
    rows = []
    for base, kind in ((settings.scenes_dir, "bundled"), (settings.uploads_dir, "upload")):
        for p in sorted(base.iterdir() if base.exists() else []):
            if p.suffix.lower() not in imagery_io.SUPPORTED_EXT:
                continue
            side = p.with_suffix(p.suffix + ".json")
            meta = {}
            if side.exists():
                try:
                    meta = json.loads(side.read_text(encoding="utf-8"))
                except Exception:
                    meta = {}
            rows.append({
                "scene_id": meta.get("scene_id") or p.stem.split("_")[0],
                "filename": p.name, "kind": kind,
                "size_mb": round(p.stat().st_size / 1e6, 2),
                "modified": datetime.fromtimestamp(p.stat().st_mtime,
                                                   tz=timezone.utc).isoformat(timespec="seconds"),
                **{k: meta.get(k) for k in
                   ("name", "modality", "bbox", "acquisition_date", "width", "height", "bands")},
                "validation": (meta.get("metadata") or {}).get("validation"),
            })
    return {"scenes": rows, "count": len(rows)}


def _ingest_one(data: bytes, filename: str) -> dict:
    """Save, decode and validate one uploaded file.

    Returns the same shape whether the file turned out to be imagery or not.
    A file that decodes but is not overhead imagery is **not** an HTTP error -
    the upload worked, and the caller needs the verdict in order to show it
    beside the other files in a multi-file selection. What it never becomes is
    an analysable scene: the controller re-checks the verdict before any tool
    runs, so a rejected file cannot be analysed by asking for it by id later.
    """
    from ..utils import render

    name = filename or "upload.tif"
    try:
        path = imagery_io.save_upload(data, name)
    except (imagery_io.ImageLoadError, ValueError) as exc:
        return {"filename": name, "ok": False, "stage": "container",
                "error": str(exc)}

    try:
        scene = imagery_io.load_scene_file(path, scene_id=path.stem.split("_")[0])
    except imagery_io.ImageLoadError as exc:
        # Already phrased for a person; passing it through avoids stacking a
        # second prefix onto an explanation that reads fine on its own.
        path.unlink(missing_ok=True)
        return {"filename": name, "ok": False, "stage": "decode", "error": str(exc)}
    except Exception as exc:
        path.unlink(missing_ok=True)
        return {"filename": name, "ok": False, "stage": "decode",
                "error": f"Could not read '{name}': {type(exc).__name__}: {exc}"}

    verdict = scene_validation.validate_scene(scene).as_dict()
    scene.metadata["validation"] = verdict

    check = imagery_io.check_single_scene(scene)
    summary = scene.summary()
    imagery_io.write_sidecar(path, summary)

    thumb = render.png_data_uri(scene.array[::max(1, scene.shape[0] // 320)][:, ::max(
        1, scene.shape[1] // 320)])
    return {
        "filename": name,
        "ok": bool(verdict["valid"]),
        "stage": "validated" if verdict["valid"] else "rejected",
        "error": (None if verdict["valid"]
                  else scene_validation.rejection_message(scene.name,
                                                          scene_validation.Validation(
                                                              valid=False,
                                                              confidence=verdict["confidence"],
                                                              basis=verdict["basis"],
                                                              headline=verdict["headline"],
                                                              reasons=verdict["reasons"]))),
        "scene": summary,
        "validation": verdict,
        "compatibility": check,
        "thumbnail": thumb,
        "rasterio_available": imagery_io.HAS_RASTERIO,
        "note": (None if imagery_io.HAS_RASTERIO else
                 "rasterio is not installed, so GeoTIFF georeferencing and per-band metadata "
                 "were not read. Install it with: pip install rasterio"),
    }


@router.post("/scenes/upload", tags=["scenes"])
async def upload_scene(file: UploadFile = File(...)) -> dict:
    """Ingest one GeoTIFF/TIFF/PNG/JPEG and report what was actually found in it.

    Unchanged for callers that were already using it: a file that cannot be
    read is still a 400 with the reason. What is new is the ``validation``
    block, which says whether the pixels are actually overhead imagery and why.
    """
    data = await file.read()
    result = _ingest_one(data, file.filename or "upload.tif")
    if result["stage"] in ("container", "decode"):
        raise HTTPException(status_code=400, detail=result["error"])
    return result


@router.post("/scenes/upload-multiple", tags=["scenes"])
async def upload_scenes(files: list[UploadFile] = File(...)) -> dict:
    """Ingest several images in one request, validating each one separately.

    One bad file in a selection must not lose the others, so nothing here
    raises: every file gets its own row saying whether it was accepted and, if
    not, exactly why. The caller decides what to do with a partial success -
    typically analysing the valid pair and showing the rejection beside it.
    """
    if not files:
        raise HTTPException(status_code=400, detail="No files were uploaded.")
    if len(files) > 10:
        raise HTTPException(
            status_code=400,
            detail=f"{len(files)} files were sent; upload at most 10 at a time.")

    results = []
    for f in files:
        results.append(_ingest_one(await f.read(), f.filename or "upload.tif"))

    valid = [r for r in results if r["ok"]]
    return {
        "results": results,
        "count": len(results),
        "valid_count": len(valid),
        "invalid_count": len(results) - len(valid),
        "can_compare": len(valid) >= 2,
        "note": (
            "Two or more valid images were accepted; a before-and-after comparison can "
            "be run on them." if len(valid) >= 2 else
            "One valid image was accepted; attach a second one to compare two dates."
            if len(valid) == 1 else
            "None of the uploaded files were usable satellite imagery."),
    }


@router.post("/scenes/validate", tags=["scenes"])
async def validate_scene_file(file: UploadFile = File(...)) -> dict:
    """Check whether a file is satellite imagery without keeping it.

    The same test the pipeline applies, exposed on its own so the check can be
    demonstrated and audited independently of an analysis run.
    """
    import io as _io

    from PIL import Image as _Image

    data = await file.read()
    fmt = imagery_io.sniff_format(data)
    if fmt is None:
        raise HTTPException(
            status_code=400,
            detail=f"'{file.filename}' is not a TIFF, PNG, JPEG, BMP or WebP image.")
    try:
        img = _Image.open(_io.BytesIO(data))
        img.load()
        arr = np.asarray(img.convert("RGB"))
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"'{file.filename}' could not be decoded: {type(exc).__name__}: {exc}",
        ) from exc

    verdict = scene_validation.validate_array(arr)
    return {"filename": file.filename, "container": fmt,
            "width": int(arr.shape[1]), "height": int(arr.shape[0]),
            "validation": verdict.as_dict()}


@router.delete("/scenes/{scene_id}", tags=["scenes"])
def delete_scene(scene_id: str) -> dict:
    removed = []
    for p in list(settings.uploads_dir.glob(f"{scene_id}*")):
        p.unlink(missing_ok=True)
        removed.append(p.name)
    if not removed:
        raise HTTPException(status_code=404, detail=f"No uploaded scene '{scene_id}'.")
    return {"removed": removed}


# --------------------------------------------------------------------------
# Reports
# --------------------------------------------------------------------------
@router.post("/report", tags=["report"])
def build_report(payload: dict) -> dict:
    """Persist a finished analysis as a downloadable, self-contained record."""
    rid = payload.get("request_id") or f"report_{int(time.time())}"
    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    path = settings.reports_dir / f"{rid}.json"
    payload["exported_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    payload["exported_by"] = f"{settings.app_name} v{settings.version} ({settings.team})"
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return {"report_id": rid, "url": f"/api/report/{rid}", "bytes": path.stat().st_size}


@router.post("/report/pdf", tags=["report"])
def build_report_pdf(payload: dict) -> Response:
    """Render a finished analysis as a readable PDF.

    The client posts back the exact response it was given, so the PDF describes
    the result the user is actually looking at. Nothing is recomputed here - a
    second analysis could legitimately differ (a newer acquisition, a different
    cloud state), and a report that disagrees with the screen it was printed
    from would be worse than no report at all.
    """
    from ..utils import pdf_report

    if not isinstance(payload, dict) or not payload.get("request_id"):
        raise HTTPException(
            status_code=400,
            detail="Post the full analysis result you want turned into a PDF.")
    try:
        data = pdf_report.build_report_pdf(payload)
    except Exception as exc:  # pragma: no cover - surface the real reason
        raise HTTPException(
            status_code=500,
            detail=f"The PDF could not be built: {type(exc).__name__}: {exc}") from exc

    rid = str(payload["request_id"]).replace("/", "_")[:64]
    filename = f"SatQuery_AI_report_{rid}.pdf"
    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    try:
        (settings.reports_dir / filename).write_bytes(data)
    except Exception:
        pass  # serving the download matters; keeping a copy on disk does not

    return Response(
        content=data, media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Content-Length": str(len(data)),
            "X-Report-Filename": filename,
        },
    )


@router.get("/report/{report_id}", tags=["report"])
def get_report(report_id: str) -> JSONResponse:
    path = settings.reports_dir / f"{report_id}.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Report not found.")
    return JSONResponse(
        content=json.loads(path.read_text(encoding="utf-8")),
        headers={"Content-Disposition": f'attachment; filename="{report_id}.json"'},
    )
