"""HTTP API на FastAPI: синхронные и асинхронные ручки инференса, проверки и скачивания STEP/STL."""

import hmac
import os
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from src.core.utils import ROOT
from src.schemas.recipe import Recipe
from src.service.backends import VlmBackend
from src.service.config import ServiceSettings
from src.service.engine import InferenceEngine, InputGateError, QueueFullError

_MEDIA_TYPES = {
    "model.step": "application/step",
    "model.stl": "model/stl",
    "passport.json": "application/json",
    "recipe.json": "application/json",
    "card.json": "application/json",
    "card.md": "text/markdown; charset=utf-8",
}


def create_app(
    settings: ServiceSettings | None = None,
    *,
    backend: VlmBackend | None = None,
    root: Path = ROOT,
) -> FastAPI:
    cfg = settings or ServiceSettings.from_env()
    engine = InferenceEngine(cfg, backend=backend, root=root)

    app = FastAPI(
        title="KOMPAS Auto-Draft Inference API",
        version="0.4.0",
        description=(
            "Сервис восстановления 3D-геометрии механической детали по чертежу (PNG): "
            "Input Gate → 03_passport_only (Passport → Recipe) → CadQuery (STEP + STL) → карточка проверки."
        ),
    )
    app.state.settings = cfg
    app.state.engine = engine

    def require_api_key(
        x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
    ) -> None:
        if not cfg.api_key:
            return
        if not x_api_key or not hmac.compare_digest(x_api_key, cfg.api_key):
            raise HTTPException(
                status_code=401,
                detail={"code": "unauthorized", "message": "Требуется корректный заголовок X-API-Key"},
            )

    @app.get("/health")
    async def health() -> dict[str, Any]:
        snap = engine.metrics_snapshot()
        return {
            "status": "ok",
            "version": app.version,
            "vlm_mode": snap["vlm_mode"],
            "uptime_seconds": snap["uptime_seconds"],
        }

    @app.get("/ready")
    async def ready() -> JSONResponse:
        snap = engine.metrics_snapshot()
        prompts_ok = all(
            (root / rel).is_file() for rel in ("prompts/drawing_passport.md", "prompts/cad_builder.md")
        )
        key_missing = (
            cfg.resolved_vlm_mode() == "openai"
            and cfg.vlm_base_url.rstrip("/") == "https://api.openai.com/v1"
            and not os.environ.get("OPENAI_API_KEY", "").strip()
        )
        if not prompts_ok or key_missing:
            reasons = []
            if not prompts_ok:
                reasons.append("Отсутствуют файлы промптов в prompts/")
            if key_missing:
                reasons.append("Задан режим openai без OPENAI_API_KEY")
            return JSONResponse(
                status_code=503,
                content={"status": "not_ready", "reasons": reasons, **snap},
            )
        return JSONResponse(status_code=200, content={"status": "ready", **snap})

    @app.post("/api/v1/jobs", status_code=202, dependencies=[Depends(require_api_key)])
    async def submit_job(
        file: Annotated[UploadFile, File(description="Однолистовой чертёж в формате PNG")],
        orientation: Annotated[str | None, Form()] = None,
        pair_id: Annotated[str | None, Form()] = None,
    ) -> dict[str, Any]:
        raw_bytes = await file.read(cfg.max_upload_bytes + 1)
        try:
            job, _ = engine.submit_drawing_job(
                raw_bytes=raw_bytes,
                filename=file.filename or "drawing.png",
                orientation=orientation,
                pair_id=pair_id,
            )
        except QueueFullError as error:
            raise HTTPException(
                status_code=429,
                detail={"code": "queue_full", "message": str(error)},
                headers={"Retry-After": "5"},
            ) from error
        except InputGateError as error:
            raise HTTPException(
                status_code=error.status_code,
                detail={"code": error.code, "message": str(error)},
            ) from error
        return {
            "job_id": job.job_id,
            "status": job.status,
            "vlm_mode": job.vlm_mode,
            "status_url": f"/api/v1/jobs/{job.job_id}",
            "artifacts_base_url": f"/api/v1/jobs/{job.job_id}/artifacts",
        }

    @app.get("/api/v1/jobs/{job_id}", dependencies=[Depends(require_api_key)])
    async def get_job_status(job_id: str) -> dict[str, Any]:
        job = engine.get_job(job_id)
        if job is None:
            raise HTTPException(
                status_code=404, detail={"code": "job_not_found", "message": f"Задача {job_id} не найдена"}
            )
        return job.to_dict()

    @app.get("/api/v1/jobs/{job_id}/artifacts/{artifact_name}", dependencies=[Depends(require_api_key)])
    async def download_artifact(job_id: str, artifact_name: str) -> FileResponse:
        try:
            _, path = engine.get_artifact_path(job_id, artifact_name)
        except KeyError as error:
            raise HTTPException(
                status_code=404, detail={"code": "job_not_found", "message": f"Задача {job_id} не найдена"}
            ) from error
        except RuntimeError as error:
            raise HTTPException(
                status_code=409, detail={"code": "job_not_finished", "message": str(error)}
            ) from error
        except FileNotFoundError as error:
            raise HTTPException(
                status_code=404, detail={"code": "artifact_not_found", "message": str(error)}
            ) from error
        return FileResponse(
            path=path,
            filename=artifact_name,
            media_type=_MEDIA_TYPES.get(artifact_name, "application/octet-stream"),
        )

    @app.post("/api/v1/generate", dependencies=[Depends(require_api_key)])
    async def generate_sync(
        file: Annotated[UploadFile, File(description="Однолистовой чертёж в формате PNG")],
        orientation: Annotated[str | None, Form()] = None,
        pair_id: Annotated[str | None, Form()] = None,
    ) -> JSONResponse:
        raw_bytes = await file.read(cfg.max_upload_bytes + 1)
        try:
            _, task = engine.submit_drawing_job(
                raw_bytes=raw_bytes,
                filename=file.filename or "drawing.png",
                orientation=orientation,
                pair_id=pair_id,
            )
        except QueueFullError as error:
            raise HTTPException(
                status_code=429,
                detail={"code": "queue_full", "message": str(error)},
                headers={"Retry-After": "5"},
            ) from error
        except InputGateError as error:
            raise HTTPException(
                status_code=error.status_code,
                detail={"code": error.code, "message": str(error)},
            ) from error

        finished = await task
        payload = finished.to_dict()
        if finished.status != "succeeded":
            failure_kind = (finished.error or {}).get("failure_kind")
            status_code = 422 if failure_kind == "generation" else 502
            return JSONResponse(status_code=status_code, content=payload)
        return JSONResponse(status_code=200, content=payload)

    @app.post("/api/v1/build", dependencies=[Depends(require_api_key)])
    async def build_from_recipe_sync(recipe: Recipe) -> JSONResponse:
        try:
            finished = await engine.build_from_recipe(recipe)
        except QueueFullError as error:
            raise HTTPException(
                status_code=429,
                detail={"code": "queue_full", "message": str(error)},
                headers={"Retry-After": "5"},
            ) from error
        payload = finished.to_dict()
        if finished.status != "succeeded":
            failure_kind = (finished.error or {}).get("failure_kind")
            status_code = 422 if failure_kind == "generation" else 500
            return JSONResponse(status_code=status_code, content=payload)
        return JSONResponse(status_code=200, content=payload)

    return app
