"""HTTP API на FastAPI: сессии логина/пароля, X-API-Key, синхронные/асинхронные ручки и Web UI."""

import hmac
import os
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import quote

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from fastapi.security import APIKeyHeader
from fastapi.staticfiles import StaticFiles

from src.core.utils import ROOT
from src.schemas.recipe import Recipe
from src.service.auth import SessionManager, client_ip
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

_API_KEY_SCHEME = APIKeyHeader(
    name="X-API-Key",
    auto_error=False,
    description="Ключ доступа к сервису (если задан KOMPAS_SERVICE_API_KEY).",
)

STATIC_DIR = Path(__file__).resolve().parent / "static"


def _safe_next_url(raw: str | None) -> str:
    if not raw or not raw.startswith("/") or raw.startswith("//"):
        return "/"
    return raw


def create_app(
    settings: ServiceSettings | None = None,
    *,
    backend: VlmBackend | None = None,
    root: Path = ROOT,
) -> FastAPI:
    cfg = settings or ServiceSettings.from_env()
    engine = InferenceEngine(cfg, backend=backend, root=root)
    sessions = SessionManager(
        auth_users=cfg.auth_users,
        api_key=cfg.api_key,
        session_secret=cfg.session_secret,
        ttl_seconds=cfg.session_ttl_seconds,
    )

    app = FastAPI(
        title="KOMPAS Auto-Draft Inference API",
        version="0.4.0",
        description=(
            "Сервис восстановления 3D-геометрии механической детали по чертежу (PNG): "
            "Input Gate → 03_passport_only (Passport → Recipe) → CadQuery (STEP + STL) → карточка проверки."
        ),
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.settings = cfg
    app.state.engine = engine
    app.state.sessions = sessions

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.middleware("http")
    async def add_security_headers(request: Request, call_next: Any) -> Response:
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault("X-Frame-Options", "DENY")
        return response

    def _authenticate_request(request: Request, x_api_key: str | None) -> tuple[str | None, str]:
        if not sessions.enabled:
            return "anonymous", "open"
        if cfg.api_key and x_api_key and hmac.compare_digest(x_api_key, cfg.api_key):
            return "__api_key__", "api_key"
        cookie_user = sessions.authenticate_cookie(request)
        if cookie_user is not None:
            return cookie_user, "session"
        return None, "none"

    def require_auth(
        request: Request,
        x_api_key: Annotated[str | None, Depends(_API_KEY_SCHEME)] = None,
    ) -> str:
        principal, method = _authenticate_request(request, x_api_key)
        if principal is None:
            raise HTTPException(
                status_code=401,
                detail={
                    "code": "unauthorized",
                    "message": "Требуется вход по логину/паролю или заголовок X-API-Key",
                },
            )
        if method == "session" and request.method not in {"GET", "HEAD", "OPTIONS"}:
            fetch_site = (request.headers.get("sec-fetch-site") or "").strip().lower()
            if fetch_site and fetch_site not in {"same-origin", "none"}:
                raise HTTPException(
                    status_code=403,
                    detail={"code": "csrf_blocked", "message": "Межсайтовый запрос отклонён"},
                )
        return principal

    @app.get("/login", include_in_schema=False)
    async def login_page(request: Request) -> Response:
        if sessions.has_login_users and sessions.authenticate_cookie(request) is not None:
            return RedirectResponse(url="/", status_code=303)
        return FileResponse(
            STATIC_DIR / "login.html",
            media_type="text/html; charset=utf-8",
            headers={"Cache-Control": "no-cache"},
        )

    @app.get("/", include_in_schema=False)
    async def index_page(request: Request) -> Response:
        if sessions.has_login_users and sessions.authenticate_cookie(request) is None:
            return RedirectResponse(url="/login", status_code=303)
        return FileResponse(
            STATIC_DIR / "index.html",
            media_type="text/html; charset=utf-8",
            headers={"Cache-Control": "no-cache"},
        )

    @app.get("/openapi.json", include_in_schema=False)
    async def openapi_schema(
        request: Request,
        x_api_key: Annotated[str | None, Depends(_API_KEY_SCHEME)] = None,
    ) -> JSONResponse:
        if sessions.has_login_users:
            principal, _ = _authenticate_request(request, x_api_key)
            if principal is None:
                raise HTTPException(
                    status_code=401,
                    detail={"code": "unauthorized", "message": "Требуется авторизация"},
                )
        return JSONResponse(app.openapi())

    @app.get("/docs", include_in_schema=False)
    async def swagger_docs(
        request: Request,
        x_api_key: Annotated[str | None, Depends(_API_KEY_SCHEME)] = None,
    ) -> Response:
        if sessions.has_login_users:
            principal, _ = _authenticate_request(request, x_api_key)
            if principal is None:
                return RedirectResponse(url=f"/login?next={quote('/docs')}", status_code=303)
        return HTMLResponse(
            get_swagger_ui_html(openapi_url="/openapi.json", title=f"{app.title} — Swagger UI").body
        )

    @app.post("/api/v1/auth/login")
    async def login_submit(request: Request) -> Response:
        if not sessions.has_login_users:
            raise HTTPException(
                status_code=400,
                detail={"code": "login_disabled", "message": "Вход по логину/паролю не настроен"},
            )
        ip = client_ip(request)
        if sessions.is_rate_limited(ip):
            raise HTTPException(
                status_code=429,
                detail={
                    "code": "too_many_attempts",
                    "message": "Слишком много неудачных попыток входа. Повторите через минуту.",
                },
                headers={"Retry-After": "60"},
            )
        content_type = (request.headers.get("content-type") or "").lower()
        wants_json = "application/json" in (request.headers.get("accept") or "").lower()
        next_url = "/"
        if "application/json" in content_type:
            wants_json = True
            body = await request.json()
            username = str(body.get("username", "")).strip()
            password = str(body.get("password", ""))
            next_url = _safe_next_url(body.get("next"))
        else:
            form = await request.form()
            username = str(form.get("username", "")).strip()
            password = str(form.get("password", ""))
            next_url = _safe_next_url(str(form.get("next", "")))

        if not sessions.verify_credentials(username, password):
            sessions.record_failure(ip)
            raise HTTPException(
                status_code=401,
                detail={"code": "invalid_credentials", "message": "Неверный логин или пароль"},
            )
        sessions.clear_failures(ip)
        response: Response = (
            JSONResponse(
                status_code=200,
                content={
                    "status": "ok",
                    "username": username,
                    "next": next_url,
                    "openai_quota": engine.openai_quota_snapshot(username),
                },
            )
            if wants_json
            else RedirectResponse(url=next_url, status_code=303)
        )
        sessions.set_session_cookie(request, response, username)
        return response

    @app.post("/api/v1/auth/logout")
    async def logout_submit(request: Request) -> JSONResponse:
        response = JSONResponse(status_code=200, content={"status": "logged_out"})
        sessions.clear_session_cookies(request, response)
        return response

    @app.get("/api/v1/auth/me")
    async def auth_me(
        request: Request,
        x_api_key: Annotated[str | None, Depends(_API_KEY_SCHEME)] = None,
    ) -> dict[str, Any]:
        principal, method = _authenticate_request(request, x_api_key)
        if principal is None:
            raise HTTPException(
                status_code=401,
                detail={"code": "unauthorized", "message": "Не авторизован"},
            )
        return {
            "authenticated": True,
            "username": principal,
            "auth_method": method,
            "has_login_users": sessions.has_login_users,
            "vlm_mode": engine.backend.mode,
            "openai_quota": engine.openai_quota_snapshot(principal),
        }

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

    @app.get("/api/v1/samples", dependencies=[Depends(require_auth)])
    async def list_samples() -> dict[str, Any]:
        return {
            "default_vlm_mode": engine.backend.mode,
            "items": engine.list_samples(),
        }

    @app.get("/api/v1/samples/{pair_id}/png", dependencies=[Depends(require_auth)])
    async def get_sample_png(pair_id: str) -> FileResponse:
        try:
            path = engine.get_sample_png_path(pair_id)
        except FileNotFoundError as error:
            raise HTTPException(
                status_code=404,
                detail={"code": "sample_not_found", "message": str(error)},
            ) from error
        return FileResponse(path=path, filename=path.name, media_type="image/png")

    @app.post("/api/v1/jobs", status_code=202)
    async def submit_job(
        principal: Annotated[str, Depends(require_auth)],
        file: Annotated[UploadFile, File(description="Однолистовой чертёж в формате PNG")],
        orientation: Annotated[str | None, Form()] = None,
        pair_id: Annotated[str | None, Form()] = None,
        vlm_mode: Annotated[Literal["openai", "replay"] | None, Form()] = None,
    ) -> dict[str, Any]:
        raw_bytes = await file.read(cfg.max_upload_bytes + 1)
        try:
            job, _ = engine.submit_drawing_job(
                raw_bytes=raw_bytes,
                filename=file.filename or "drawing.png",
                orientation=orientation,
                pair_id=pair_id,
                vlm_mode_override=vlm_mode,
                principal=principal,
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

    @app.get("/api/v1/jobs/{job_id}", dependencies=[Depends(require_auth)])
    async def get_job_status(job_id: str) -> dict[str, Any]:
        job = engine.get_job(job_id)
        if job is None:
            raise HTTPException(
                status_code=404, detail={"code": "job_not_found", "message": f"Задача {job_id} не найдена"}
            )
        return job.to_dict()

    @app.get("/api/v1/jobs/{job_id}/artifacts/{artifact_name}", dependencies=[Depends(require_auth)])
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

    @app.post("/api/v1/generate")
    async def generate_sync(
        principal: Annotated[str, Depends(require_auth)],
        file: Annotated[UploadFile, File(description="Однолистовой чертёж в формате PNG")],
        orientation: Annotated[str | None, Form()] = None,
        pair_id: Annotated[str | None, Form()] = None,
        vlm_mode: Annotated[Literal["openai", "replay"] | None, Form()] = None,
    ) -> JSONResponse:
        raw_bytes = await file.read(cfg.max_upload_bytes + 1)
        try:
            _, task = engine.submit_drawing_job(
                raw_bytes=raw_bytes,
                filename=file.filename or "drawing.png",
                orientation=orientation,
                pair_id=pair_id,
                vlm_mode_override=vlm_mode,
                principal=principal,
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

    @app.post("/api/v1/build", dependencies=[Depends(require_auth)])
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
