"""Оркестратор инференса: Input Gate, очередь, семафоры VLM/CAD и хранилище артефактов."""

import asyncio
import os
import resource
import sys
import time
import uuid
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Any, Literal

from PIL import Image, UnidentifiedImageError

from src.cad.worker import build_recipe
from src.core.utils import ROOT, atomic, error_details, read_json, redact, sha256_bytes, write_json
from src.llm.image import prepare_image
from src.schemas.recipe import Recipe
from src.service.backends import (
    OpenAIVlmBackend,
    ReplayVlmBackend,
    StageFailure,
    VlmBackend,
    build_backend,
)
from src.service.card import build_verification_card
from src.service.config import ServiceSettings

ALLOWED_ARTIFACTS = frozenset(
    {"model.step", "model.stl", "passport.json", "recipe.json", "card.md", "card.json"}
)
ACTIVE_STATUSES = frozenset({"queued", "reading_passport", "building_recipe", "compiling_cad"})


class InputGateError(ValueError):
    """Отклонение некорректного чертежа до постановки в очередь VLM."""

    def __init__(self, message: str, *, code: str, status_code: int = 422) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code


class QueueFullError(RuntimeError):
    """Отказ при переполнении очереди активных задач (backpressure 429)."""


def current_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return round(rss / (1024 * 1024), 2)
    return round(rss / 1024, 2)


@dataclass
class JobState:
    job_id: str
    kind: str
    status: str
    vlm_mode: str
    created_at_unix: float
    job_dir: Path
    pair_id: str | None = None
    orientation: str | None = None
    matched_case: str | None = None
    replay_fallback: bool = False
    input_info: dict[str, Any] | None = None
    timings_ms: dict[str, float] = field(default_factory=dict)
    usage: dict[str, int] | None = None
    cad: dict[str, Any] | None = None
    card_summary: dict[str, Any] | None = None
    artifacts: dict[str, str] = field(default_factory=dict)
    error: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "job_id": self.job_id,
            "kind": self.kind,
            "status": self.status,
            "vlm_mode": self.vlm_mode,
            "created_at_unix": self.created_at_unix,
            "pair_id": self.pair_id,
            "orientation": self.orientation,
            "matched_case": self.matched_case,
            "replay_fallback": self.replay_fallback,
            "input": self.input_info,
            "timings_ms": self.timings_ms,
            "usage": self.usage,
            "cad": self.cad,
            "card_summary": self.card_summary,
            "artifacts": {
                name: f"/api/v1/jobs/{self.job_id}/artifacts/{name}" for name in sorted(self.artifacts)
            },
            "error": self.error,
        }
        return redact(payload)


class InferenceEngine:
    """Управляет жизненным циклом задач, очередями, семафорами и артефактами."""

    def __init__(
        self,
        settings: ServiceSettings,
        *,
        backend: VlmBackend | None = None,
        root: Path = ROOT,
    ) -> None:
        self.settings = settings
        self.root = root
        self._custom_backend = backend is not None
        self.backend = backend or build_backend(settings, root=root)
        self._backends_by_mode: dict[str, VlmBackend] = {self.backend.mode: self.backend}
        self.settings.storage_dir.mkdir(parents=True, exist_ok=True)
        self.quota_path = self.settings.storage_dir / "openai_daily_quota.json"
        self.vlm_semaphore = asyncio.Semaphore(settings.max_concurrent_vlm)
        self.cad_semaphore = asyncio.Semaphore(settings.max_concurrent_cad)
        self.jobs: dict[str, JobState] = {}
        self.tasks: dict[str, asyncio.Task[JobState]] = {}
        self.started_at = time.monotonic()
        self.vlm_active = 0
        self.cad_active = 0
        self.counters: dict[str, int] = {
            "jobs_total": 0,
            "jobs_succeeded": 0,
            "jobs_failed": 0,
            "jobs_rejected": 0,
        }

    def active_count(self) -> int:
        return sum(1 for job in self.jobs.values() if job.status in ACTIVE_STATUSES)

    def metrics_snapshot(self) -> dict[str, Any]:
        return {
            "vlm_mode": self.backend.mode,
            "uptime_seconds": round(time.monotonic() - self.started_at, 2),
            "in_flight": self.active_count(),
            "max_queue_size": self.settings.max_queue_size,
            "vlm_active": self.vlm_active,
            "max_concurrent_vlm": self.settings.max_concurrent_vlm,
            "cad_active": self.cad_active,
            "max_concurrent_cad": self.settings.max_concurrent_cad,
            "rss_mb": current_rss_mb(),
            **self.counters,
        }

    def _validate_input_gate(self, raw_bytes: bytes, filename: str) -> dict[str, Any]:
        if not raw_bytes:
            raise InputGateError("Загруженный файл пуст", code="empty_file", status_code=422)
        if len(raw_bytes) > self.settings.max_upload_bytes:
            raise InputGateError(
                f"Размер файла {len(raw_bytes)} байт превышает лимит {self.settings.max_upload_bytes} байт",
                code="payload_too_large",
                status_code=413,
            )
        try:
            with Image.open(BytesIO(raw_bytes)) as image:
                if image.format != "PNG":
                    raise InputGateError(
                        f"Ожидается статический PNG, получен формат {image.format or 'unknown'}",
                        code="unsupported_format",
                        status_code=422,
                    )
                if getattr(image, "n_frames", 1) != 1:
                    raise InputGateError(
                        "Многокадровые PNG не поддерживаются",
                        code="animated_png",
                        status_code=422,
                    )
                width, height = image.size
                if width * height > self.settings.max_image_pixels:
                    raise InputGateError(
                        f"Слишком высокое разрешение ({width}x{height}): превышен лимит пикселей",
                        code="too_many_pixels",
                        status_code=422,
                    )
                if max(width, height) < self.settings.min_image_side_px:
                    raise InputGateError(
                        f"Слишком низкое разрешение ({width}x{height}): требуется сторона >= "
                        f"{self.settings.min_image_side_px} px для читаемости размерных надписей",
                        code="low_resolution",
                        status_code=422,
                    )
                image.verify()
        except InputGateError:
            raise
        except (UnidentifiedImageError, OSError, ValueError) as error:
            raise InputGateError(
                f"Повреждённый или нечитаемый PNG ({filename}): {error}",
                code="corrupted_png",
                status_code=422,
            ) from error
        return {"filename": filename, "sha256": sha256_bytes(raw_bytes), "bytes": len(raw_bytes)}

    def _persist_job(self, job: JobState) -> None:
        write_json(job.job_dir / "job.json", job.to_dict())

    def _select_backend(self, vlm_mode_override: Literal["openai", "replay"] | None) -> VlmBackend:
        if vlm_mode_override is None or self._custom_backend:
            return self.backend
        if vlm_mode_override == "openai":
            if (
                self.settings.vlm_base_url.rstrip("/") == "https://api.openai.com/v1"
                and not os.environ.get("OPENAI_API_KEY", "").strip()
            ):
                raise InputGateError(
                    "На сервере не настроен OPENAI_API_KEY для боевого режима openai",
                    code="openai_key_missing",
                    status_code=503,
                )
            if "openai" not in self._backends_by_mode:
                self._backends_by_mode["openai"] = OpenAIVlmBackend(self.settings, root=self.root)
            return self._backends_by_mode["openai"]
        if "replay" not in self._backends_by_mode:
            self._backends_by_mode["replay"] = ReplayVlmBackend(self.settings, root=self.root)
        return self._backends_by_mode["replay"]

    def list_samples(self) -> list[dict[str, str]]:
        """Возвращает безопасный список чертежей из data/manifest.json без target_mesh."""
        manifest_path = self.root / "data/manifest.json"
        if not manifest_path.is_file():
            return []
        manifest = read_json(manifest_path)
        items: list[dict[str, str]] = []
        for entry in manifest.get("items", []):
            pair_id = str(entry.get("pair_id", "")).upper()
            rel_png = str((entry.get("input_png") or {}).get("path", ""))
            if not pair_id or not rel_png:
                continue
            if not (self.root / "data" / rel_png).is_file():
                continue
            items.append(
                {
                    "pair_id": pair_id,
                    "name": str(entry.get("name") or pair_id),
                    "split": str(entry.get("split") or "dev"),
                    "orientation": str(entry.get("orientation") or ""),
                }
            )
        items.sort(key=lambda item: (0 if item["split"] == "val" else 1, item["pair_id"]))
        return items

    def get_sample_png_path(self, pair_id: str) -> Path:
        target = pair_id.strip().upper()
        for item in self.list_samples():
            if item["pair_id"] == target:
                return self.root / "data/input" / f"{target}.png"
        raise FileNotFoundError(f"Пример {pair_id} не найден")

    @staticmethod
    def _current_utc_day() -> str:
        return time.strftime("%Y-%m-%d", time.gmtime())

    def _read_daily_openai_used(self) -> int:
        today = self._current_utc_day()
        if not self.quota_path.is_file():
            return 0
        try:
            data = read_json(self.quota_path)
            if data.get("date") == today:
                return max(0, int(data.get("used", 0)))
        except (OSError, ValueError, TypeError):
            return 0
        return 0

    def _increment_daily_openai_used(self) -> int:
        today = self._current_utc_day()
        used = self._read_daily_openai_used() + 1
        write_json(self.quota_path, {"date": today, "used": used})
        return used

    def openai_quota_snapshot(self, principal: str | None = None) -> dict[str, Any]:
        limit = self.settings.daily_openai_limit
        used = self._read_daily_openai_used()
        unlimited = limit <= 0 or principal in {"admin", "__api_key__"}
        return {
            "date_utc": self._current_utc_day(),
            "limit": None if unlimited else limit,
            "used": used,
            "remaining": None if unlimited else max(0, limit - used),
            "unlimited": unlimited,
        }

    def submit_drawing_job(
        self,
        *,
        raw_bytes: bytes,
        filename: str,
        orientation: str | None = None,
        pair_id: str | None = None,
        vlm_mode_override: Literal["openai", "replay"] | None = None,
        principal: str | None = None,
    ) -> tuple[JobState, asyncio.Task[JobState]]:
        gate_started = time.monotonic()
        if self.active_count() >= self.settings.max_queue_size:
            self.counters["jobs_rejected"] += 1
            raise QueueFullError(
                f"Очередь сервиса заполнена ({self.settings.max_queue_size} активных задач). Повторите позже."
            )
        chosen_backend = self._select_backend(vlm_mode_override)
        try:
            raw_meta = self._validate_input_gate(raw_bytes, filename)
        except InputGateError:
            self.counters["jobs_rejected"] += 1
            raise

        if chosen_backend.mode == "openai":
            quota = self.openai_quota_snapshot(principal)
            if not quota["unlimited"] and int(quota["remaining"] or 0) <= 0:
                self.counters["jobs_rejected"] += 1
                raise InputGateError(
                    f"Исчерпан суточный лимит живых запросов OpenAI ({quota['limit']} в сутки). "
                    "Переключите режим на «Быстрое демо (Replay)».",
                    code="daily_openai_limit_exceeded",
                    status_code=429,
                )
            self._increment_daily_openai_used()

        job_id = uuid.uuid4().hex[:12]
        job_dir = self.settings.storage_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        input_path = job_dir / "input.png"
        atomic(input_path, raw_bytes)
        image_b64, image_info = prepare_image(input_path, self.settings.max_image_side_px)
        resolved_orientation, resolved_pair = chosen_backend.resolve_orientation(
            explicit_orientation=orientation,
            image_sha256=raw_meta["sha256"],
            pair_id=pair_id,
        )
        gate_ms = round((time.monotonic() - gate_started) * 1000.0, 2)

        job = JobState(
            job_id=job_id,
            kind="drawing_to_cad",
            status="queued",
            vlm_mode=chosen_backend.mode,
            created_at_unix=time.time(),
            job_dir=job_dir,
            pair_id=resolved_pair,
            orientation=resolved_orientation,
            input_info=image_info,
            timings_ms={"gate_ms": gate_ms},
        )
        self.counters["jobs_total"] += 1
        self.jobs[job_id] = job
        self._persist_job(job)

        task = asyncio.create_task(
            self._run_drawing_job(
                job=job,
                backend=chosen_backend,
                image_b64=image_b64,
                image_sha256=raw_meta["sha256"],
            )
        )
        self.tasks[job_id] = task
        task.add_done_callback(lambda _: self.tasks.pop(job_id, None))
        return job, task

    async def _run_drawing_job(
        self,
        *,
        job: JobState,
        backend: VlmBackend,
        image_b64: str,
        image_sha256: str,
    ) -> JobState:
        started = time.monotonic()
        try:
            assert job.orientation is not None
            vlm_wait_started = time.monotonic()
            async with self.vlm_semaphore:
                job.timings_ms["vlm_queue_wait_ms"] = round((time.monotonic() - vlm_wait_started) * 1000.0, 2)
                self.vlm_active += 1
                try:
                    job.status = "reading_passport"
                    self._persist_job(job)
                    stage1 = await backend.run_passport(
                        image_b64=image_b64,
                        image_sha256=image_sha256,
                        orientation=job.orientation,
                        pair_id=job.pair_id,
                        raw_directory=job.job_dir / "debug/passport",
                    )
                    passport = stage1["passport"]
                    job.matched_case = stage1.get("matched_case")
                    job.replay_fallback = bool(stage1.get("replay_fallback", False))
                    job.timings_ms["passport_ms"] = round(stage1["seconds"] * 1000.0, 2)
                    write_json(job.job_dir / "passport.json", passport.model_dump(mode="json"))
                    job.artifacts["passport.json"] = str(job.job_dir / "passport.json")

                    job.status = "building_recipe"
                    self._persist_job(job)
                    stage2 = await backend.run_recipe(
                        passport=passport,
                        image_sha256=image_sha256,
                        orientation=job.orientation,
                        pair_id=job.pair_id,
                        reading_usage=stage1["usage"],
                        reading_seconds=stage1["seconds"],
                        raw_directory=job.job_dir / "debug/recipe",
                    )
                    recipe = stage2["recipe"]
                    job.timings_ms["recipe_ms"] = round(stage2["seconds"] * 1000.0, 2)
                    write_json(job.job_dir / "recipe.json", recipe.model_dump(mode="json"))
                    job.artifacts["recipe.json"] = str(job.job_dir / "recipe.json")

                    job.usage = {
                        "input_tokens": int(stage1["usage"]["input_tokens"])
                        + int(stage2["usage"]["input_tokens"]),
                        "output_tokens": int(stage1["usage"]["output_tokens"])
                        + int(stage2["usage"]["output_tokens"]),
                    }
                finally:
                    self.vlm_active -= 1

            cad_wait_started = time.monotonic()
            async with self.cad_semaphore:
                job.timings_ms["cad_queue_wait_ms"] = round((time.monotonic() - cad_wait_started) * 1000.0, 2)
                self.cad_active += 1
                try:
                    job.status = "compiling_cad"
                    self._persist_job(job)
                    cad_started = time.monotonic()
                    cad_res = await build_recipe(
                        recipe.model_dump(mode="json"),
                        job.job_dir,
                        job.job_dir / "debug/cad",
                        self.settings.cad_settings(),
                        self.settings.cad_timeout_seconds,
                        export_step=True,
                    )
                    job.timings_ms["cad_ms"] = round((time.monotonic() - cad_started) * 1000.0, 2)
                finally:
                    self.cad_active -= 1

            if cad_res["status"] != "success":
                err = cad_res.get("error") or {"message": "Ошибка сборки CadQuery"}
                raise StageFailure(
                    str(err.get("message") or "Ошибка сборки CadQuery"),
                    failure_kind=cad_res.get("failure_kind", "generation"),
                    details=err,
                )

            job.cad = cad_res["cad"]
            job.artifacts["model.stl"] = str(job.job_dir / "model.stl")
            job.artifacts["model.step"] = str(job.job_dir / "model.step")

            card_dict, card_md = build_verification_card(passport, recipe, job.cad)
            write_json(job.job_dir / "card.json", card_dict)
            atomic(job.job_dir / "card.md", card_md.encode("utf-8"))
            job.artifacts["card.json"] = str(job.job_dir / "card.json")
            job.artifacts["card.md"] = str(job.job_dir / "card.md")
            job.card_summary = {
                "requires_manual_attention": card_dict["requires_manual_attention"],
                "manual_checks_count": len(card_dict["manual_checks"]),
                "extents_mm": card_dict["geometry"]["extents_mm"],
                "volume_mm3": card_dict["geometry"]["volume_mm3"],
            }
            job.status = "succeeded"
            self.counters["jobs_succeeded"] += 1
        except StageFailure as error:
            job.status = "failed"
            job.error = {"failure_kind": error.failure_kind, **error.details}
            self.counters["jobs_failed"] += 1
        except Exception as error:  # noqa: BLE001 — фиксируем статус и диагностику сбоя в задаче.
            job.status = "failed"
            job.error = {
                "failure_kind": "infrastructure",
                **error_details(error, "оркестратор инференса"),
            }
            self.counters["jobs_failed"] += 1
        finally:
            job.timings_ms["total_ms"] = round((time.monotonic() - started) * 1000.0, 2)
            self._persist_job(job)
        return job

    async def build_from_recipe(self, recipe: Recipe) -> JobState:
        if self.active_count() >= self.settings.max_queue_size:
            self.counters["jobs_rejected"] += 1
            raise QueueFullError("Очередь сервиса заполнена")

        job_id = uuid.uuid4().hex[:12]
        job_dir = self.settings.storage_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        job = JobState(
            job_id=job_id,
            kind="recipe_to_cad",
            status="compiling_cad",
            vlm_mode="deterministic_cad",
            created_at_unix=time.time(),
            job_dir=job_dir,
        )
        self.counters["jobs_total"] += 1
        self.jobs[job_id] = job
        write_json(job_dir / "recipe.json", recipe.model_dump(mode="json"))
        job.artifacts["recipe.json"] = str(job_dir / "recipe.json")

        started = time.monotonic()
        try:
            cad_wait_started = time.monotonic()
            async with self.cad_semaphore:
                job.timings_ms["cad_queue_wait_ms"] = round((time.monotonic() - cad_wait_started) * 1000.0, 2)
                self.cad_active += 1
                try:
                    cad_started = time.monotonic()
                    cad_res = await build_recipe(
                        recipe.model_dump(mode="json"),
                        job_dir,
                        job_dir / "debug/cad",
                        self.settings.cad_settings(),
                        self.settings.cad_timeout_seconds,
                        export_step=True,
                    )
                    job.timings_ms["cad_ms"] = round((time.monotonic() - cad_started) * 1000.0, 2)
                finally:
                    self.cad_active -= 1
            if cad_res["status"] != "success":
                err = cad_res.get("error") or {"message": "Ошибка сборки CadQuery"}
                raise StageFailure(
                    str(err.get("message") or "Ошибка сборки CadQuery"),
                    failure_kind=cad_res.get("failure_kind", "generation"),
                    details=err,
                )
            job.cad = cad_res["cad"]
            job.artifacts["model.stl"] = str(job_dir / "model.stl")
            job.artifacts["model.step"] = str(job_dir / "model.step")
            job.status = "succeeded"
            self.counters["jobs_succeeded"] += 1
        except StageFailure as error:
            job.status = "failed"
            job.error = {"failure_kind": error.failure_kind, **error.details}
            self.counters["jobs_failed"] += 1
        except Exception as error:  # noqa: BLE001 — фиксируем сбой сборки.
            job.status = "failed"
            job.error = {"failure_kind": "infrastructure", **error_details(error, "сборка рецепта")}
            self.counters["jobs_failed"] += 1
        finally:
            job.timings_ms["total_ms"] = round((time.monotonic() - started) * 1000.0, 2)
            self._persist_job(job)
        return job

    def get_job(self, job_id: str) -> JobState | None:
        return self.jobs.get(job_id)

    def get_artifact_path(self, job_id: str, artifact_name: str) -> tuple[JobState, Path]:
        if artifact_name not in ALLOWED_ARTIFACTS:
            raise FileNotFoundError(f"Неизвестный артефакт: {artifact_name}")
        job = self.jobs.get(job_id)
        if job is None:
            raise KeyError(job_id)
        if job.status in ACTIVE_STATUSES:
            raise RuntimeError("Задача ещё выполняется")
        raw_path = job.artifacts.get(artifact_name)
        if not raw_path:
            raise FileNotFoundError(f"Артефакт {artifact_name} отсутствует у задачи {job_id}")
        path = Path(raw_path)
        if not path.is_file():
            raise FileNotFoundError(f"Файл {artifact_name} не найден на диске")
        return job, path
