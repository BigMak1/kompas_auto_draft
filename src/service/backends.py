"""Бэкенды VLM для сервиса инференса: боевой OpenAI/vLLM и офлайн Replay."""

import asyncio
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from src.core.utils import ROOT, read_json, sha256_bytes
from src.llm import client as llm_client
from src.schemas.passport import Passport
from src.schemas.recipe import Recipe
from src.service.config import ServiceSettings

DEFAULT_ORIENTATION = (
    "Ось детали совпадает с осью Z (центр в (0, 0)), база Z=0 на нижнем/левом торце, "
    "+Z направлена вдоль детали, размеры в миллиметрах."
)

_FALLBACK_PASSPORT: dict[str, Any] = {
    "schema_version": "drawing-passport-2",
    "views": [
        {
            "id": "v1",
            "label": "Фронтальный разрез",
            "kind": "section",
            "description": "Синтетический тестовый чертёж втулки: ось Z вертикальна, база Z=0 снизу.",
        }
    ],
    "coordinates": {
        "origin": "Центр нижнего торца втулки (0, 0, 0).",
        "axis_z": "Ось симметрии втулки, +Z вверх.",
        "front_view_id": "v1",
        "status": "observed",
    },
    "features": [
        {
            "id": "f1",
            "kind": "цилиндрический корпус",
            "description": "Наружный цилиндр втулки диаметром 40 мм и высотой 30 мм.",
            "view_ids": ["v1"],
            "status": "observed",
        },
        {
            "id": "f2",
            "kind": "сквозное отверстие",
            "description": "Центральное сквозное отверстие диаметром 20 мм.",
            "view_ids": ["v1"],
            "status": "observed",
        },
    ],
    "dimensions": [
        {
            "id": "d1",
            "name": "Наружный диаметр",
            "raw": "Ø40",
            "value": 40.0,
            "unit": "mm",
            "view_id": "v1",
            "feature_id": "f1",
            "reading_status": "observed",
            "binding_status": "observed",
        },
        {
            "id": "d2",
            "name": "Диаметр отверстия",
            "raw": "Ø20",
            "value": 20.0,
            "unit": "mm",
            "view_id": "v1",
            "feature_id": "f2",
            "reading_status": "observed",
            "binding_status": "observed",
        },
        {
            "id": "d3",
            "name": "Высота втулки",
            "raw": "30",
            "value": 30.0,
            "unit": "mm",
            "view_id": "v1",
            "feature_id": "f1",
            "reading_status": "observed",
            "binding_status": "observed",
        },
    ],
    "relations": [],
    "general_notes": [],
    "unresolved": [],
}

_FALLBACK_RECIPE: dict[str, Any] = {
    "steps": [
        {
            "action": "add",
            "profile": {"kind": "circle", "x": 0.0, "y": 0.0, "radius": 20.0},
            "z": 0.0,
            "depth": 30.0,
            "direction": "+Z",
        },
        {
            "action": "cut",
            "profile": {"kind": "circle", "x": 0.0, "y": 0.0, "radius": 10.0},
            "z": 0.0,
            "depth": 30.0,
            "direction": "+Z",
        },
    ]
}


@dataclass(frozen=True)
class ReplayEntry:
    case_id: str
    pair_id: str
    orientation: str
    passport: dict[str, Any]
    recipe: dict[str, Any]
    reading_usage: dict[str, int]
    builder_usage: dict[str, int]


class StageFailure(RuntimeError):
    """Ошибка этапа инференса с классификацией (generation | infrastructure)."""

    def __init__(self, message: str, *, failure_kind: str, details: dict[str, Any]) -> None:
        super().__init__(message)
        self.failure_kind = failure_kind
        self.details = details


class VlmBackend(Protocol):
    mode: str

    def resolve_orientation(
        self,
        *,
        explicit_orientation: str | None,
        image_sha256: str,
        pair_id: str | None,
    ) -> tuple[str, str | None]: ...

    async def run_passport(
        self,
        *,
        image_b64: str,
        image_sha256: str,
        orientation: str,
        pair_id: str | None,
        raw_directory: Path,
    ) -> dict[str, Any]: ...

    async def run_recipe(
        self,
        *,
        passport: Passport,
        image_sha256: str,
        orientation: str,
        pair_id: str | None,
        reading_usage: dict[str, int],
        reading_seconds: float,
        raw_directory: Path,
    ) -> dict[str, Any]: ...


def load_prompts(root: Path = ROOT) -> dict[str, dict[str, str]]:
    prompts: dict[str, dict[str, str]] = {}
    for role, rel in (
        ("passport", "prompts/drawing_passport.md"),
        ("builder", "prompts/cad_builder.md"),
    ):
        path = root / rel
        if not path.is_file():
            raise FileNotFoundError(f"Отсутствует файл промпта: {path}")
        raw = path.read_bytes()
        prompts[role] = {
            "path": rel,
            "sha256": sha256_bytes(raw),
            "text": raw.decode("utf-8"),
        }
    return prompts


def load_manifest_index(root: Path = ROOT) -> tuple[dict[str, dict[str, str]], dict[str, dict[str, str]]]:
    """Индексирует разрешённые поля (pair_id, orientation) из data/manifest.json без target_mesh."""
    manifest_path = root / "data/manifest.json"
    if not manifest_path.is_file():
        return {}, {}
    manifest = read_json(manifest_path)
    by_sha: dict[str, dict[str, str]] = {}
    by_pair: dict[str, dict[str, str]] = {}
    for item in manifest.get("items", []):
        pair_id = str(item.get("pair_id", "")).upper()
        orientation = str(item.get("orientation", "")).strip()
        sha = str((item.get("input_png") or {}).get("sha256", ""))
        if not pair_id or not orientation:
            continue
        meta = {"pair_id": pair_id, "orientation": orientation}
        by_pair[pair_id] = meta
        if sha:
            by_sha[sha] = meta
    return by_sha, by_pair


class _BaseBackend:
    def __init__(self, settings: ServiceSettings, root: Path = ROOT) -> None:
        self.settings = settings
        self.root = root
        self.prompts = load_prompts(root)
        self.manifest_by_sha, self.manifest_by_pair = load_manifest_index(root)

    def resolve_orientation(
        self,
        *,
        explicit_orientation: str | None,
        image_sha256: str,
        pair_id: str | None,
    ) -> tuple[str, str | None]:
        resolved_pair = pair_id.upper() if pair_id else None
        meta = self.manifest_by_sha.get(image_sha256) or (
            self.manifest_by_pair.get(resolved_pair) if resolved_pair else None
        )
        if meta and not resolved_pair:
            resolved_pair = meta["pair_id"]
        if explicit_orientation and explicit_orientation.strip():
            return explicit_orientation.strip(), resolved_pair
        if meta:
            return meta["orientation"], resolved_pair
        return DEFAULT_ORIENTATION, resolved_pair


class OpenAIVlmBackend(_BaseBackend):
    mode = "openai"

    async def run_passport(
        self,
        *,
        image_b64: str,
        image_sha256: str,
        orientation: str,
        pair_id: str | None,
        raw_directory: Path,
    ) -> dict[str, Any]:
        del image_sha256, pair_id
        raw_directory.mkdir(parents=True, exist_ok=True)
        response = await llm_client.request(
            settings=self.settings.agent_settings(),
            instructions=self.prompts["passport"]["text"],
            image=image_b64,
            text=orientation,
            output_type=Passport,
            max_tokens=self.settings.reading_max_output_tokens,
            timeout=self.settings.route_timeout_seconds,
            raw_directory=raw_directory,
            tracing=False,
            base_url=self.settings.vlm_base_url,
        )
        if response["status"] != "success":
            err = response.get("error") or {"message": "Ошибка чтения паспорта VLM"}
            raise StageFailure(
                str(err.get("summary") or err.get("message") or "Ошибка этапа чтения"),
                failure_kind=response.get("failure_kind", "infrastructure"),
                details=err,
            )
        passport = Passport.model_validate(response["output"])
        return {
            "passport": passport,
            "usage": response["usage"],
            "seconds": float(response.get("seconds", 0.0)),
            "matched_case": None,
            "replay_fallback": False,
        }

    async def run_recipe(
        self,
        *,
        passport: Passport,
        image_sha256: str,
        orientation: str,
        pair_id: str | None,
        reading_usage: dict[str, int],
        reading_seconds: float,
        raw_directory: Path,
    ) -> dict[str, Any]:
        del image_sha256, pair_id
        raw_directory.mkdir(parents=True, exist_ok=True)
        remaining_tokens = self.settings.max_output_tokens - int(reading_usage["output_tokens"])
        remaining_timeout = self.settings.route_timeout_seconds - reading_seconds
        if remaining_tokens <= 0 or remaining_timeout <= 0:
            raise StageFailure(
                "Бюджет токенов или времени маршрута исчерпан на этапе чтения",
                failure_kind="generation",
                details={"stage": "recipe", "code": "budget_exhausted"},
            )
        passport_text = json.dumps(passport.model_dump(mode="json"), ensure_ascii=False, indent=2)
        response = await llm_client.request(
            settings=self.settings.agent_settings(),
            instructions=self.prompts["builder"]["text"],
            image=None,
            text=f"{orientation}\n\n{passport_text}",
            output_type=Recipe,
            max_tokens=remaining_tokens,
            timeout=remaining_timeout,
            raw_directory=raw_directory,
            tracing=False,
            base_url=self.settings.vlm_base_url,
        )
        if response["status"] != "success":
            err = response.get("error") or {"message": "Ошибка синтеза рецепта VLM"}
            raise StageFailure(
                str(err.get("summary") or err.get("message") or "Ошибка этапа рецепта"),
                failure_kind=response.get("failure_kind", "infrastructure"),
                details=err,
            )
        recipe = Recipe.model_validate(response["output"])
        return {
            "recipe": recipe,
            "usage": response["usage"],
            "seconds": float(response.get("seconds", 0.0)),
            "matched_case": None,
            "replay_fallback": False,
        }


class ReplayVlmBackend(_BaseBackend):
    """Офлайн-бэкенд: воспроизводит сохранённые ответы 03_passport_only из runs/ по SHA256 или pair_id."""

    mode = "replay"

    def __init__(self, settings: ServiceSettings, root: Path = ROOT) -> None:
        super().__init__(settings, root)
        self.by_sha, self.by_pair = self._index_runs()

    def _index_runs(self) -> tuple[dict[str, ReplayEntry], dict[str, ReplayEntry]]:
        by_sha: dict[str, ReplayEntry] = {}
        by_pair: dict[str, ReplayEntry] = {}
        search_roots = (
            self.root / "runs/01-drawing-passport-val-all-r3/03_passport_only",
            self.root / "runs/01-drawing-passport-dev-all-r1/03_passport_only",
        )
        for base in search_roots:
            if not base.is_dir():
                continue
            for case_dir in sorted(base.iterdir()):
                record_path = case_dir / "record.json"
                passport_path = case_dir / "passport.json"
                recipe_path = case_dir / "recipe.json"
                if not (record_path.is_file() and passport_path.is_file() and recipe_path.is_file()):
                    continue
                record = read_json(record_path)
                if record.get("status") != "success":
                    continue
                pair_id = str(record.get("pair_id", "")).upper()
                if not pair_id:
                    continue
                total_usage = record.get("usage") or {"input_tokens": 0, "output_tokens": 0}
                llm_usage = (record.get("llm") or {}).get("usage") or {
                    "input_tokens": 0,
                    "output_tokens": 0,
                }
                reading_usage = {
                    "input_tokens": max(
                        0, int(total_usage.get("input_tokens", 0)) - int(llm_usage.get("input_tokens", 0))
                    ),
                    "output_tokens": max(
                        0, int(total_usage.get("output_tokens", 0)) - int(llm_usage.get("output_tokens", 0))
                    ),
                }
                builder_usage = {
                    "input_tokens": int(llm_usage.get("input_tokens", 0)),
                    "output_tokens": int(llm_usage.get("output_tokens", 0)),
                }
                entry = ReplayEntry(
                    case_id=f"{base.parent.name}/{case_dir.name}",
                    pair_id=pair_id,
                    orientation=str(record.get("orientation", DEFAULT_ORIENTATION)),
                    passport=read_json(passport_path),
                    recipe=read_json(recipe_path),
                    reading_usage=reading_usage,
                    builder_usage=builder_usage,
                )
                by_pair.setdefault(pair_id, entry)
                input_info = record.get("input") or {}
                for sha_key in ("sha256", "sent_sha256"):
                    sha_val = input_info.get(sha_key)
                    if isinstance(sha_val, str) and sha_val:
                        by_sha.setdefault(sha_val, entry)
        return by_sha, by_pair

    def _lookup(self, image_sha256: str, pair_id: str | None) -> ReplayEntry | None:
        if image_sha256 in self.by_sha:
            return self.by_sha[image_sha256]
        if pair_id:
            return self.by_pair.get(pair_id.upper())
        return None

    async def run_passport(
        self,
        *,
        image_b64: str,
        image_sha256: str,
        orientation: str,
        pair_id: str | None,
        raw_directory: Path,
    ) -> dict[str, Any]:
        del image_b64, orientation, raw_directory
        started = time.monotonic()
        if self.settings.replay_delay_seconds > 0:
            await asyncio.sleep(self.settings.replay_delay_seconds)
        entry = self._lookup(image_sha256, pair_id)
        if entry is None:
            passport = Passport.model_validate(_FALLBACK_PASSPORT)
            return {
                "passport": passport,
                "usage": {"input_tokens": 0, "output_tokens": 0},
                "seconds": time.monotonic() - started,
                "matched_case": None,
                "replay_fallback": True,
            }
        passport = Passport.model_validate(entry.passport)
        return {
            "passport": passport,
            "usage": dict(entry.reading_usage),
            "seconds": time.monotonic() - started,
            "matched_case": entry.case_id,
            "replay_fallback": False,
        }

    async def run_recipe(
        self,
        *,
        passport: Passport,
        image_sha256: str,
        orientation: str,
        pair_id: str | None,
        reading_usage: dict[str, int],
        reading_seconds: float,
        raw_directory: Path,
    ) -> dict[str, Any]:
        del passport, orientation, reading_usage, reading_seconds, raw_directory
        started = time.monotonic()
        if self.settings.replay_delay_seconds > 0:
            await asyncio.sleep(self.settings.replay_delay_seconds)
        entry = self._lookup(image_sha256, pair_id)
        if entry is None:
            recipe = Recipe.model_validate(_FALLBACK_RECIPE)
            return {
                "recipe": recipe,
                "usage": {"input_tokens": 0, "output_tokens": 0},
                "seconds": time.monotonic() - started,
                "matched_case": None,
                "replay_fallback": True,
            }
        recipe = Recipe.model_validate(entry.recipe)
        return {
            "recipe": recipe,
            "usage": dict(entry.builder_usage),
            "seconds": time.monotonic() - started,
            "matched_case": entry.case_id,
            "replay_fallback": False,
        }


def build_backend(settings: ServiceSettings, root: Path = ROOT) -> VlmBackend:
    if settings.resolved_vlm_mode() == "openai":
        return OpenAIVlmBackend(settings, root=root)
    return ReplayVlmBackend(settings, root=root)
