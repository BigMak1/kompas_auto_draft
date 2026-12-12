"""Офлайн-тесты экспорта STEP, карточки проверки и FastAPI-сервиса инференса."""

import asyncio
import io
import json
from pathlib import Path

import httpx2 as httpx
import pytest
import trimesh
from PIL import Image

from src.cad import builder, worker
from src.core.config import CadSettings
from src.core.utils import ROOT, read_json
from src.schemas.passport import Passport
from src.schemas.recipe import Recipe
from src.service.app import create_app
from src.service.card import build_verification_card
from src.service.config import ServiceSettings
from tests.conftest import RECIPE


def _png_bytes(size: tuple[int, int] = (512, 512), fmt: str = "PNG") -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, "white").save(buf, format=fmt)
    return buf.getvalue()


def test_cad_builder_and_worker_export_step(tmp_path: Path) -> None:
    recipe = Recipe.model_validate(RECIPE)
    settings = CadSettings(stl_tolerance_mm=0.01, stl_angle_rad=0.05)

    out_builder = tmp_path / "builder"
    res = builder.build(recipe, out_builder, settings, export_step=True)
    assert "model.step" in res["files"]
    assert res["step_bytes"] > 100
    step_text = (out_builder / "model.step").read_text(encoding="utf-8", errors="ignore")
    assert "ISO-10303-21;" in step_text
    assert "END-ISO-10303-21;" in step_text
    assert trimesh.load_mesh(out_builder / "model.stl").is_volume

    out_worker = tmp_path / "worker"
    tech_worker = tmp_path / "tech"
    worker_res = asyncio.run(
        worker.build_recipe(
            RECIPE,
            out_worker,
            tech_worker,
            settings,
            timeout=30.0,
            export_step=True,
        )
    )
    assert worker_res["status"] == "success"
    assert (out_worker / "model.step").is_file()
    assert (out_worker / "model.stl").is_file()
    assert not (tech_worker / "model.step").exists()


def test_verification_card_highlights_threads_chamfers_and_noop_steps() -> None:
    case_dir = ROOT / "runs/01-drawing-passport-val-all-r3/03_passport_only/KF0107-r01-a001"
    passport = Passport.model_validate(read_json(case_dir / "passport.json"))
    recipe = Recipe.model_validate(read_json(case_dir / "recipe.json"))
    card_dict, card_md = build_verification_card(
        passport,
        recipe,
        {
            "solid_valid": True,
            "body_count": 1,
            "volume_mm3": 12345.6,
            "bounds_mm": [[-20.0, -20.0, 0.0], [20.0, 20.0, 45.0]],
            "noop_steps": [3],
            "triangles": 1200,
            "files": {"model.stl": "abc", "model.step": "def"},
        },
    )
    assert card_dict["requires_manual_attention"] is True
    categories = {item["category"] for item in card_dict["manual_checks"]}
    assert "thread_approximation" in categories
    assert "taper_or_chamfer" in categories
    assert "noop_cad_steps" in categories
    assert "Требует обязательной проверки в КОМПАС-3D" in card_md
    assert "M20LH" in card_md


def test_service_health_ready_and_auth(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    settings = ServiceSettings(
        vlm_mode="auto",
        api_key="secret-test-key",
        storage_dir=tmp_path / "jobs",
    )
    app = create_app(settings)

    async def run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            health = await client.get("/health")
            assert health.status_code == 200
            assert health.json()["vlm_mode"] == "replay"

            ready = await client.get("/ready")
            assert ready.status_code == 200
            assert ready.json()["status"] == "ready"

            unauth = await client.post("/api/v1/build", json=RECIPE)
            assert unauth.status_code == 401

            bad_auth = await client.post(
                "/api/v1/build",
                json=RECIPE,
                headers={"X-API-Key": "wrong"},
            )
            assert bad_auth.status_code == 401

            ok_auth = await client.post(
                "/api/v1/build",
                json=RECIPE,
                headers={"X-API-Key": "secret-test-key"},
            )
            assert ok_auth.status_code == 200

            openapi = (await client.get("/openapi.json")).json()
            schemes = openapi["components"]["securitySchemes"]
            assert "APIKeyHeader" in schemes
            assert schemes["APIKeyHeader"]["name"] == "X-API-Key"

    asyncio.run(run())


def test_service_input_gate_rejections(tmp_path: Path) -> None:
    settings = ServiceSettings(
        vlm_mode="replay",
        min_image_side_px=256,
        max_upload_bytes=1024 * 100,
        storage_dir=tmp_path / "jobs",
    )
    app = create_app(settings)

    async def run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            bad_fmt = await client.post(
                "/api/v1/generate",
                files={"file": ("bad.jpg", _png_bytes((300, 300), fmt="JPEG"), "image/jpeg")},
            )
            assert bad_fmt.status_code == 422
            assert bad_fmt.json()["detail"]["code"] == "unsupported_format"

            too_small = await client.post(
                "/api/v1/generate",
                files={"file": ("tiny.png", _png_bytes((64, 64), fmt="PNG"), "image/png")},
            )
            assert too_small.status_code == 422
            assert too_small.json()["detail"]["code"] == "low_resolution"

            too_big = await client.post(
                "/api/v1/generate",
                files={"file": ("huge.png", b"x" * (1024 * 101), "image/png")},
            )
            assert too_big.status_code == 413
            assert too_big.json()["detail"]["code"] == "payload_too_large"

    asyncio.run(run())


def test_service_sync_generate_and_artifacts_download(tmp_path: Path) -> None:
    settings = ServiceSettings(vlm_mode="replay", storage_dir=tmp_path / "jobs")
    app = create_app(settings)
    png_bytes = (ROOT / "data/input/KF0030.png").read_bytes()

    async def run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/api/v1/generate",
                files={"file": ("KF0030.png", png_bytes, "image/png")},
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["status"] == "succeeded"
            assert data["pair_id"] == "KF0030"
            assert data["replay_fallback"] is False
            assert "KF0030" in (data["matched_case"] or "")
            assert set(data["artifacts"]) == {
                "model.step",
                "model.stl",
                "passport.json",
                "recipe.json",
                "card.json",
                "card.md",
            }

            step_resp = await client.get(data["artifacts"]["model.step"])
            assert step_resp.status_code == 200
            assert b"ISO-10303-21;" in step_resp.content

            stl_resp = await client.get(data["artifacts"]["model.stl"])
            assert stl_resp.status_code == 200
            mesh = trimesh.load_mesh(io.BytesIO(stl_resp.content), file_type="stl", process=True)
            assert mesh.is_volume

            card_resp = await client.get(data["artifacts"]["card.md"])
            assert card_resp.status_code == 200
            assert "Карточка проверки 3D-модели для КОМПАС-3D" in card_resp.text

    asyncio.run(run())


def test_service_async_jobs_and_queue_backpressure(tmp_path: Path) -> None:
    settings = ServiceSettings(
        vlm_mode="replay",
        max_concurrent_vlm=1,
        max_queue_size=1,
        replay_delay_seconds=0.15,
        storage_dir=tmp_path / "jobs",
    )
    app = create_app(settings)

    async def run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            png = _png_bytes((320, 320))
            first = await client.post(
                "/api/v1/jobs",
                files={"file": ("part1.png", png, "image/png")},
            )
            assert first.status_code == 202
            job_id = first.json()["job_id"]

            second = await client.post(
                "/api/v1/jobs",
                files={"file": ("part2.png", png, "image/png")},
            )
            assert second.status_code == 429
            assert second.headers["Retry-After"] == "5"

            for _ in range(200):
                status_resp = await client.get(f"/api/v1/jobs/{job_id}")
                assert status_resp.status_code == 200
                body = status_resp.json()
                if body["status"] == "succeeded":
                    break
                if body["status"] == "failed":
                    pytest.fail(f"Задача завершилась с ошибкой: {body.get('error')}")
                await asyncio.sleep(0.05)
            else:
                pytest.fail(f"Асинхронная задача не завершилась; последний статус: {body['status']}")

            assert body["replay_fallback"] is True
            step_resp = await client.get(body["artifacts"]["model.step"])
            assert step_resp.status_code == 200
            assert b"ISO-10303-21;" in step_resp.content

            missing = await client.get("/api/v1/jobs/unknown/artifacts/model.step")
            assert missing.status_code == 404

    asyncio.run(run())


def test_service_deterministic_build_endpoint(tmp_path: Path) -> None:
    settings = ServiceSettings(vlm_mode="replay", storage_dir=tmp_path / "jobs")
    app = create_app(settings)

    async def run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post("/api/v1/build", json=RECIPE)
            assert resp.status_code == 200
            payload = resp.json()
            assert payload["status"] == "succeeded"
            assert payload["cad"]["volume_mm3"] == pytest.approx(8.0, rel=1e-5)
            step_resp = await client.get(payload["artifacts"]["model.step"])
            assert step_resp.status_code == 200
            assert json.loads((await client.get(payload["artifacts"]["recipe.json"])).text) == RECIPE

    asyncio.run(run())


def test_service_web_ui_samples_and_mode_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    settings = ServiceSettings(
        vlm_mode="replay",
        api_key="ui-secret",
        storage_dir=tmp_path / "jobs",
    )
    app = create_app(settings)

    async def run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            home = await client.get("/")
            assert home.status_code == 200
            assert "<progress" in home.text
            assert "КОМПАС · Чертёж → 3D" in home.text
            assert "AI Auto-Draft" not in home.text
            assert home.headers["x-content-type-options"] == "nosniff"
            assert home.headers["x-frame-options"] == "DENY"

            assert (await client.get("/static/styles.css")).status_code == 200
            assert (await client.get("/static/app.js")).status_code == 200

            assert (await client.get("/api/v1/samples")).status_code == 401
            samples_resp = await client.get("/api/v1/samples", headers={"X-API-Key": "ui-secret"})
            assert samples_resp.status_code == 200
            items = samples_resp.json()["items"]
            assert len(items) == 15
            assert all("target_mesh" not in item for item in items)

            png_resp = await client.get("/api/v1/samples/KF0030/png", headers={"X-API-Key": "ui-secret"})
            assert png_resp.status_code == 200 and png_resp.headers["content-type"] == "image/png"

            # Переключатель в режим openai без ключа возвращает 503 до вызова API.
            no_key = await client.post(
                "/api/v1/generate",
                headers={"X-API-Key": "ui-secret"},
                files={"file": ("KF0030.png", png_resp.content, "image/png")},
                data={"vlm_mode": "openai"},
            )
            assert no_key.status_code == 503

            # Явное указание vlm_mode=replay возвращает полную карточку с dimensions.
            ok_replay = await client.post(
                "/api/v1/generate",
                headers={"X-API-Key": "ui-secret"},
                files={"file": ("KF0030.png", png_resp.content, "image/png")},
                data={"vlm_mode": "replay"},
            )
            assert ok_replay.status_code == 200
            body = ok_replay.json()
            assert body["vlm_mode"] == "replay"
            card_resp = await client.get(body["artifacts"]["card.json"], headers={"X-API-Key": "ui-secret"})
            assert card_resp.status_code == 200
            assert len(card_resp.json()["dimensions"]) > 0

    asyncio.run(run())


def test_service_login_session_cookie_and_daily_quota(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-offline-quota-test")
    settings = ServiceSettings(
        vlm_mode="replay",
        auth_users={"reviewer": "Kompas-Test-2026", "admin": "Admin-Test-2026"},
        api_key="cli-secret-key",
        session_secret="unit-test-hmac-secret",
        daily_openai_limit=1,
        storage_dir=tmp_path / "jobs",
    )
    app = create_app(settings)

    async def run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test", follow_redirects=False
        ) as client:
            r_home = await client.get("/")
            assert r_home.status_code == 303 and r_home.headers["location"] == "/login"
            r_docs = await client.get("/docs")
            assert r_docs.status_code == 303 and "/login?next=" in r_docs.headers["location"]
            login_page = await client.get("/login")
            assert login_page.status_code == 200
            assert "КОМПАС · Чертёж → 3D" in login_page.text
            assert "AI Auto-Draft" not in login_page.text
            assert (await client.get("/api/v1/auth/me")).status_code == 401
            assert (await client.get("/openapi.json")).status_code == 401

            bad = await client.post(
                "/api/v1/auth/login",
                json={"username": "reviewer", "password": "wrong"},
            )
            assert bad.status_code == 401

            ok = await client.post(
                "/api/v1/auth/login",
                json={"username": "reviewer", "password": "Kompas-Test-2026"},
            )
            assert ok.status_code == 200
            assert "kompas_session=" in ok.headers.get("set-cookie", "")
            assert "httponly" in ok.headers.get("set-cookie", "").lower()

            assert (await client.get("/")).status_code == 200
            assert (await client.get("/docs")).status_code == 200
            me = await client.get("/api/v1/auth/me")
            assert me.status_code == 200
            me_data = me.json()
            assert me_data["username"] == "reviewer"
            assert me_data["auth_method"] == "session"
            assert me_data["openai_quota"]["limit"] == 1
            assert me_data["openai_quota"]["remaining"] == 1

            csrf = await client.post(
                "/api/v1/build",
                json=RECIPE,
                headers={"Sec-Fetch-Site": "cross-site"},
            )
            assert csrf.status_code == 403

            png = _png_bytes((320, 320))
            rep = await client.post(
                "/api/v1/generate",
                files={"file": ("demo.png", png, "image/png")},
                data={"vlm_mode": "replay"},
            )
            assert rep.status_code == 200
            assert (await client.get("/api/v1/auth/me")).json()["openai_quota"]["remaining"] == 1

            app.state.engine._increment_daily_openai_used()
            blocked = await client.post(
                "/api/v1/jobs",
                files={"file": ("part.png", png, "image/png")},
                data={"vlm_mode": "openai"},
            )
            assert blocked.status_code == 429
            assert blocked.json()["detail"]["code"] == "daily_openai_limit_exceeded"

            out = await client.post("/api/v1/auth/logout")
            assert out.status_code == 200
            assert (await client.get("/api/v1/auth/me")).status_code == 401

            cli_me = await client.get("/api/v1/auth/me", headers={"X-API-Key": "cli-secret-key"})
            assert cli_me.status_code == 200
            assert cli_me.json()["openai_quota"]["unlimited"] is True

    asyncio.run(run())
