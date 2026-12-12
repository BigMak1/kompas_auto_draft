"""Нагрузочное тестирование HTTP-сервиса инференса и генерация векторных графиков (.svg)."""

import asyncio
import csv
import json
import os
import platform
import shutil
import socket
import statistics
import subprocess
import sys
import time
from importlib.metadata import version as pkg_version
from pathlib import Path
from typing import Any

import httpx2 as httpx
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.core.utils import ROOT, write_json

VAL_PAIRS = ("KF0030", "KF0107", "KF0108", "KF0109", "KF0111")
RESULTS_DIR = ROOT / "results/hw4-load-test"
ASSETS_DIR = ROOT / "docs/assets"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(values, q))


async def _wait_until_ready(client: httpx.AsyncClient, timeout_s: float = 30.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            resp = await client.get("/ready")
            if resp.status_code == 200:
                return resp.json()
        except httpx.HTTPError:
            pass
        await asyncio.sleep(0.15)
    raise TimeoutError("Сервер инференса не вышел в состояние ready за отведённое время")


def _start_uvicorn(port: int, extra_env: dict[str, str]) -> subprocess.Popen[bytes]:
    env = {
        **os.environ,
        "KOMPAS_VLM_MODE": "replay",
        **extra_env,
    }
    env.pop("OPENAI_API_KEY", None)
    return subprocess.Popen(
        [
            sys.executable,
            "-m",
            "src.service",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--vlm-mode",
            "replay",
        ],
        cwd=ROOT,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _stop_uvicorn(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


async def _run_cad_level(
    client: httpx.AsyncClient,
    drawings: list[tuple[str, bytes]],
    concurrency: int,
) -> dict[str, Any]:
    total_requests = max(12, concurrency * 2)
    sem = asyncio.Semaphore(concurrency)
    latencies: list[float] = []
    gate_ms: list[float] = []
    cad_wait_ms: list[float] = []
    cad_ms: list[float] = []
    succeeded = 0

    async def fire(req_idx: int) -> None:
        nonlocal succeeded
        pair_id, png_bytes = drawings[req_idx % len(drawings)]
        async with sem:
            t0 = time.monotonic()
            resp = await client.post(
                "/api/v1/generate",
                files={"file": (f"{pair_id}.png", png_bytes, "image/png")},
            )
            dt = time.monotonic() - t0
            latencies.append(dt)
            if resp.status_code == 200:
                body = resp.json()
                if body.get("status") == "succeeded":
                    succeeded += 1
                    timings = body.get("timings_ms") or {}
                    gate_ms.append(float(timings.get("gate_ms", 0.0)))
                    cad_wait_ms.append(float(timings.get("cad_queue_wait_ms", 0.0)))
                    cad_ms.append(float(timings.get("cad_ms", 0.0)))

    wall_start = time.monotonic()
    await asyncio.gather(*(fire(i) for i in range(total_requests)))
    wall_s = time.monotonic() - wall_start
    snap = (await client.get("/ready")).json()

    return {
        "scenario": "cad_compute_stress",
        "concurrency": concurrency,
        "requests": total_requests,
        "succeeded": succeeded,
        "rejected_429": total_requests - succeeded,
        "wall_seconds": round(wall_s, 3),
        "rps": round(succeeded / wall_s, 3),
        "models_per_min": round((succeeded / wall_s) * 60.0, 1),
        "success_rate": round(succeeded / total_requests, 4),
        "latency_mean_s": round(statistics.mean(latencies), 3),
        "p50_s": round(_percentile(latencies, 50), 3),
        "p95_s": round(_percentile(latencies, 95), 3),
        "p99_s": round(_percentile(latencies, 99), 3),
        "gate_mean_ms": round(statistics.mean(gate_ms) if gate_ms else 0.0, 2),
        "cad_wait_mean_ms": round(statistics.mean(cad_wait_ms) if cad_wait_ms else 0.0, 2),
        "cad_mean_ms": round(statistics.mean(cad_ms) if cad_ms else 0.0, 2),
        "server_rss_mb": float(snap.get("rss_mb", 0.0)),
    }


async def run_scenario_1_cad_stress(
    drawings: list[tuple[str, bytes]], work_dir: Path
) -> list[dict[str, Any]]:
    """Сценарий 1: стресс-тест вычислительного ядра (Input Gate + Pydantic + пул CadQuery STEP/STL)."""
    port = _free_port()
    storage = work_dir / "scenario1"
    proc = _start_uvicorn(
        port,
        {
            "KOMPAS_REPLAY_DELAY_SECONDS": "0.0",
            "KOMPAS_MAX_CONCURRENT_VLM": "16",
            "KOMPAS_MAX_CONCURRENT_CAD": "4",
            "KOMPAS_MAX_QUEUE_SIZE": "64",
            "KOMPAS_STORAGE_DIR": str(storage),
        },
    )
    rows: list[dict[str, Any]] = []
    try:
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=120.0) as client:
            await _wait_until_ready(client)
            # Прогрев дочернего пула Python/CadQuery.
            for idx in range(2):
                pair_id, png_bytes = drawings[idx % len(drawings)]
                await client.post(
                    "/api/v1/generate",
                    files={"file": (f"{pair_id}.png", png_bytes, "image/png")},
                )

            for concurrency in (1, 2, 4, 8, 16):
                rows.append(await _run_cad_level(client, drawings, concurrency))
    finally:
        _stop_uvicorn(proc)
    return rows


async def _run_async_burst(
    client: httpx.AsyncClient,
    drawings: list[tuple[str, bytes]],
    burst: int,
) -> dict[str, Any]:
    ack_latencies_ms: list[float] = []
    accepted_ids: list[str] = []
    rejected_429 = 0

    async def submit_one(idx: int) -> None:
        nonlocal rejected_429
        pair_id, png_bytes = drawings[idx % len(drawings)]
        t0 = time.monotonic()
        resp = await client.post(
            "/api/v1/jobs",
            files={"file": (f"{pair_id}.png", png_bytes, "image/png")},
        )
        ack_latencies_ms.append((time.monotonic() - t0) * 1000.0)
        if resp.status_code == 202:
            accepted_ids.append(resp.json()["job_id"])
        elif resp.status_code == 429:
            rejected_429 += 1

    batch_start = time.monotonic()
    await asyncio.gather(*(submit_one(i) for i in range(burst)))

    async def poll_one(job_id: str) -> dict[str, Any]:
        while True:
            st = await client.get(f"/api/v1/jobs/{job_id}")
            body = st.json()
            if body["status"] in {"succeeded", "failed"}:
                return body
            await asyncio.sleep(0.08)

    finished_jobs = await asyncio.gather(*(poll_one(jid) for jid in accepted_ids))
    batch_makespan_s = time.monotonic() - batch_start

    succeeded = sum(1 for item in finished_jobs if item["status"] == "succeeded")
    e2e_s = [float((item["timings_ms"] or {}).get("total_ms", 0.0)) / 1000.0 for item in finished_jobs]
    vlm_wait_s = [
        float((item["timings_ms"] or {}).get("vlm_queue_wait_ms", 0.0)) / 1000.0 for item in finished_jobs
    ]
    snap = (await client.get("/ready")).json()

    return {
        "scenario": "async_vlm_queue",
        "concurrency": burst,
        "requests": burst,
        "succeeded": succeeded,
        "rejected_429": rejected_429,
        "wall_seconds": round(batch_makespan_s, 3),
        "rps": round(succeeded / batch_makespan_s, 3) if batch_makespan_s > 0 else 0.0,
        "models_per_min": (round((succeeded / batch_makespan_s) * 60.0, 1) if batch_makespan_s > 0 else 0.0),
        "success_rate": round(succeeded / burst, 4),
        "ack_p50_ms": round(_percentile(ack_latencies_ms, 50), 2),
        "ack_p95_ms": round(_percentile(ack_latencies_ms, 95), 2),
        "vlm_wait_mean_s": round(statistics.mean(vlm_wait_s) if vlm_wait_s else 0.0, 3),
        "latency_mean_s": round(statistics.mean(e2e_s) if e2e_s else 0.0, 3),
        "p50_s": round(_percentile(e2e_s, 50), 3),
        "p95_s": round(_percentile(e2e_s, 95), 3),
        "p99_s": round(_percentile(e2e_s, 99), 3),
        "server_rss_mb": float(snap.get("rss_mb", 0.0)),
    }


async def run_scenario_2_async_queue(
    drawings: list[tuple[str, bytes]], work_dir: Path
) -> list[dict[str, Any]]:
    """Сценарий 2: залповая нагрузка на очередь /api/v1/jobs с VLM Semaphore=4 и лимитом очереди=16."""
    port = _free_port()
    storage = work_dir / "scenario2"
    proc = _start_uvicorn(
        port,
        {
            "KOMPAS_REPLAY_DELAY_SECONDS": "0.75",
            "KOMPAS_MAX_CONCURRENT_VLM": "4",
            "KOMPAS_MAX_CONCURRENT_CAD": "4",
            "KOMPAS_MAX_QUEUE_SIZE": "16",
            "KOMPAS_STORAGE_DIR": str(storage),
        },
    )
    rows: list[dict[str, Any]] = []
    try:
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=120.0) as client:
            await _wait_until_ready(client)
            for burst in (2, 4, 8, 12, 16, 20):
                rows.append(await _run_async_burst(client, drawings, burst))
    finally:
        _stop_uvicorn(proc)
    return rows


def _plot_scenario_1(rows: list[dict[str, Any]], out_path: Path) -> None:
    x = [r["concurrency"] for r in rows]
    rps = [r["rps"] for r in rows]
    p50 = [r["p50_s"] for r in rows]
    p95 = [r["p95_s"] for r in rows]
    p99 = [r["p99_s"] for r in rows]
    cad_wait_s = [r["cad_wait_mean_ms"] / 1000.0 for r in rows]

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#cbd5e1"})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=150)
    fig.patch.set_facecolor("white")

    ax1.plot(x, rps, marker="o", linewidth=2.4, color="#1d4ed8", label="Пропускная способность (RPS)")
    ax1.axvline(4, linestyle="--", linewidth=1.4, color="#64748b", label="Лимит воркеров CAD = 4")
    for xi, yi in zip(x, rps, strict=True):
        ax1.annotate(
            f"{yi:.2f}", (xi, yi), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9
        )
    ax1.set_title("Пропускная способность ядра STEP+STL")
    ax1.set_xlabel("Параллельные клиенты (concurrency)")
    ax1.set_ylabel("Запросов в секунду (RPS)")
    ax1.set_xticks(x)
    ax1.set_ylim(0, max(rps) * 1.25)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="lower right", frameon=True)

    ax2.plot(x, p50, marker="o", linewidth=2.2, color="#0f766e", label="p50 (медиана)")
    ax2.plot(x, p95, marker="s", linewidth=2.2, color="#d97706", label="p95")
    ax2.plot(x, p99, marker="^", linewidth=2.0, color="#dc2626", label="p99")
    ax2.fill_between(x, 0, cad_wait_s, color="#94a3b8", alpha=0.22, label="Ср. ожидание CAD-слота")
    for xi, yi in zip(x, p95, strict=True):
        ax2.annotate(
            f"{yi:.2f} с", (xi, yi), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5
        )
    ax2.set_title("Задержка ответа и очередь в пул OpenCascade")
    ax2.set_xlabel("Параллельные клиенты (concurrency)")
    ax2.set_ylabel("Время ответа, с")
    ax2.set_xticks(x)
    ax2.set_ylim(0, max(p99) * 1.22)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="upper left", frameon=True)

    fig.suptitle(
        "Сценарий 1: Стресс-тест вычислительного CAD-контура (replay VLM + CadQuery STEP/STL)",
        fontweight="bold",
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="svg", bbox_inches="tight")
    plt.close(fig)


def _plot_scenario_2(rows: list[dict[str, Any]], out_path: Path) -> None:
    x = [r["concurrency"] for r in rows]
    ack_p50 = [r["ack_p50_ms"] for r in rows]
    ack_p95 = [r["ack_p95_ms"] for r in rows]
    e2e_p50 = [r["p50_s"] for r in rows]
    e2e_p95 = [r["p95_s"] for r in rows]
    vlm_wait = [r["vlm_wait_mean_s"] for r in rows]
    rejected = [r["rejected_429"] for r in rows]

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#cbd5e1"})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=150)
    fig.patch.set_facecolor("white")

    ax1.plot(x, ack_p50, marker="o", linewidth=2.2, color="#0f766e", label="Ack p50 (POST /jobs)")
    ax1.plot(x, ack_p95, marker="s", linewidth=2.2, color="#1d4ed8", label="Ack p95 (POST /jobs)")
    ax1.axhline(150.0, linestyle="--", linewidth=1.3, color="#dc2626", label="SLA Ack p95 ≤ 150 мс")
    for xi, yi in zip(x, ack_p95, strict=True):
        ax1.annotate(
            f"{yi:.1f}", (xi, yi), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5
        )
    ax1.set_title("Время мгновенного приёма задачи в очередь")
    ax1.set_xlabel("Размер одновременного залпа (запросов)")
    ax1.set_ylabel("Задержка подтверждения HTTP 202/429, мс")
    ax1.set_xticks(x)
    ax1.set_ylim(0, max(180.0, max(ack_p95) * 1.28))
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="upper left", frameon=True)

    ax2.plot(x, e2e_p50, marker="o", linewidth=2.2, color="#1d4ed8", label="End-to-End p50")
    ax2.plot(x, e2e_p95, marker="s", linewidth=2.2, color="#d97706", label="End-to-End p95")
    ax2.bar(x, vlm_wait, width=1.2, color="#93c5fd", alpha=0.55, label="Ср. ожидание VLM-семафора")
    for xi, yi, rej in zip(x, e2e_p95, rejected, strict=True):
        label = f"{yi:.1f} с" + (f"\n(429: {rej})" if rej > 0 else "")
        ax2.annotate(label, (xi, yi), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8.2)
    ax2.axvline(16, linestyle="--", linewidth=1.3, color="#dc2626", label="Лимит очереди = 16")
    ax2.set_title("Ожидание в очереди и защита от перегрузки")
    ax2.set_xlabel("Размер одновременного залпа (запросов)")
    ax2.set_ylabel("Время до готовности STEP, с")
    ax2.set_xticks(x)
    ax2.set_ylim(0, max(e2e_p95) * 1.28)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="upper left", frameon=True, fontsize=8.5)

    fig.suptitle(
        "Сценарий 2: Залповая нагрузка на очередь /api/v1/jobs (VLM Semaphore=4, Queue=16)",
        fontweight="bold",
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="svg", bbox_inches="tight")
    plt.close(fig)


def _save_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "scenario",
        "concurrency",
        "requests",
        "succeeded",
        "rejected_429",
        "wall_seconds",
        "rps",
        "models_per_min",
        "success_rate",
        "ack_p50_ms",
        "ack_p95_ms",
        "vlm_wait_mean_s",
        "latency_mean_s",
        "p50_s",
        "p95_s",
        "p99_s",
        "gate_mean_ms",
        "cad_wait_mean_ms",
        "cad_mean_ms",
        "server_rss_mb",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


async def run_all() -> dict[str, Any]:
    drawings = [(pair_id, (ROOT / f"data/input/{pair_id}.png").read_bytes()) for pair_id in VAL_PAIRS]
    work_dir = ROOT / "logs/load_test_jobs"
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    try:
        rows_1 = await run_scenario_1_cad_stress(drawings, work_dir)
        rows_2 = await run_scenario_2_async_queue(drawings, work_dir)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    all_rows = rows_1 + rows_2
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    _save_csv(all_rows, RESULTS_DIR / "scenarios.csv")
    _plot_scenario_1(rows_1, ASSETS_DIR / "load_test_cad_core.svg")
    _plot_scenario_2(rows_2, ASSETS_DIR / "load_test_async_queue.svg")

    summary = {
        "hardware": {
            "machine": platform.machine(),
            "system": platform.system(),
            "cpu_count": os.cpu_count(),
            "python_version": platform.python_version(),
            "cadquery_version": pkg_version("cadquery"),
            "fastapi_version": pkg_version("fastapi"),
        },
        "scenario_1_cad_compute_stress": rows_1,
        "scenario_2_async_vlm_queue": rows_2,
    }
    write_json(RESULTS_DIR / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main() -> int:
    asyncio.run(run_all())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
