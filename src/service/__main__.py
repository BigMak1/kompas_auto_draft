"""CLI запуска HTTP-сервиса инференса FastAPI через Uvicorn."""

import argparse
from typing import Literal

import uvicorn

from src.service.app import create_app
from src.service.config import ServiceSettings


def main(argv: list[str] | None = None) -> int:
    defaults = ServiceSettings.from_env()
    parser = argparse.ArgumentParser(description="HTTP-сервис инференса 3D-геометрии по чертежу")
    parser.add_argument("--host", default=defaults.host)
    parser.add_argument("--port", type=int, default=defaults.port)
    parser.add_argument(
        "--vlm-mode",
        choices=("auto", "openai", "replay"),
        default=defaults.vlm_mode,
        help="Режим VLM: auto (openai при наличии ключа, иначе replay), openai или replay",
    )
    args = parser.parse_args(argv)

    vlm_mode: Literal["auto", "openai", "replay"] = args.vlm_mode
    settings = defaults.model_copy(update={"host": args.host, "port": args.port, "vlm_mode": vlm_mode})
    uvicorn.run(create_app(settings), host=settings.host, port=settings.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
