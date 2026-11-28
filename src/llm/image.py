"""Проверка PNG, пропорциональное уменьшение и детерминированные искажения для проверок устойчивости."""

import base64
import hashlib
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

if TYPE_CHECKING:
    from src.core.config import ImagePerturbation


def _stable_seed(base_seed: int, label: str) -> int:
    digest = hashlib.sha256(f"{base_seed}:{label}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def render_image_bytes(
    payload: bytes,
    *,
    stem: str,
    max_side: int | None,
    perturbation: "ImagePerturbation | None" = None,
) -> tuple[bytes, dict]:
    info: dict = {}
    with Image.open(BytesIO(payload)) as image:
        if image.format != "PNG":
            raise ValueError("Ожидается PNG")
        if getattr(image, "n_frames", 1) != 1:
            raise ValueError("Ожидается статический PNG с одним кадром")
        image.verify()

    effective_max_side = max_side
    if perturbation is not None and perturbation.max_side_override is not None:
        effective_max_side = (
            min(max_side, perturbation.max_side_override)
            if max_side is not None
            else perturbation.max_side_override
        )

    with Image.open(BytesIO(payload)) as image:
        image.load()
        info["original_size"] = list(image.size)
        modified = False
        working = image
        if effective_max_side is not None and max(working.size) > effective_max_side:
            working = working.copy()
            working.thumbnail((effective_max_side, effective_max_side), Image.Resampling.LANCZOS)
            modified = True
        if perturbation is not None and perturbation.gaussian_noise_std > 0:
            rng = np.random.default_rng(_stable_seed(perturbation.seed, stem))
            arr = np.asarray(working.convert("RGB"), dtype=np.float32)
            noise = rng.normal(0.0, perturbation.gaussian_noise_std, size=arr.shape)
            noisy = np.clip(np.rint(arr + noise), 0.0, 255.0).astype(np.uint8)
            working = Image.fromarray(noisy, mode="RGB")
            modified = True
        if perturbation is not None and perturbation.jpeg_quality is not None:
            jpeg_buf = BytesIO()
            working.convert("RGB").save(jpeg_buf, format="JPEG", quality=perturbation.jpeg_quality)
            jpeg_buf.seek(0)
            with Image.open(jpeg_buf) as decoded:
                working = decoded.convert("RGB")
            modified = True
        if modified:
            buffer = BytesIO()
            working.save(buffer, format="PNG")
            payload = buffer.getvalue()
        info.update(sent_size=list(working.size), mode=working.mode)

    if perturbation is not None:
        info["perturbation"] = perturbation.model_dump(mode="json")
    return payload, info


def prepare_image(
    source: Path,
    max_side: int | None,
    perturbation: "ImagePerturbation | None" = None,
) -> tuple[str, dict]:
    raw_payload = source.read_bytes()
    info: dict = {
        "name": source.name,
        "sha256": hashlib.sha256(raw_payload).hexdigest(),
        "original_bytes": len(raw_payload),
    }
    sent_payload, extra = render_image_bytes(
        raw_payload,
        stem=source.stem,
        max_side=max_side,
        perturbation=perturbation,
    )
    info.update(extra)
    info.update(
        sent_bytes=len(sent_payload),
        sent_sha256=hashlib.sha256(sent_payload).hexdigest(),
        resized=info["original_size"] != info["sent_size"],
    )
    return "data:image/png;base64," + base64.b64encode(sent_payload).decode("ascii"), info
