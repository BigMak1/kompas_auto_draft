"""Офлайн-тесты искажений PNG, изоляции кэша чтения и диагностического пакета ДЗ 3."""

import asyncio
from pathlib import Path

from PIL import Image

from src.core.config import ExperimentConfig, ImagePerturbation, catalogue, load_experiment, resolve_prompts
from src.core.utils import ROOT, read_json, sha256
from src.experiments import main as cli_main
from src.experiments.diagnostics import compute_group_split_resampling, run_diagnostics
from src.experiments.runner import run_matrix
from src.experiments.store import read_record
from src.llm.image import prepare_image
from tests.conftest import FakePipelineModel, fake_cad_builder


def test_image_perturbation_determinism_and_source_hash_preservation(tmp_path: Path) -> None:
    png_path = tmp_path / "PART1.png"
    Image.new("RGB", (1600, 1200), (245, 245, 245)).save(png_path)
    orig_sha = sha256(png_path)

    clean_b64, clean_info = prepare_image(png_path, max_side=4096)
    assert clean_info["sha256"] == orig_sha
    assert clean_info["sent_sha256"] == orig_sha
    assert "perturbation" not in clean_info

    p25 = ImagePerturbation(gaussian_noise_std=25.0, seed=20261128)
    p60 = ImagePerturbation(gaussian_noise_std=60.0, seed=20261128)
    b64_a, info_a = prepare_image(png_path, max_side=4096, perturbation=p25)
    b64_b, info_b = prepare_image(png_path, max_side=4096, perturbation=p25)
    _, info_60 = prepare_image(png_path, max_side=4096, perturbation=p60)

    assert b64_a == b64_b
    assert info_a["sent_sha256"] == info_b["sent_sha256"]
    assert info_a["sha256"] == orig_sha
    assert info_a["sent_sha256"] != orig_sha
    assert info_a["sent_sha256"] != info_60["sent_sha256"]
    assert sha256(png_path) == orig_sha

    p_res = ImagePerturbation(max_side_override=768, seed=20261128)
    _, info_res = prepare_image(png_path, max_side=4096, perturbation=p_res)
    assert info_res["sent_size"] == [768, 576]
    assert info_res["sha256"] == orig_sha
    assert clean_b64 != b64_a


def test_robustness_configs_catalogue_and_reading_cache_isolation(
    sandbox: tuple[Path, ExperimentConfig],
) -> None:
    entries = catalogue()
    names = [cfg.name for _, cfg in entries]
    assert "01-drawing-passport" in names
    assert "02-robustness-image-noise" in names
    assert "03-robustness-image-resolution" in names

    root, _ = sandbox
    noise_cfg = load_experiment(ROOT / "configs/experiments/02-robustness-image-noise")
    noise_cfg = noise_cfg.model_copy(
        update={
            "execution": noise_cfg.execution.model_copy(
                update={"repeats": 1, "validation_size": 1, "concurrency": 4}
            )
        }
    )
    noise_cfg = resolve_prompts(root, noise_cfg)

    model = FakePipelineModel(delay=0.02)
    study_dir = asyncio.run(
        run_matrix(
            root,
            noise_cfg,
            "noise-unit",
            "val",
            None,
            repeats=1,
            concurrency=4,
            tracking=False,
            auto_evaluate=True,
            requester=model,
            builder=fake_cad_builder,
        )
    )
    # 2 варианта с разными уровнями шума обязаны выполнить 2 отдельных чтения + 2 рецепта = 4 запроса.
    assert len(model.calls) == 4
    r25 = read_record(study_dir / "01_noise_sigma25/VAL1-r01-a001")
    r60 = read_record(study_dir / "02_noise_sigma60/VAL1-r01-a001")
    assert r25["reading_path"] != r60["reading_path"]
    assert r25["input"]["sent_sha256"] != r60["input"]["sent_sha256"]
    assert read_json(root / "results/noise-unit/summary.json")["complete"]


def test_group_split_resampling_preserves_family_constraints() -> None:
    manifest = read_json(ROOT / "data/manifest.json")
    accepted_items = [it for it in manifest["items"] if it["review"]["status"] == "accepted"]
    part_means = {
        "03_passport_only": {it["pair_id"]: 0.98 for it in accepted_items},
        "01_baseline_direct": {it["pair_id"]: 0.85 for it in accepted_items},
    }
    res = compute_group_split_resampling(
        manifest,
        part_means,
        validation_size=5,
        canonical_val_parts={it["pair_id"] for it in manifest["items"] if it["split"] == "val"},
    )
    # C(11, 2) с группой из 3 втулок + C(11, 5) из одиночных семейств = 55 + 462 = 517.
    assert res["num_splits"] == 517
    assert res["candidate_win_or_tie_rate"] == 1.0


def test_offline_diagnostics_pipeline_and_cli(
    sandbox: tuple[Path, ExperimentConfig], monkeypatch: object
) -> None:
    root, cfg = sandbox
    asyncio.run(
        run_matrix(
            root,
            cfg,
            "val-base",
            "val",
            None,
            repeats=1,
            tracking=False,
            auto_evaluate=True,
            requester=FakePipelineModel(),
            builder=fake_cad_builder,
        )
    )
    asyncio.run(
        run_matrix(
            root,
            cfg,
            "dev-base",
            "dev",
            None,
            repeats=1,
            tracking=False,
            auto_evaluate=True,
            requester=FakePipelineModel(),
            builder=fake_cad_builder,
        )
    )

    payload = run_diagnostics(
        root,
        val_study_name="val-base",
        dev_study_name="dev-base",
        noise_study_name="missing-noise",
        resolution_study_name="missing-res",
        output_subdir="results/diag-out",
    )
    assert payload["selected_variant"] == "03_passport_only"
    out_dir = root / "results/diag-out"
    for expected in (
        "diagnostics_summary.json",
        "error_cases.csv",
        "slices_val.csv",
        "slices_dev.csv",
        "robustness_table.csv",
        "error_heatmaps.png",
        "slices_comparison.png",
        "robustness_input_degradation.png",
        "robustness_split_and_tau.png",
    ):
        assert (out_dir / expected).is_file()

    monkeypatch.setattr(cli_main, "ROOT", root)
    assert (
        cli_main.main(
            [
                "diagnose",
                "--val-study",
                "val-base",
                "--dev-study",
                "dev-base",
                "--output",
                "results/cli-diag",
            ]
        )
        == 0
    )
    assert (root / "results/cli-diag/diagnostics_summary.json").is_file()
