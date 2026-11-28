"""Офлайн-диагностика ДЗ 3: таксономия ошибок, срезы данных и проверки устойчивости."""

import csv
import io
import itertools
import statistics
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from PIL import Image

from src.core.logging import log
from src.core.utils import atomic, read_json, write_json
from src.evaluation.dataset import check_manifest
from src.evaluation.metrics import f_score, load_mesh, surface_distances
from src.experiments.diagnostic_plots import (
    plot_error_heatmaps,
    plot_input_degradation,
    plot_slices_comparison,
    plot_split_and_tau_robustness,
)
from src.experiments.report import aggregate, observations
from src.experiments.store import read_record, study_path, verify_study

PRIMARY_VARIANT = "03_passport_only"
BASELINE_VARIANT = "01_baseline_direct"
TAU_SWEEP_VALUES = (0.001, 0.0025, 0.005, 0.01, 0.02)
SEED_SWEEP_VALUES = (20261107, 20261108, 20261109, 20261110, 20261111)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic(path, buffer.getvalue().encode("utf-8"))


def _passport_stats(passport_file: Path) -> dict[str, int | None]:
    if not passport_file.is_file():
        return {
            "passport_views": None,
            "passport_features": None,
            "passport_dimensions": None,
            "dims_observed": None,
            "dims_hypothesis": None,
            "dims_unresolved": None,
            "binding_unresolved": None,
        }
    data = read_json(passport_file)
    dims = data.get("dimensions", [])
    return {
        "passport_views": len(data.get("views", [])),
        "passport_features": len(data.get("features", [])),
        "passport_dimensions": len(dims),
        "dims_observed": sum(1 for d in dims if d.get("reading_status") == "observed"),
        "dims_hypothesis": sum(1 for d in dims if d.get("reading_status") == "hypothesis"),
        "dims_unresolved": sum(1 for d in dims if d.get("reading_status") == "unresolved"),
        "binding_unresolved": sum(1 for d in dims if d.get("binding_status") == "unresolved"),
    }


def _recipe_stats(recipe_file: Path) -> dict[str, int | None]:
    if not recipe_file.is_file():
        return {
            "steps_count": None,
            "add_steps": None,
            "cut_steps": None,
            "polygon_steps": None,
            "max_polygon_points": None,
        }
    steps = read_json(recipe_file).get("steps", [])
    poly_pts = [
        len(s["profile"].get("points", [])) for s in steps if s.get("profile", {}).get("kind") == "polygon"
    ]
    return {
        "steps_count": len(steps),
        "add_steps": sum(1 for s in steps if s.get("action") == "add"),
        "cut_steps": sum(1 for s in steps if s.get("action") == "cut"),
        "polygon_steps": len(poly_pts),
        "max_polygon_points": max(poly_pts) if poly_pts else 0,
    }


def extract_part_descriptors(
    root: Path,
    manifest: dict,
    passport_dims_by_part: dict[str, float],
) -> dict[str, dict[str, Any]]:
    """Извлекает детерминированные геометрические и информационные признаки деталей для срезов."""
    data_dir = root / "data"
    descriptors: dict[str, dict[str, Any]] = {}
    for item in manifest["items"]:
        pid = item["pair_id"]
        with Image.open(data_dir / item["input_png"]["path"]) as im:
            width, height = im.size
        mesh = load_mesh(data_dir / item["target_mesh"]["path"])
        ext = [float(x) for x in mesh.extents]
        l_over_d = ext[2] / max(ext[0], ext[1])
        lim_text = " ".join(item.get("limitations", [])).lower()
        has_gear = ("зуб" in lim_text) or ("gear" in item["family"])
        med_dims = passport_dims_by_part.get(pid, 0.0)

        if l_over_d < 1.0:
            aspect_group = "disk_lt_1"
            aspect_label = "L/D < 1.0 (диски/фланцы)"
        elif l_over_d < 2.5:
            aspect_group = "sleeve_1_to_2_5"
            aspect_label = "1.0 ≤ L/D < 2.5 (средние втулки)"
        else:
            aspect_group = "shaft_ge_2_5"
            aspect_label = "L/D ≥ 2.5 (длинные втулки/валы)"

        density_group = "compact_le_20" if med_dims <= 20 else "dense_gt_20"
        density_label = "≤ 20 размеров" if med_dims <= 20 else "> 20 размеров"

        if item["split"] == "val":
            fam_map = {
                "shaft_six_hole_flange": "Фланец с массивом (KF0030)",
                "tutorial_internal_keyways": "Втулки с полостями и пазами",
                "tutorial_segment_keyways": "Вал с сегм. пазами (KF0111)",
            }
            family_group = item["family"]
            family_label = fam_map.get(item["family"], item["family"])
        else:
            family_group = "gears" if has_gear else "smooth_rotational"
            family_label = "Зубчатые колёса" if has_gear else "Гладкие втулки и кольца"

        descriptors[pid] = {
            "pair_id": pid,
            "name": item["name"],
            "split": item["split"],
            "family": item["family"],
            "review_status": item.get("review", {}).get("status", ""),
            "png_width": width,
            "png_height": height,
            "megapixels": round(width * height / 1e6, 2),
            "ref_volume_mm3": round(float(mesh.volume), 3),
            "extents_mm": [round(v, 3) for v in ext],
            "aspect_l_over_d": round(l_over_d, 3),
            "ref_faces": len(mesh.faces),
            "tau_1pct_mm": round(0.01 * float(np.linalg.norm(mesh.extents)), 4),
            "median_passport_dimensions": med_dims,
            "has_gear_teeth": has_gear,
            "family_group": family_group,
            "family_label": family_label,
            "aspect_group": aspect_group,
            "aspect_label": aspect_label,
            "density_group": density_group,
            "density_label": density_label,
        }
    return descriptors


def collect_enriched_trials(
    root: Path,
    study_name: str,
    manifest: dict,
    *,
    compute_surface_quantiles: bool = True,
) -> tuple[dict, list[dict[str, Any]], dict[str, Any]]:
    """Верифицирует серию и обогащает каждую попытку статистикой паспорта, рецепта и поверхности."""
    directory = study_path(root, study_name)
    study = verify_study(directory)
    base_rows = observations(root, directory, study)
    summary = aggregate(base_rows, study)
    items = {it["pair_id"]: it for it in manifest["items"]}
    data_dir = root / "data"
    eval_seed = int(study["config"]["evaluation"]["seed"])
    samples = int(study["config"]["evaluation"]["surface_samples"])

    ref_meshes: dict[str, trimesh.Trimesh] = {}
    enriched: list[dict[str, Any]] = []
    for row in base_rows:
        entry: dict[str, Any] = {"study": study_name, "split": study["split"], **row}
        trial_dir = directory / row["attempt"] if row.get("attempt") else None
        rec = read_record(trial_dir) if trial_dir and (trial_dir / "record.json").is_file() else {}
        noops = (rec.get("cad") or {}).get("noop_steps") or []
        entry["noop_steps_count"] = len(noops)
        entry["noop_steps"] = ",".join(map(str, noops))

        passport_path = (
            trial_dir / "passport.json"
            if trial_dir and (trial_dir / "passport.json").is_file()
            else (
                directory / row["reading_path"] / "passport.json"
                if row.get("reading_path")
                else Path("/nonexistent")
            )
        )
        entry.update(_passport_stats(passport_path))
        entry.update(_recipe_stats(trial_dir / "recipe.json" if trial_dir else Path("/nonexistent")))

        entry.update(
            volume_ratio=None,
            surface_p50_mm=None,
            surface_p95_mm=None,
            surface_p99_mm=None,
            surface_max_mm=None,
            surface_over_tau_pct=None,
        )
        if trial_dir and row.get("valid"):
            score_file = trial_dir / "evaluation.json"
            if score_file.is_file():
                vols = read_json(score_file).get("volumes_mm3") or {}
                if vols.get("reference"):
                    entry["volume_ratio"] = round(vols["prediction"] / vols["reference"], 6)
            if compute_surface_quantiles and (trial_dir / "model.stl").is_file():
                pid = row["pair_id"]
                if pid not in ref_meshes:
                    ref_meshes[pid] = load_mesh(data_dir / items[pid]["target_mesh"]["path"])
                ref_mesh = ref_meshes[pid]
                pred_mesh = load_mesh(trial_dir / "model.stl")
                pts, _ = trimesh.sample.sample_surface(pred_mesh, min(samples, 4096), seed=eval_seed + 100)
                dists = surface_distances(ref_mesh, pts)
                tau = float(row["tau_mm"] or (0.01 * np.linalg.norm(ref_mesh.extents)))
                entry.update(
                    surface_p50_mm=round(float(np.percentile(dists, 50)), 4),
                    surface_p95_mm=round(float(np.percentile(dists, 95)), 4),
                    surface_p99_mm=round(float(np.percentile(dists, 99)), 4),
                    surface_max_mm=round(float(np.max(dists)), 4),
                    surface_over_tau_pct=round(float(np.mean(dists > tau)) * 100.0, 3),
                )
        enriched.append(entry)
    return study, enriched, summary


def compute_slice_tables(
    rows: list[dict[str, Any]],
    descriptors: dict[str, dict[str, Any]],
    split: str,
    variants: tuple[str, ...] = (PRIMARY_VARIANT, BASELINE_VARIANT),
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    """Считает метрики по 3 ортогональным срезам: сначала среднее внутри детали, затем по группе."""
    slice_axes = (
        ("family_type", "family_group", "family_label"),
        ("aspect_regime", "aspect_group", "aspect_label"),
        ("drawing_density", "density_group", "density_label"),
    )
    split_parts = [d for d in descriptors.values() if d["split"] == split]
    structured: dict[str, list[dict[str, Any]]] = {}
    flat_rows: list[dict[str, Any]] = []

    for axis_name, group_field, label_field in slice_axes:
        ordered_groups: list[tuple[str, str, list[str]]] = []
        seen: dict[str, tuple[str, list[str]]] = {}
        for desc in sorted(split_parts, key=lambda item: (item["aspect_l_over_d"], item["pair_id"])):
            g_key = desc[group_field]
            if g_key not in seen:
                seen[g_key] = (desc[label_field], [])
            seen[g_key][1].append(desc["pair_id"])
        for g_key, (g_lbl, p_list) in seen.items():
            ordered_groups.append((g_key, g_lbl, sorted(p_list)))

        axis_entries: list[dict[str, Any]] = []
        for g_key, g_lbl, part_ids in ordered_groups:
            group_variants: dict[str, dict[str, Any]] = {}
            trials_count = 0
            for v_key in variants:
                v_rows = [
                    r
                    for r in rows
                    if r["variant"] == v_key and r["pair_id"] in part_ids and r["iou"] is not None
                ]
                if not v_rows:
                    continue
                if v_key == variants[0]:
                    trials_count = len(v_rows)
                part_ious = [
                    statistics.mean(r["iou"] for r in v_rows if r["pair_id"] == pid) for pid in part_ids
                ]
                part_fs = [
                    statistics.mean(r["f_score"] for r in v_rows if r["pair_id"] == pid) for pid in part_ids
                ]
                trial_ious = [float(r["iou"]) for r in v_rows]
                validity = statistics.mean(float(bool(r["valid"])) for r in v_rows)
                secs = [float(r["seconds"]) for r in v_rows if r.get("seconds") is not None]
                toks = [float(r["output_tokens"]) for r in v_rows if r.get("output_tokens") is not None]

                stats = {
                    "iou_mean": round(statistics.mean(part_ious), 6),
                    "iou_part_std": round(statistics.stdev(part_ious), 6) if len(part_ious) > 1 else None,
                    "iou_trial_std": round(statistics.stdev(trial_ious), 6) if len(trial_ious) > 1 else 0.0,
                    "f_score_mean": round(statistics.mean(part_fs), 6),
                    "f_score_part_std": round(statistics.stdev(part_fs), 6) if len(part_fs) > 1 else None,
                    "validity": round(validity, 6),
                    "seconds_mean": round(statistics.mean(secs), 2) if secs else None,
                    "output_tokens_mean": round(statistics.mean(toks), 1) if toks else None,
                }
                group_variants[v_key] = stats
                flat_rows.append(
                    {
                        "split": split,
                        "slice_axis": axis_name,
                        "group_key": g_key,
                        "group_label": g_lbl,
                        "parts": ",".join(part_ids),
                        "parts_count": len(part_ids),
                        "trials_count": len(v_rows),
                        "variant": v_key,
                        **stats,
                    }
                )
            axis_entries.append(
                {
                    "group_key": g_key,
                    "short_label": g_lbl,
                    "parts": part_ids,
                    "parts_count": len(part_ids),
                    "trials_count": trials_count,
                    "variants": group_variants,
                }
            )
        structured[axis_name] = axis_entries
    return structured, flat_rows


def compute_group_split_resampling(
    manifest: dict,
    part_means_by_variant: dict[str, dict[str, float]],
    *,
    validation_size: int = 5,
    canonical_val_parts: set[str] | None = None,
) -> dict[str, Any]:
    """Точный перебор всех допустимых check_manifest групповых разбиений размера validation_size."""
    families: dict[str, list[dict]] = {}
    for item in manifest["items"]:
        if item.get("review", {}).get("status") != "accepted":
            continue
        families.setdefault(item["family"], []).append(item)

    family_keys = sorted(families)
    valid_splits: list[list[str]] = []
    for k in range(1, min(validation_size, len(family_keys)) + 1):
        for combo in itertools.combinations(family_keys, k):
            members = [it["pair_id"] for fam in combo for it in families[fam]]
            if len(members) == validation_size:
                valid_splits.append(sorted(members))

    cand_map = part_means_by_variant.get(PRIMARY_VARIANT, {})
    base_map = part_means_by_variant.get(BASELINE_VARIANT, {})
    cand_ious: list[float] = []
    base_ious: list[float] = []
    deltas: list[float] = []
    for members in valid_splits:
        if all(pid in cand_map and pid in base_map for pid in members):
            c_val = statistics.mean(cand_map[pid] for pid in members)
            b_val = statistics.mean(base_map[pid] for pid in members)
            cand_ious.append(c_val)
            base_ious.append(b_val)
            deltas.append(c_val - b_val)

    canonical_cand = (
        statistics.mean(cand_map[pid] for pid in sorted(canonical_val_parts))
        if canonical_val_parts and all(pid in cand_map for pid in canonical_val_parts)
        else None
    )
    if not cand_ious:
        return {
            "num_splits": 0,
            "candidate_ious": [],
            "baseline_ious": [],
            "candidate_win_or_tie_rate": 0.0,
            "canonical_val_candidate_iou": canonical_cand,
        }

    return {
        "num_splits": len(cand_ious),
        "validation_size": validation_size,
        "accepted_families_count": len(family_keys),
        "candidate_mean": round(statistics.mean(cand_ious), 6),
        "candidate_std": round(statistics.stdev(cand_ious), 6) if len(cand_ious) > 1 else 0.0,
        "candidate_min": round(min(cand_ious), 6),
        "candidate_p05": round(float(np.percentile(cand_ious, 5)), 6),
        "candidate_median": round(statistics.median(cand_ious), 6),
        "candidate_max": round(max(cand_ious), 6),
        "baseline_mean": round(statistics.mean(base_ious), 6),
        "baseline_std": round(statistics.stdev(base_ious), 6) if len(base_ious) > 1 else 0.0,
        "delta_mean": round(statistics.mean(deltas), 6),
        "delta_min": round(min(deltas), 6),
        "delta_max": round(max(deltas), 6),
        "candidate_win_or_tie_rate": round(sum(1 for d in deltas if d >= -1e-9) / len(deltas), 6),
        "canonical_val_candidate_iou": round(canonical_cand, 6) if canonical_cand is not None else None,
        "candidate_ious": [round(x, 6) for x in cand_ious],
        "baseline_ious": [round(x, 6) for x in base_ious],
    }


def compute_tau_and_seed_sensitivity(
    root: Path,
    val_study_dir: Path,
    val_study: dict,
    val_rows: list[dict[str, Any]],
    manifest: dict,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Пересчитывает F-score@τ при изменении допуска τ и проверяет устойчивость к eval_seed."""
    data_dir = root / "data"
    items = {it["pair_id"]: it for it in manifest["items"]}
    samples = int(val_study["config"]["evaluation"]["surface_samples"])
    base_seed = int(val_study["config"]["evaluation"]["seed"])

    ref_meshes = {pid: load_mesh(data_dir / items[pid]["target_mesh"]["path"]) for pid in val_study["pairs"]}
    ref_extents = {pid: float(np.linalg.norm(m.extents)) for pid, m in ref_meshes.items()}

    # Кэшируем двусторонние расстояния для базового eval_seed, чтобы мгновенно считать любые τ.
    cached_distances: dict[tuple[str, str, int], tuple[np.ndarray, np.ndarray] | None] = {}
    for row in val_rows:
        if row["variant"] not in {PRIMARY_VARIANT, BASELINE_VARIANT}:
            continue
        key = (row["variant"], row["pair_id"], row["repeat"])
        if not row.get("valid") or not row.get("attempt"):
            cached_distances[key] = None
            continue
        pred_mesh = load_mesh(val_study_dir / row["attempt"] / "model.stl")
        ref_mesh = ref_meshes[row["pair_id"]]
        pred_pts, _ = trimesh.sample.sample_surface(pred_mesh, samples, seed=base_seed + 100)
        ref_pts, _ = trimesh.sample.sample_surface(ref_mesh, samples, seed=base_seed + 101)
        cached_distances[key] = (
            surface_distances(ref_mesh, pred_pts),
            surface_distances(pred_mesh, ref_pts),
        )

    tau_rows: list[dict[str, Any]] = []
    for tau_rel in TAU_SWEEP_VALUES:
        per_variant_part: dict[str, dict[str, float]] = {PRIMARY_VARIANT: {}, BASELINE_VARIANT: {}}
        for v_key in (PRIMARY_VARIANT, BASELINE_VARIANT):
            for pid in val_study["pairs"]:
                tau_abs = tau_rel * ref_extents[pid]
                vals = []
                for rep in range(1, val_study["repeats"] + 1):
                    pair_dists = cached_distances.get((v_key, pid, rep))
                    vals.append(0.0 if pair_dists is None else f_score(pair_dists[0], pair_dists[1], tau_abs))
                per_variant_part[v_key][pid] = round(statistics.mean(vals), 6)
        cand_mean = statistics.mean(per_variant_part[PRIMARY_VARIANT].values())
        base_mean = statistics.mean(per_variant_part[BASELINE_VARIANT].values())
        tau_rows.append(
            {
                "tau_relative": tau_rel,
                "candidate_f_score": round(cand_mean, 6),
                "baseline_f_score": round(base_mean, 6),
                "delta_f_score": round(cand_mean - base_mean, 6),
                "per_part_candidate": per_variant_part[PRIMARY_VARIANT],
                "per_part_baseline": per_variant_part[BASELINE_VARIANT],
            }
        )

    seed_rows: list[dict[str, Any]] = []
    for seed_val in SEED_SWEEP_VALUES:
        part_scores_1pct: list[float] = []
        part_scores_025pct: list[float] = []
        for pid in val_study["pairs"]:
            ref_mesh = ref_meshes[pid]
            rep_1pct: list[float] = []
            rep_025pct: list[float] = []
            for rep in range(1, val_study["repeats"] + 1):
                match = next(
                    r
                    for r in val_rows
                    if r["variant"] == PRIMARY_VARIANT and r["pair_id"] == pid and r["repeat"] == rep
                )
                if not match.get("valid") or not match.get("attempt"):
                    rep_1pct.append(0.0)
                    rep_025pct.append(0.0)
                    continue
                pred_mesh = load_mesh(val_study_dir / match["attempt"] / "model.stl")
                pred_pts, _ = trimesh.sample.sample_surface(pred_mesh, samples, seed=seed_val + 100)
                ref_pts, _ = trimesh.sample.sample_surface(ref_mesh, samples, seed=seed_val + 101)
                fwd = surface_distances(ref_mesh, pred_pts)
                bwd = surface_distances(pred_mesh, ref_pts)
                rep_1pct.append(f_score(fwd, bwd, 0.01 * ref_extents[pid]))
                rep_025pct.append(f_score(fwd, bwd, 0.0025 * ref_extents[pid]))
            part_scores_1pct.append(statistics.mean(rep_1pct))
            part_scores_025pct.append(statistics.mean(rep_025pct))
        seed_rows.append(
            {
                "eval_seed": seed_val,
                "f_score_at_1pct": round(statistics.mean(part_scores_1pct), 6),
                "f_score_at_025pct": round(statistics.mean(part_scores_025pct), 6),
            }
        )
    return tau_rows, seed_rows


def _curve_point_from_variant(
    *,
    factor: str,
    level_value: float,
    label: str,
    study_name: str,
    variant_key: str,
    summary_entry: dict[str, Any] | None,
    trial_rows: list[dict[str, Any]],
    clean_iou: float | None,
    clean_f: float | None,
) -> dict[str, Any]:
    v_trials = [r for r in trial_rows if r["variant"] == variant_key]
    valid_ious = [float(r["iou"]) for r in v_trials if r.get("valid") and r.get("iou") is not None]
    dims = [r["passport_dimensions"] for r in v_trials if r.get("passport_dimensions") is not None]
    unres = [r["dims_unresolved"] for r in v_trials if r.get("dims_unresolved") is not None]
    iou_val = summary_entry.get("iou") if summary_entry else None
    f_val = summary_entry.get("f_score") if summary_entry else None
    return {
        "factor": factor,
        "level_value": level_value,
        "label": label,
        "study": study_name,
        "variant": variant_key,
        "measured": summary_entry.get("measured", 0) if summary_entry else 0,
        "expected": summary_entry.get("expected", 0) if summary_entry else 0,
        "iou": round(iou_val, 6) if iou_val is not None else None,
        "valid_only_iou": round(statistics.mean(valid_ious), 6) if valid_ious else None,
        "iou_part_std": (
            round(summary_entry["iou_part_std"], 6)
            if summary_entry and summary_entry.get("iou_part_std") is not None
            else None
        ),
        "f_score": round(f_val, 6) if f_val is not None else None,
        "validity": (
            round(summary_entry["validity"], 6)
            if summary_entry and summary_entry.get("validity") is not None
            else None
        ),
        "seconds_mean": (
            round(summary_entry["seconds_mean"], 2)
            if summary_entry and summary_entry.get("seconds_mean") is not None
            else None
        ),
        "output_tokens_mean": (
            round(summary_entry["output_tokens_mean"], 1)
            if summary_entry and summary_entry.get("output_tokens_mean") is not None
            else None
        ),
        "passport_dims_mean": round(statistics.mean(dims), 2) if dims else None,
        "passport_unresolved_mean": round(statistics.mean(unres), 2) if unres else None,
        "delta_iou_vs_clean": (
            round(iou_val - clean_iou, 6) if iou_val is not None and clean_iou is not None else None
        ),
        "delta_f_score_vs_clean": (
            round(f_val - clean_f, 6) if f_val is not None and clean_f is not None else None
        ),
    }


def run_diagnostics(
    root: Path,
    *,
    val_study_name: str = "01-drawing-passport-val-all-r3",
    dev_study_name: str = "01-drawing-passport-dev-all-r1",
    noise_study_name: str = "02-robustness-image-noise-val-all-r3",
    resolution_study_name: str = "03-robustness-image-resolution-val-all-r3",
    output_subdir: str = "results/hw3-diagnostics",
) -> dict[str, Any]:
    """Формирует полный пакет таблиц и визуализаций ДЗ 3 без вызовов внешнего API."""
    val_dir = study_path(root, val_study_name)
    val_study_meta = verify_study(val_dir)
    manifest = check_manifest(
        root,
        val_study_meta["config"]["manifest"],
        validation_size=val_study_meta["config"]["execution"]["validation_size"],
        require_val=(val_study_meta["split"] == "val"),
    )

    val_study, val_rows, val_summary = collect_enriched_trials(root, val_study_name, manifest)
    all_error_rows = list(val_rows)

    dev_rows: list[dict[str, Any]] = []
    dev_summary: dict[str, Any] | None = None
    if study_path(root, dev_study_name).is_dir():
        _, dev_rows, dev_summary = collect_enriched_trials(root, dev_study_name, manifest)
        all_error_rows.extend(dev_rows)

    # Медианное число размеров паспорта по каждой детали (из 03_passport_only).
    passport_dims_by_part: dict[str, float] = {}
    for row in [*val_rows, *dev_rows]:
        if row["variant"] == PRIMARY_VARIANT and row.get("passport_dimensions") is not None:
            passport_dims_by_part.setdefault(row["pair_id"], 0.0)
    for pid in list(passport_dims_by_part):
        vals = [
            float(r["passport_dimensions"])
            for r in [*val_rows, *dev_rows]
            if r["pair_id"] == pid
            and r["variant"] == PRIMARY_VARIANT
            and r.get("passport_dimensions") is not None
        ]
        passport_dims_by_part[pid] = statistics.median(vals) if vals else 0.0

    descriptors = extract_part_descriptors(root, manifest, passport_dims_by_part)

    # Срезы на val (основные) и dev (справочные).
    slices_val, flat_val = compute_slice_tables(val_rows, descriptors, val_study["split"])
    slices_dev: dict[str, list[dict[str, Any]]] = {}
    flat_dev: list[dict[str, Any]] = []
    if dev_rows:
        slices_dev, flat_dev = compute_slice_tables(dev_rows, descriptors, "dev")

    # Кривые устойчивости к входным искажениям (шум и разрешение).
    clean_entry = val_summary["variants"].get(PRIMARY_VARIANT, {})
    clean_iou = clean_entry.get("iou")
    clean_f = clean_entry.get("f_score")

    noise_rows: list[dict[str, Any]] = []
    noise_summary: dict[str, Any] = {"variants": {}}
    if study_path(root, noise_study_name).is_dir():
        _, noise_rows, noise_summary = collect_enriched_trials(root, noise_study_name, manifest)
        all_error_rows.extend(noise_rows)

    res_rows: list[dict[str, Any]] = []
    res_summary: dict[str, Any] = {"variants": {}}
    if study_path(root, resolution_study_name).is_dir():
        _, res_rows, res_summary = collect_enriched_trials(root, resolution_study_name, manifest)
        all_error_rows.extend(res_rows)

    noise_curve = [
        _curve_point_from_variant(
            factor="gaussian_noise_std",
            level_value=0.0,
            label="σ=0 (контроль)",
            study_name=val_study_name,
            variant_key=PRIMARY_VARIANT,
            summary_entry=clean_entry,
            trial_rows=val_rows,
            clean_iou=clean_iou,
            clean_f=clean_f,
        ),
        _curve_point_from_variant(
            factor="gaussian_noise_std",
            level_value=25.0,
            label="σ=25",
            study_name=noise_study_name,
            variant_key="01_noise_sigma25",
            summary_entry=noise_summary["variants"].get("01_noise_sigma25"),
            trial_rows=noise_rows,
            clean_iou=clean_iou,
            clean_f=clean_f,
        ),
        _curve_point_from_variant(
            factor="gaussian_noise_std",
            level_value=60.0,
            label="σ=60",
            study_name=noise_study_name,
            variant_key="02_noise_sigma60",
            summary_entry=noise_summary["variants"].get("02_noise_sigma60"),
            trial_rows=noise_rows,
            clean_iou=clean_iou,
            clean_f=clean_f,
        ),
    ]

    orig_max_side = max(
        (descriptors[pid]["png_width"] for pid in val_study["pairs"] if pid in descriptors),
        default=2487,
    )
    resolution_curve = [
        _curve_point_from_variant(
            factor="max_side_px",
            level_value=float(orig_max_side),
            label=f"{orig_max_side}px (контроль)",
            study_name=val_study_name,
            variant_key=PRIMARY_VARIANT,
            summary_entry=clean_entry,
            trial_rows=val_rows,
            clean_iou=clean_iou,
            clean_f=clean_f,
        ),
        _curve_point_from_variant(
            factor="max_side_px",
            level_value=1280.0,
            label="1280px",
            study_name=resolution_study_name,
            variant_key="01_max_side_1280",
            summary_entry=res_summary["variants"].get("01_max_side_1280"),
            trial_rows=res_rows,
            clean_iou=clean_iou,
            clean_f=clean_f,
        ),
        _curve_point_from_variant(
            factor="max_side_px",
            level_value=768.0,
            label="768px",
            study_name=resolution_study_name,
            variant_key="02_max_side_0768",
            summary_entry=res_summary["variants"].get("02_max_side_0768"),
            trial_rows=res_rows,
            clean_iou=clean_iou,
            clean_f=clean_f,
        ),
    ]

    # Групповой ресэмплинг разбиений по всем принятым деталям (val + dev).
    part_means_by_variant: dict[str, dict[str, float]] = {PRIMARY_VARIANT: {}, BASELINE_VARIANT: {}}
    for v_key in (PRIMARY_VARIANT, BASELINE_VARIANT):
        for pid, stats in val_summary["variants"].get(v_key, {}).get("per_part", {}).items():
            part_means_by_variant[v_key][pid] = stats["iou"]["mean"]
        if dev_summary:
            for pid, stats in dev_summary["variants"].get(v_key, {}).get("per_part", {}).items():
                part_means_by_variant[v_key][pid] = stats["iou"]["mean"]

    split_resampling = compute_group_split_resampling(
        manifest,
        part_means_by_variant,
        validation_size=int(val_study["config"]["execution"]["validation_size"]),
        canonical_val_parts=set(val_study["pairs"]),
    )
    tau_sweep, seed_sweep = compute_tau_and_seed_sensitivity(root, val_dir, val_study, val_rows, manifest)

    out_dir = root / output_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(out_dir / "error_cases.csv", all_error_rows)
    _write_csv(out_dir / "slices_val.csv", flat_val)
    if flat_dev:
        _write_csv(out_dir / "slices_dev.csv", flat_dev)
    _write_csv(out_dir / "robustness_table.csv", [*noise_curve, *resolution_curve])

    # Отбираем показательные реальные кейсы для карточек ошибок.
    heatmap_specs: list[dict[str, Any]] = []
    for candidate_spec in (
        (
            val_dir,
            "03_passport_only/KF0107-r03-a001",
            "E1 · KF0107 r3 (инверсия паза, IoU=0.923)",
            (0, 1),
        ),
        (
            val_dir,
            "03_passport_only/KF0107-r02-a001",
            "E2 · KF0107 r2 (аппроксимация резьбы M20LH, IoU=0.988)",
            (1, 2),
        ),
        (
            val_dir,
            "02_passport_png/KF0108-r01-a001",
            "E3 · KF0108 r1 (разрыв фаски на шаге 2, IoU=0.000)",
            (0, 2),
        ),
        (
            study_path(root, dev_study_name),
            "03_passport_only/KF0011-r01-a001",
            "E4 · KF0011 dev (огрубление зубьев, IoU=0.702)",
            (0, 1),
        ),
    ):
        s_dir, rel_attempt, card_title, axes_pair = candidate_spec
        t_dir = s_dir / rel_attempt
        if t_dir.is_dir():
            rcp_file = t_dir / "recipe.json"
            heatmap_specs.append(
                {
                    "pair_id": rel_attempt.split("/")[1].split("-")[0],
                    "title": card_title,
                    "model_path": t_dir / "model.stl",
                    "recipe": read_json(rcp_file) if rcp_file.is_file() else None,
                    "heatmap_axes": axes_pair,
                }
            )
    if not heatmap_specs and val_rows:
        first_row = val_rows[0]
        t_dir = val_dir / first_row["attempt"] if first_row.get("attempt") else val_dir
        heatmap_specs.append(
            {
                "pair_id": first_row["pair_id"],
                "title": f"{first_row['pair_id']} · {first_row['variant']}",
                "model_path": t_dir / "model.stl",
                "recipe": read_json(t_dir / "recipe.json") if (t_dir / "recipe.json").is_file() else None,
                "heatmap_axes": (0, 1),
            }
        )

    robustness_payload = {
        "noise_curve": noise_curve,
        "resolution_curve": resolution_curve,
        "repeat_stability_val": {
            "candidate_repeat_ious": val_summary["variants"]
            .get(PRIMARY_VARIANT, {})
            .get("repeat_means", {})
            .get("iou", []),
            "candidate_repeat_std": val_summary["variants"]
            .get(PRIMARY_VARIANT, {})
            .get("repeat_std", {})
            .get("iou"),
            "baseline_repeat_ious": val_summary["variants"]
            .get(BASELINE_VARIANT, {})
            .get("repeat_means", {})
            .get("iou", []),
            "baseline_repeat_std": val_summary["variants"]
            .get(BASELINE_VARIANT, {})
            .get("repeat_std", {})
            .get("iou"),
        },
        "group_split_resampling": split_resampling,
        "tau_sweep": tau_sweep,
        "eval_seed_sweep": seed_sweep,
    }

    plot_error_heatmaps(
        root,
        manifest,
        heatmap_specs,
        out_dir / "error_heatmaps.png",
        seed=int(val_study["config"]["evaluation"]["seed"]),
    )
    plot_slices_comparison({"val": slices_val, "dev": slices_dev}, out_dir / "slices_comparison.png")
    plot_input_degradation(root, manifest, robustness_payload, out_dir / "robustness_input_degradation.png")
    plot_split_and_tau_robustness(robustness_payload, out_dir / "robustness_split_and_tau.png")

    result_payload = {
        "selected_variant": PRIMARY_VARIANT,
        "baseline_variant": BASELINE_VARIANT,
        "val_study": val_study_name,
        "dev_study": dev_study_name if dev_rows else None,
        "noise_study": noise_study_name if noise_rows else None,
        "resolution_study": resolution_study_name if res_rows else None,
        "part_descriptors": descriptors,
        "slices": {"val": slices_val, "dev": slices_dev},
        "robustness": robustness_payload,
    }
    write_json(out_dir / "diagnostics_summary.json", result_payload)
    log("ДИАГНОСТИКА", f"Артефакты ДЗ 3 сохранены в {out_dir}")
    return result_payload
