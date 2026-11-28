"""Графики ДЗ 3: тепловые карты ошибок, срезы данных, деградация входа и устойчивость разбиения/τ."""

from io import BytesIO
from pathlib import Path
from typing import Any

from src.core.config import ImagePerturbation
from src.llm.image import render_image_bytes


def _wrap_slice_label(label: str) -> str:
    replacements = {
        "Фланец с массивом (KF0030)": "Фланец\n(KF0030)",
        "Втулки с полостями и пазами": "Втулки\nс пазами",
        "Вал с сегм. пазами (KF0111)": "Вал\n(KF0111)",
        "L/D < 1.0 (диски/фланцы)": "L/D < 1.0\n(фланцы)",
        "1.0 ≤ L/D < 2.5 (средние втулки)": "1.0 ≤ L/D < 2.5\n(втулки)",
        "L/D ≥ 2.5 (длинные втулки/валы)": "L/D ≥ 2.5\n(валы)",
    }
    return replacements.get(label, label)


def plot_error_heatmaps(
    root: Path,
    manifest: dict,
    cases_to_plot: list[dict[str, Any]],
    output_path: Path,
    *,
    seed: int = 20261107,
) -> bool:
    """Строит карточки ошибок: XY-сечение, продольное YZ-сечение и карту поверхностной ошибки d(p, T)."""
    if not cases_to_plot:
        return False
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import trimesh
    from matplotlib.collections import LineCollection

    from src.evaluation.metrics import load_mesh, surface_distances

    items = {item["pair_id"]: item for item in manifest["items"]}
    data_dir = root / "data"
    nrows = len(cases_to_plot)
    fig, axes = plt.subplots(nrows, 3, figsize=(14.2, 3.8 * nrows), squeeze=False, constrained_layout=True)

    for row_idx, spec in enumerate(cases_to_plot):
        pair_id = spec["pair_id"]
        title_prefix = spec["title"]
        model_path: Path | None = spec.get("model_path")
        recipe_data: dict | None = spec.get("recipe")
        ref_mesh = load_mesh(data_dir / items[pair_id]["target_mesh"]["path"])
        tau_mm = 0.01 * float(np.linalg.norm(ref_mesh.extents))
        pred_mesh = load_mesh(model_path) if model_path is not None and model_path.is_file() else None

        # Панели 0 и 1: ортогональные сечения XY (ось Z=2) и YZ (ось X=0).
        for col_idx, (normal_axis, plane_name) in enumerate(((2, "Сечение XY"), (0, "Сечение YZ"))):
            ax = axes[row_idx, col_idx]
            projected = [i for i in range(3) if i != normal_axis]
            meshes_for_bounds = [ref_mesh] + ([pred_mesh] if pred_mesh is not None else [])
            b_min = np.min([m.bounds[0] for m in meshes_for_bounds], axis=0)
            b_max = np.max([m.bounds[1] for m in meshes_for_bounds], axis=0)

            for mesh, color, lw, alpha in (
                (ref_mesh, "#666666", 1.1, 0.75),
                (pred_mesh, "#0072b2", 1.0, 0.85),
            ):
                if mesh is None:
                    continue
                for frac in (0.25, 0.5, 0.75):
                    origin = ref_mesh.bounds.mean(axis=0)
                    origin[normal_axis] = (
                        ref_mesh.bounds[0, normal_axis] + frac * ref_mesh.extents[normal_axis]
                    )
                    segs = trimesh.intersections.mesh_plane(mesh, np.eye(3)[normal_axis], origin)
                    if len(segs):
                        ax.add_collection(
                            LineCollection(segs[:, :, projected], colors=color, linewidths=lw, alpha=alpha)
                        )
            margin = max(ref_mesh.extents) * 0.08
            panel_title = f"{title_prefix}\n{plane_name}" if col_idx == 0 else plane_name
            ax.set(
                xlim=(b_min[projected[0]] - margin, b_max[projected[0]] + margin),
                ylim=(b_min[projected[1]] - margin, b_max[projected[1]] + margin),
                xlabel="XYZ"[projected[0]] + ", мм",
                ylabel="XYZ"[projected[1]] + ", мм",
            )
            ax.set_title(panel_title, fontsize=9)
            ax.set_aspect("equal")
            ax.grid(alpha=0.2)
            if pred_mesh is None:
                ax.text(
                    0.5,
                    0.5,
                    "Сборка STL прервана\n(cad_error на шаге 2)",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                    fontsize=8.5,
                    color="#b22222",
                    bbox={"boxstyle": "round,pad=0.3", "facecolor": "#fff5f5", "edgecolor": "#d9534f"},
                )

        # Панель 2: пространственная тепловая карта d(p, T) или Z-диаграмма разорванных слоёв рецепта.
        ax_err = axes[row_idx, 2]
        if pred_mesh is not None:
            pts, _ = trimesh.sample.sample_surface(pred_mesh, 4096, seed=seed + 100)
            dists = surface_distances(ref_mesh, pts)
            order = np.argsort(dists)
            pts_sorted = pts[order]
            dists_sorted = dists[order]
            vmax = max(tau_mm * 2.5, float(np.percentile(dists, 98)), 0.5)
            proj_axes = spec.get("heatmap_axes", (0, 1))
            sc = ax_err.scatter(
                pts_sorted[:, proj_axes[0]],
                pts_sorted[:, proj_axes[1]],
                c=dists_sorted,
                cmap="magma_r",
                vmin=0.0,
                vmax=vmax,
                s=5,
                alpha=0.8,
            )
            cbar = fig.colorbar(sc, ax=ax_err, shrink=0.84, pad=0.02)
            cbar.set_label("d(p, эталон), мм", fontsize=8)
            over_tau = float(np.mean(dists > tau_mm)) * 100.0
            p95 = float(np.percentile(dists, 95))
            ax_err.set(
                xlabel="XYZ"[proj_axes[0]] + ", мм",
                ylabel="XYZ"[proj_axes[1]] + ", мм",
            )
            ax_err.set_title(f"Отклонение d(p, T): P95={p95:.2f} мм (>τ: {over_tau:.1f}%)", fontsize=9)
            ax_err.set_aspect("equal")
            ax_err.grid(alpha=0.2)
        elif recipe_data and recipe_data.get("steps"):
            steps = recipe_data["steps"][:6]
            max_z = 1.0
            for idx, step in enumerate(steps, 1):
                z0 = float(step["z"])
                dz = float(step["depth"]) if step["direction"] == "+Z" else -float(step["depth"])
                z_low, z_high = min(z0, z0 + dz), max(z0, z0 + dz)
                max_z = max(max_z, z_high)
                prof = step["profile"]
                rad = float(prof.get("radius", max(prof.get("width", 10.0), 10.0) / 2.0))
                color = "#d55e00" if idx == 2 else ("#2e8b57" if step["action"] == "add" else "#0072b2")
                ax_err.barh(
                    idx,
                    max(z_high - z_low, 0.8),
                    left=z_low,
                    height=0.56,
                    color=color,
                    alpha=0.85,
                    edgecolor="#222222",
                )
                ax_err.text(
                    z_high + 1.5,
                    idx,
                    f"{step['action']} r={rad:.2f}, z=[{z_low:.2f}..{z_high:.2f}]",
                    va="center",
                    fontsize=7.5,
                )
            ax_err.set(
                xlim=(-2.0, max_z * 1.62),
                yticks=range(1, len(steps) + 1),
                yticklabels=[f"Шаг {i}" for i in range(1, len(steps) + 1)],
                xlabel="Осевая координата Z, мм",
            )
            ax_err.set_title("Разрыв по Z между шагом 1 и шагом 2 (cad_error)", fontsize=9)
            ax_err.invert_yaxis()
            ax_err.grid(axis="x", alpha=0.25)

    fig.suptitle(
        "Типовые ошибки модели: ортогональные сечения (серый — эталон, синий — модель) "
        "и локализация дефектов",
        fontsize=11,
        fontweight="bold",
    )
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return True


def plot_slices_comparison(slices_summary: dict[str, Any], output_path: Path) -> None:
    """Строит 3-панельный график сравнения метрик выбранного решения и baseline по срезам val."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    val_slices = slices_summary["val"]
    slice_defs = [
        ("family_type", "Срез 1: Семейство детали (val)"),
        ("aspect_regime", "Срез 2: Удлинение L/D (val)"),
        ("drawing_density", "Срез 3: Плотность размеров (val)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.9), constrained_layout=True)
    variant_styles = [
        ("03_passport_only", "03 · Только паспорт (выбранная)", "#1b7837"),
        ("01_baseline_direct", "01 · Baseline (direct)", "#4c72b0"),
    ]

    for ax, (slice_key, title) in zip(axes, slice_defs, strict=True):
        groups = val_slices.get(slice_key, [])
        if not groups:
            continue
        x = np.arange(len(groups))
        width = 0.36
        x_labels = [
            f"{_wrap_slice_label(g['short_label'])}\n(n={g['parts_count']}, {g['trials_count']} пр.)"
            for g in groups
        ]

        for v_idx, (v_key, v_label, color) in enumerate(variant_styles):
            offset = (v_idx - 0.5) * width
            means = [float(g["variants"].get(v_key, {}).get("iou_mean") or 0.0) for g in groups]
            stds = [float(g["variants"].get(v_key, {}).get("iou_trial_std") or 0.0) for g in groups]
            lower = [min(m, s) for m, s in zip(means, stds, strict=True)]
            upper = [min(max(0.0, 1.0 - m), s) for m, s in zip(means, stds, strict=True)]
            bars = ax.bar(
                x + offset,
                means,
                width=width * 0.9,
                color=color,
                alpha=0.88,
                label=v_label,
                yerr=[lower, upper],
                capsize=3,
                error_kw={"elinewidth": 1.0, "alpha": 0.65},
            )
            for bar, mean_val, up_val in zip(bars, means, upper, strict=True):
                ax.annotate(
                    f"{mean_val:.3f}",
                    (bar.get_x() + bar.get_width() / 2, min(1.04, mean_val + up_val + 0.015)),
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    fontweight="bold",
                )
        ax.set(xticks=x, ylim=(0.0, 1.14), ylabel="Средний IoU")
        ax.set_xticklabels(x_labels, fontsize=8.5)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.25)

    axes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle(
        "Диагностика по срезам на проверочной выборке val "
        "(усы — разброс попыток в физических границах [0, 1])",
        fontsize=11,
        fontweight="bold",
    )
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_input_degradation(
    root: Path,
    manifest: dict,
    robustness: dict[str, Any],
    output_path: Path,
) -> None:
    """Строит визуальные кропы искажённых чертежей и кривые устойчивости к шуму и разрешению."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    sample_item = next(
        (it for it in manifest["items"] if it["pair_id"] == "KF0107"),
        manifest["items"][0],
    )
    png_path = root / "data" / sample_item["input_png"]["path"]
    raw_bytes = png_path.read_bytes()

    preview_specs = [
        ("Контроль\n2487px, σ=0", None),
        ("Шум σ=25\n(~10% шкалы)", ImagePerturbation(gaussian_noise_std=25.0, seed=20261128)),
        ("Шум σ=60\n(~24% шкалы)", ImagePerturbation(gaussian_noise_std=60.0, seed=20261128)),
        ("Сжатие 1280px\n(~150 DPI)", ImagePerturbation(max_side_override=1280, seed=20261128)),
        ("Сжатие 768px\n(~90 DPI)", ImagePerturbation(max_side_override=768, seed=20261128)),
    ]

    fig = plt.figure(figsize=(13.8, 7.0), constrained_layout=True)
    gs = fig.add_gridspec(2, 10, height_ratios=[1.0, 1.4])

    # Верхний ряд: 5 кропов одной и той же зоны размерных чисел на листе.
    for idx, (title, pert) in enumerate(preview_specs):
        ax = fig.add_subplot(gs[0, idx * 2 : (idx + 1) * 2])
        rendered, _ = render_image_bytes(raw_bytes, stem=png_path.stem, max_side=4096, perturbation=pert)
        with Image.open(BytesIO(rendered)) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            box = (int(0.16 * w), int(0.28 * h), int(0.42 * w), int(0.56 * h))
            crop = rgb.crop(box)
            ax.imshow(crop)
        ax.set_title(title, fontsize=8.5)
        ax.set_xticks([])
        ax.set_yticks([])

    # Нижний ряд: кривые деградации по шуму (слева) и разрешению (справа) на равномерной шкале уровней.
    panels = [
        (gs[1, 0:5], robustness["noise_curve"], "Уровень гауссова скан-шума на входе"),
        (gs[1, 5:10], robustness["resolution_curve"], "Уровень сжатия разрешения входного PNG"),
    ]
    for sub_spec, curve, xlabel in panels:
        ax = fig.add_subplot(sub_spec)
        xs = list(range(len(curve)))
        valid_pts = [
            (idx, pt["iou"], pt["f_score"], pt["validity"], pt.get("valid_only_iou"))
            for idx, pt in enumerate(curve)
            if pt["iou"] is not None
        ]
        if valid_pts:
            vx = [p[0] for p in valid_pts]
            vy = [p[1] for p in valid_pts]
            vf = [p[2] for p in valid_pts]
            vv = [p[3] for p in valid_pts]
            v_cond = [p[4] for p in valid_pts]

            if all(val is not None for val in v_cond):
                ax.plot(
                    vx,
                    v_cond,
                    marker="D",
                    linewidth=1.8,
                    linestyle="-.",
                    color="#2b8cbe",
                    label="IoU (только валидные STL)",
                )
                for x_val, y_val in zip(vx, v_cond, strict=True):
                    ax.annotate(
                        f"{y_val:.3f}",
                        (x_val, y_val),
                        textcoords="offset points",
                        xytext=(0, 7),
                        ha="center",
                        fontsize=8,
                        color="#1d5f82",
                    )

            ax.plot(vx, vy, marker="o", linewidth=2.2, color="#1b7837", label="IoU (все 15, 0 за сбой)")
            ax.plot(vx, vf, marker="s", linewidth=1.6, linestyle="--", color="#6a51a3", label="F-score@1%")
            ax.plot(vx, vv, marker="^", linewidth=1.5, linestyle=":", color="#d55e00", label="Валидность STL")
            for x_val, y_val in zip(vx, vy, strict=True):
                ax.annotate(
                    f"{y_val:.3f}",
                    (x_val, y_val),
                    textcoords="offset points",
                    xytext=(0, -14),
                    ha="center",
                    fontsize=8.5,
                    fontweight="bold",
                    color="#1b7837",
                )
        ax.set(xlabel=xlabel, ylabel="Значение метрики", ylim=(0.0, 1.13))
        ax.set_xticks(xs)
        ax.set_xticklabels([pt["label"] for pt in curve], fontsize=9)
        ax.grid(alpha=0.25)
        ax.legend(loc="lower left", fontsize=8)

    fig.suptitle(
        "Проверка устойчивости 03_passport_only к искажениям входа "
        f"(верх — фрагмент {sample_item['pair_id']})",
        fontsize=11,
        fontweight="bold",
    )
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_split_and_tau_robustness(robustness: dict[str, Any], output_path: Path) -> None:
    """Строит распределение метрик по групповым разбиениям family и кривую чувствительности F-score(τ)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    split_data = robustness["group_split_resampling"]
    tau_data = robustness["tau_sweep"]

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.7), constrained_layout=True)

    # Левая панель: распределение IoU по всем допустимым групповым разбиениям размера 5.
    ax0 = axes[0]
    cand_ious = np.array(split_data["candidate_ious"], dtype=float)
    base_ious = np.array(split_data["baseline_ious"], dtype=float)
    if len(cand_ious):
        bins = np.linspace(min(base_ious.min(), cand_ious.min()) - 0.01, 1.005, 22)
        ax0.hist(base_ious, bins=bins, alpha=0.48, color="#4c72b0", label="01 · Baseline (direct)")
        ax0.hist(cand_ious, bins=bins, alpha=0.62, color="#1b7837", label="03 · Только паспорт")
        canonical = split_data.get("canonical_val_candidate_iou")
        if canonical is not None:
            ax0.axvline(
                canonical,
                color="#111111",
                linestyle="--",
                linewidth=1.6,
                label=f"Канонический val ДЗ2 ({canonical:.3f})",
            )
        win_pct = split_data["candidate_win_or_tie_rate"] * 100.0
        ax0.set(
            xlabel="Средний IoU на допустимой проверочной пятёрке деталей",
            ylabel="Число групповых разбиений",
        )
        ax0.set_title(
            f"Групповые разбиения по family (N={split_data['num_splits']}, 03 ≥ 01 в {win_pct:.1f}%)",
            fontsize=9.5,
        )
        ax0.legend(loc="upper left", fontsize=8)
        ax0.grid(alpha=0.25)

    # Правая панель: чувствительность F-score@τ к допуску τ (% диагонали габарита).
    ax1 = axes[1]
    taus_pct = [row["tau_relative"] * 100.0 for row in tau_data]
    f_cand = [row["candidate_f_score"] for row in tau_data]
    f_base = [row["baseline_f_score"] for row in tau_data]
    ax1.plot(
        taus_pct,
        f_cand,
        marker="o",
        linewidth=2.1,
        color="#1b7837",
        label="03 · Только паспорт (среднее val)",
    )
    ax1.plot(
        taus_pct,
        f_base,
        marker="s",
        linewidth=1.9,
        linestyle="--",
        color="#4c72b0",
        label="01 · Baseline (среднее val)",
    )
    for part_id in sorted(tau_data[0].get("per_part_candidate", {})):
        curve_part = [row["per_part_candidate"][part_id] for row in tau_data]
        ax1.plot(taus_pct, curve_part, linewidth=1.0, alpha=0.5, linestyle=":", label=f"03 · {part_id}")

    ax1.axvline(1.0, color="#555555", linestyle="-.", linewidth=1.1, label="Протокол ДЗ2 (τ = 1.0%)")
    ax1.set_xscale("log")
    ax1.set(
        xticks=taus_pct,
        xticklabels=[f"{t:g}%" for t in taus_pct],
        ylim=(0.0, 1.06),
        xlabel="Относительный допуск поверхности τ (% диагонали габарита, лог. шкала)",
        ylabel="F-score@τ",
    )
    ax1.set_title("Чувствительность F-score@τ к допуску τ (val)", fontsize=9.5)
    ax1.grid(alpha=0.25)
    ax1.legend(loc="lower right", fontsize=7.5, ncol=2)

    fig.suptitle(
        "Офлайн-проверки устойчивости: смена проверочного разбиения по группам family и порога допуска τ",
        fontsize=11,
        fontweight="bold",
    )
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
