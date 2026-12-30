"""Генератор инженерной карточки проверки конструктора (card.json + card.md) для КОМПАС-3D."""

import re
from typing import Any

from src.schemas.passport import Passport
from src.schemas.recipe import Recipe

_THREAD_RE = re.compile(r"(?:резьб|\b[MmМм]\d+(?:[xх×]\d+(?:[.,]\d+)?)?(?:LH)?)", re.IGNORECASE)
_CONE_CHAMFER_RE = re.compile(r"(?:конус|фаск|[xх×]\s*45)", re.IGNORECASE)
_GEAR_RE = re.compile(r"(?:зуб|шлиц|эвольвент|модул)", re.IGNORECASE)


def _add_check(
    checks: list[dict[str, str]],
    seen: set[tuple[str, str]],
    category: str,
    source_id: str,
    reason: str,
    action: str,
) -> None:
    key = (category, source_id)
    if key in seen:
        return
    seen.add(key)
    checks.append(
        {
            "category": category,
            "source_id": source_id,
            "reason": reason,
            "recommended_action": action,
        }
    )


def build_verification_card(
    passport: Passport,
    recipe: Recipe,
    cad_info: dict[str, Any],
) -> tuple[dict[str, Any], str]:
    """Формирует структурированную и человекочитаемую карточку проверки для КОМПАС-3D."""
    bounds = cad_info.get("bounds_mm") or [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    extents = [round(float(bounds[1][i]) - float(bounds[0][i]), 3) for i in range(3)]
    add_steps = sum(1 for step in recipe.steps if step.action == "add")
    cut_steps = sum(1 for step in recipe.steps if step.action == "cut")
    noop_steps = [int(step) for step in (cad_info.get("noop_steps") or [])]

    checks: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()

    for feature in passport.features:
        text = f"{feature.kind} {feature.description}"
        if _THREAD_RE.search(text):
            _add_check(
                checks,
                seen,
                "thread_approximation",
                feature.id,
                f"Элемент {feature.id} ({feature.kind}): {feature.description}",
                "В 2.5D-рецепте резьба приближена цилиндром; нанести условную резьбу/профиль в КОМПАС-3D.",
            )
        if _CONE_CHAMFER_RE.search(text):
            _add_check(
                checks,
                seen,
                "taper_or_chamfer",
                feature.id,
                f"Элемент {feature.id} ({feature.kind}): {feature.description}",
                "Проверить конические переходы и торцевые фаски "
                "(в CSG могут быть аппроксимированы ступенями).",
            )
        if _GEAR_RE.search(text):
            _add_check(
                checks,
                seen,
                "gear_profile",
                feature.id,
                f"Элемент {feature.id} ({feature.kind}): {feature.description}",
                "Зубчатый/шлицевой венец приближён многоугольником; уточнить профиль инструментом КОМПАС-3D.",
            )
        if feature.status != "observed":
            _add_check(
                checks,
                seen,
                "uncertain_feature",
                feature.id,
                f"Элемент {feature.id} имеет статус '{feature.status}': {feature.description}",
                "Сверить геометрию элемента непосредственно с полем чертежа.",
            )

    for dim in passport.dimensions:
        dim_text = f"{dim.name} {dim.raw or ''}"
        if _THREAD_RE.search(dim_text):
            _add_check(
                checks,
                seen,
                "thread_approximation",
                dim.id,
                f"Размер {dim.id} ({dim.name}: {dim.raw or '—'})",
                "Проверить номинальный диаметр, шаг и направление резьбы в модели КОМПАС-3D.",
            )
        if _CONE_CHAMFER_RE.search(dim_text):
            _add_check(
                checks,
                seen,
                "taper_or_chamfer",
                dim.id,
                f"Размер {dim.id} ({dim.name}: {dim.raw or '—'})",
                "Сверить фаску/конусность после импорта STEP в КОМПАС-3D.",
            )
        if dim.reading_status != "observed" or dim.binding_status != "observed":
            _add_check(
                checks,
                seen,
                "uncertain_dimension",
                dim.id,
                f"Размер {dim.id} ({dim.name}): reading={dim.reading_status}, binding={dim.binding_status}",
                "Уточнить числовое значение или привязку размера на исходном листе.",
            )

    for idx, item in enumerate(passport.unresolved, 1):
        _add_check(
            checks,
            seen,
            "unresolved_item",
            f"unresolved_{idx}",
            item,
            "Неразрешённый элемент чертежа: проверить и достроить вручную в КОМПАС-3D.",
        )

    if noop_steps:
        _add_check(
            checks,
            seen,
            "noop_cad_steps",
            "recipe",
            f"Шаги рецепта без изменения объёма тела (перекрытие): {noop_steps}",
            "Убедиться, что перекрывающиеся булевы операции не скрыли требуемый вырез или уступ.",
        )

    card_dict: dict[str, Any] = {
        "schema_version": "verification-card-1",
        "requires_manual_attention": len(checks) > 0,
        "geometry": {
            "solid_valid": bool(cad_info.get("solid_valid", True)),
            "body_count": int(cad_info.get("body_count", 1)),
            "volume_mm3": round(float(cad_info.get("volume_mm3", 0.0)), 3),
            "bounds_mm": bounds,
            "extents_mm": extents,
            "operations_total": len(recipe.steps),
            "add_steps": add_steps,
            "cut_steps": cut_steps,
            "noop_steps": noop_steps,
            "triangles": int(cad_info.get("triangles", 0)),
            "files": cad_info.get("files") or {},
        },
        "coordinates": passport.coordinates.model_dump(mode="json"),
        "views_count": len(passport.views),
        "features_count": len(passport.features),
        "dimensions_count": len(passport.dimensions),
        "features": [feat.model_dump(mode="json") for feat in passport.features],
        "dimensions": [dim.model_dump(mode="json") for dim in passport.dimensions],
        "general_notes": [note.model_dump(mode="json") for note in passport.general_notes],
        "manual_checks": checks,
    }

    solid_label = "валидное замкнутое тело (1 solid)" if card_dict["geometry"]["solid_valid"] else "ошибка"
    lines = [
        "# Карточка проверки 3D-модели для КОМПАС-3D",
        "",
        "## 1. Сводка построенного тела",
        "",
        f"- **Статус сборки:** {solid_label}",
        f"- **Объём:** `{card_dict['geometry']['volume_mm3']:.3f} мм³`",
        f"- **Габариты (ΔX × ΔY × ΔZ):** `{extents[0]:.3f} × {extents[1]:.3f} × {extents[2]:.3f} мм`",
        f"- **Операции CSG-рецепта:** `{len(recipe.steps)}` "
        f"(`add={add_steps}`, `cut={cut_steps}`, `noop={noop_steps}`)",
        "",
        "## 2. Принятая система координат и виды",
        "",
        f"- **База (`origin`):** {passport.coordinates.origin}",
        f"- **Ось `Z`:** {passport.coordinates.axis_z}",
        f"- **Распознано видов/разрезов:** `{len(passport.views)}`",
        "",
        "## 3. Требует обязательной проверки в КОМПАС-3D",
        "",
    ]

    if checks:
        for item in checks:
            lines.append(
                f"- **[{item['category']}] `{item['source_id']}`:** {item['reason']}  \n"
                f"  *Действие конструктора:* {item['recommended_action']}"
            )
    else:
        lines.append(
            "- Явных 2.5D-упрощений или неоднозначностей не выявлено; "
            "выполнить штатную контрольную сверку габаритов."
        )

    lines.extend(
        [
            "",
            "## 4. Распознанные размеры и элементы паспорта",
            "",
            "| ID | Размер / элемент | Надпись ЕСКД (`raw`) | Значение | Ед. | Чтение | Привязка |",
            "|---|---|---|---|---|---|---|",
        ]
    )
    for dim in passport.dimensions:
        val = "—" if dim.value is None else f"{dim.value:g}"
        unit = dim.unit or "—"
        raw = (dim.raw or "—").replace("|", "\\|")
        name = dim.name.replace("|", "\\|")
        lines.append(
            f"| `{dim.id}` | {name} | `{raw}` | `{val}` | `{unit}` | "
            f"`{dim.reading_status}` | `{dim.binding_status}` |"
        )

    if passport.general_notes:
        lines.extend(["", "## 5. Общие технические требования", ""])
        for note in passport.general_notes:
            lines.append(f"- {note.raw} *(статус: `{note.status}`)*")

    return card_dict, "\n".join(lines) + "\n"
