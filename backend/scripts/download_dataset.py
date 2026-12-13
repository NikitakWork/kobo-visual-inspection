#!/usr/bin/env python3
"""Скачивание датасета MVTec AD из зеркала на Hugging Face.

Источник: https://huggingface.co/datasets/foersben/mvtec-ad
Лицензия: CC BY-NC-SA 4.0 (некоммерческое использование).
Исходные изображения датасета НЕ публикуются в открытом репозитории.

Использование:
    python scripts/download_dataset.py [--category bottle] [--all]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    from huggingface_hub import snapshot_download
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "huggingface_hub не установлен. Установите: uv pip install huggingface_hub"
    ) from exc

REPO_ID = "foersben/mvtec-ad"
DATA_DIR = Path("data/raw")


def download_dataset(category: str | None = None, all_categories: bool = False) -> Path:
    """Скачать датасет (либо одну категорию, либо весь репозиторий)."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if all_categories:
        target = DATA_DIR / "mvtec_ad"
        print(f"[download] Загрузка полного датасета MVTec AD из {REPO_ID} ...")
        snapshot_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            local_dir=target,
            local_dir_use_symlinks=False,
        )
        print(f"[download] Готово: {target}")
        return target

    if category is None:
        raise SystemExit("Укажите --category <имя> или --all")

    # Фильтруем только файлы данной категории (экономия трафика и места).
    patterns = [f"{category}/**"]
    target = DATA_DIR / "mvtec_ad"
    print(f"[download] Загрузка категории '{category}' из {REPO_ID} ...")
    snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        local_dir=target,
        local_dir_use_symlinks=False,
        allow_patterns=patterns,
    )
    print(f"[download] Готово: {target}/{category}")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description="Скачать MVTec AD")
    parser.add_argument(
        "--category", type=str, default=None, help="Одна категория (например, bottle)"
    )
    parser.add_argument("--all", action="store_true", help="Весь датасет")
    args = parser.parse_args()

    if args.all and args.category:
        raise SystemExit("Выберите либо --category, либо --all, не оба.")

    download_dataset(category=args.category, all_categories=args.all)


if __name__ == "__main__":
    main()
