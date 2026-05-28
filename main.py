#!/usr/bin/env python3
"""
comfyui_batch_extractor.py
Сканирует текущую папку и все подпапки.
Поддерживаемые форматы: PNG, MP4, MP3
Извлекает модели .gguf / .safetensors, сохраняет CSV,
и создаёт символические ссылки в папке коллекции.

Зависимости:
    pip install Pillow mutagen
"""

import json
import csv
import sys
import os
import struct
from pathlib import Path
from PIL import Image

try:
    from mutagen.id3 import ID3, ID3NoHeaderError
    MUTAGEN_OK = True
except ImportError:
    MUTAGEN_OK = False
    print("[!] mutagen не установлен. MP3 не будут обработаны.")
    print("    Установите: pip install mutagen\n")


# ─────────────────────────────────────────────
# Настройки — измените под себя
# ─────────────────────────────────────────────

# Папка для коллекции символических ссылок.
# Можно задать через аргумент командной строки:
#   python comfyui_batch_extractor.py C:\AI_Collection
# Или прямо здесь:
DEFAULT_COLLECTION_DIR = r"C:\AI_Collection"


# ─────────────────────────────────────────────
# Утилиты JSON
# ─────────────────────────────────────────────

def safe_json_loads(value) -> tuple[bool, any]:
    if isinstance(value, (bytes, bytearray)):
        try:
            value = value.decode("utf-8", errors="strict")
        except (UnicodeDecodeError, ValueError):
            return False, None
    if not isinstance(value, str):
        return False, None
    stripped = value.lstrip()
    if not stripped or stripped[0] not in ("{", "["):
        return False, None
    try:
        return True, json.loads(value)
    except (json.JSONDecodeError, ValueError):
        return False, None


def find_models_in_value(value, extensions=(".gguf", ".safetensors")):
    results = set()
    if isinstance(value, str):
        lower = value.lower()
        for ext in extensions:
            if ext in lower:
                results.add(value)
    elif isinstance(value, dict):
        for v in value.values():
            results.update(find_models_in_value(v, extensions))
    elif isinstance(value, (list, tuple)):
        for item in value:
            results.update(find_models_in_value(item, extensions))
    return results


def parse_nodes(json_str) -> list[dict]:
    ok, data = safe_json_loads(json_str)
    if not ok or not isinstance(data, dict):
        return []
    results = []
    extensions = (".gguf", ".safetensors")
    for node_id, node_data in data.items():
        if not isinstance(node_data, dict):
            continue
        class_type = node_data.get("class_type", "unknown")
        inputs = node_data.get("inputs", {})
        if not isinstance(inputs, dict):
            continue
        for val in inputs.values():
            if not isinstance(val, str):
                continue
            for ext in extensions:
                if ext in val.lower():
                    results.append({
                        "node_type": class_type,
                        "full_path": val,
                        "node_id": node_id,
                    })
    return results


def models_from_json_candidates(candidates: list, source_key: str = "?") -> list[dict]:
    all_models = []
    seen = set()
    for candidate in candidates:
        models = parse_nodes(candidate)
        if not models:
            ok, data = safe_json_loads(candidate)
            if ok:
                for path in find_models_in_value(data):
                    if path.lower() not in seen:
                        seen.add(path.lower())
                        all_models.append({"node_type": f"[{source_key}]", "full_path": path, "node_id": "?"})
        else:
            for m in models:
                if m["full_path"].lower() not in seen:
                    seen.add(m["full_path"].lower())
                    all_models.append(m)
    return all_models


def dedupe(models: list[dict]) -> list[dict]:
    seen = {}
    for m in models:
        k = m["full_path"].lower()
        if k not in seen:
            seen[k] = m
    return list(seen.values())


# ─────────────────────────────────────────────
# Экстракторы по формату
# ─────────────────────────────────────────────

def extract_from_png(png_path: Path) -> list[dict]:
    try:
        img = Image.open(png_path)
        metadata = img.info
    except Exception as e:
        print(f"  [!] PNG ошибка чтения {png_path.name}: {e}")
        return []

    all_models = []
    seen = set()

    for key in ("workflow", "prompt"):
        if key in metadata:
            for m in parse_nodes(metadata[key]):
                if m["full_path"].lower() not in seen:
                    seen.add(m["full_path"].lower())
                    all_models.append(m)

    if not all_models:
        for key, value in metadata.items():
            ok, data = safe_json_loads(value)
            if ok:
                found = find_models_in_value(data)
            elif isinstance(value, str):
                found = find_models_in_value(value)
            else:
                found = set()
            for path in found:
                if path.lower() not in seen:
                    seen.add(path.lower())
                    all_models.append({"node_type": f"[{key}]", "full_path": path, "node_id": "?"})

    return all_models


def _iter_mp4_atoms(data: bytes, offset: int = 0, end: int = None):
    if end is None:
        end = len(data)
    while offset + 8 <= end:
        size = struct.unpack_from(">I", data, offset)[0]
        name = data[offset + 4: offset + 8].decode("latin-1", errors="replace")
        if size < 8:
            break
        payload = data[offset + 8: offset + size]
        yield name, payload
        offset += size


def extract_from_mp4(mp4_path: Path) -> list[dict]:
    try:
        data = mp4_path.read_bytes()
    except Exception as e:
        print(f"  [!] MP4 ошибка чтения {mp4_path.name}: {e}")
        return []

    candidates = []

    def scan_atoms(raw: bytes, depth: int = 0):
        for name, payload in _iter_mp4_atoms(raw):
            if name in ("moov", "udta", "trak", "mdia", "minf", "stbl", "ilst", "meta"):
                sub = payload[4:] if name == "meta" else payload
                scan_atoms(sub, depth + 1)
            else:
                text = None
                for skip in (0, 4, 8, 16):
                    try:
                        chunk = payload[skip:]
                        if chunk:
                            text = chunk.decode("utf-8", errors="strict")
                            break
                    except UnicodeDecodeError:
                        continue
                if text:
                    stripped = text.lstrip()
                    if stripped and stripped[0] in ("{", "["):
                        candidates.append(text)

    scan_atoms(data)
    return dedupe(models_from_json_candidates(candidates, source_key="mp4_atom"))


def extract_from_mp3(mp3_path: Path) -> list[dict]:
    if not MUTAGEN_OK:
        return []
    candidates = []
    try:
        tags = ID3(str(mp3_path))
        for tag_key, tag_val in tags.items():
            text = None
            if hasattr(tag_val, "text"):
                text = " ".join(str(t) for t in tag_val.text)
            elif hasattr(tag_val, "value"):
                text = str(tag_val.value)
            else:
                text = str(tag_val)
            if text:
                stripped = text.lstrip()
                if stripped and stripped[0] in ("{", "["):
                    candidates.append(text)
    except ID3NoHeaderError:
        pass
    except Exception as e:
        print(f"  [!] MP3 ошибка чтения {mp3_path.name}: {e}")
    return dedupe(models_from_json_candidates(candidates, source_key="id3_tag"))


EXTENSIONS = {
    ".png": extract_from_png,
    ".mp4": extract_from_mp4,
    ".mp3": extract_from_mp3,
}


# ─────────────────────────────────────────────
# Символические ссылки
# ─────────────────────────────────────────────

def check_symlink_support() -> bool:
    """
    Проверяет возможность создания симлинков на Windows.
    Требует: права администратора ИЛИ включённый Developer Mode.
    """
    if os.name != "nt":
        return True  # Linux/macOS — всегда OK

    test_dir = Path(os.environ.get("TEMP", ".")) / "_symlink_test"
    test_dir.mkdir(exist_ok=True)
    test_target = test_dir / "target.txt"
    test_link   = test_dir / "link.txt"
    test_target.write_text("test")
    try:
        test_link.symlink_to(test_target)
        test_link.unlink()
        return True
    except (OSError, NotImplementedError):
        return False
    finally:
        try:
            test_target.unlink()
            test_dir.rmdir()
        except Exception:
            pass


def create_symlinks(
    file_path: Path,
    models: list[dict],
    collection_dir: Path,
    symlink_ok: bool,
    stats: dict,
):
    """
    Для каждой модели создаёт папку в collection_dir
    и кладёт туда символическую ссылку на file_path.
    """
    if not symlink_ok:
        return

    for m in models:
        # Имя модели = последний компонент пути (сам файл .safetensors/.gguf)
        model_filename = Path(m["full_path"].replace("\\", "/")).name
        if not model_filename:
            continue

        model_dir = collection_dir / model_filename
        model_dir.mkdir(parents=True, exist_ok=True)

        link_path = model_dir / file_path.name

        # Если ссылка уже существует — пропускаем
        if link_path.exists() or link_path.is_symlink():
            stats["symlinks_skipped"] += 1
            continue

        try:
            link_path.symlink_to(file_path)
            stats["symlinks_created"] += 1
        except Exception as e:
            print(f"  [!] Не удалось создать ссылку {link_path}: {e}")
            stats["symlinks_failed"] += 1


# ─────────────────────────────────────────────
# Главная функция
# ─────────────────────────────────────────────

def main():
    # Папка коллекции: из аргумента командной строки или DEFAULT_COLLECTION_DIR
    if len(sys.argv) >= 2:
        collection_dir = Path(sys.argv[1])
    else:
        collection_dir = Path(DEFAULT_COLLECTION_DIR)

    root = Path(".")
    output_csv = Path("comfyui_models.csv")

    print(f"=== ComfyUI Batch Extractor ===")
    print(f"Папка коллекции: {collection_dir.resolve()}")
    print()

    # Проверяем поддержку симлинков
    symlink_ok = check_symlink_support()
    if not symlink_ok:
        print("[!] ВНИМАНИЕ: создание символических ссылок недоступно.")
        print("    На Windows нужно одно из двух:")
        print("    1. Запустить программу от имени Администратора")
        print("    2. Включить Developer Mode:")
        print("       Параметры → Конфиденциальность и безопасность → Для разработчиков")
        print("    Символические ссылки созданы НЕ будут, CSV будет сохранён.")
        print()

    # Создаём папку коллекции заранее
    if symlink_ok:
        collection_dir.mkdir(parents=True, exist_ok=True)

    # Сканируем файлы
    all_files = []
    for ext in EXTENSIONS:
        all_files.extend(root.rglob(f"*{ext}"))
    all_files = sorted(all_files)

    if not all_files:
        print("Файлы PNG / MP4 / MP3 не найдены в текущей папке и подпапках.")
        sys.exit(0)

    print(f"Найдено файлов: {len(all_files)}")
    print(f"Сканирование...\n")

    rows = []
    stats = {
        "total": 0,
        "with_models": 0,
        "empty": 0,
        "symlinks_created": 0,
        "symlinks_skipped": 0,
        "symlinks_failed": 0,
    }

    for file_path in all_files:
        ext = file_path.suffix.lower()
        extractor = EXTENSIONS.get(ext)
        print(f"  -> {file_path}")

        try:
            models = extractor(file_path) if extractor else []
        except Exception as e:
            print(f"  [!] Пропускаю {file_path.name}: {e}")
            models = []

        stats["total"] += 1

        if not models:
            stats["empty"] += 1
            continue

        stats["with_models"] += 1
        abs_path = file_path.resolve()

        # CSV строка
        row = [str(abs_path)]
        for m in models:
            row.append(m["node_type"])
            row.append(m["full_path"])
        rows.append(row)

        # Символические ссылки
        create_symlinks(abs_path, models, collection_dir, symlink_ok, stats)

    # Записываем CSV
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter=";")
        max_models = max((len(r) - 1) // 2 for r in rows) if rows else 0
        header = ["file_path"]
        for i in range(1, max_models + 1):
            header += [f"node_type{i}", f"full_path{i}"]
        writer.writerow(header)
        writer.writerows(rows)

    print(f"\n=== Готово ===")
    print(f"Обработано файлов:       {stats['total']}")
    print(f"  с моделями:            {stats['with_models']}")
    print(f"  без метаданных:        {stats['empty']}")
    print(f"CSV сохранён в:          {output_csv.resolve()}")
    if symlink_ok:
        print(f"\nСимволические ссылки:")
        print(f"  создано:             {stats['symlinks_created']}")
        print(f"  уже существовало:    {stats['symlinks_skipped']}")
        print(f"  ошибок:              {stats['symlinks_failed']}")
        print(f"  папка коллекции:     {collection_dir.resolve()}")


if __name__ == "__main__":
    main()
