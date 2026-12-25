"""Prépare le dataset PPE au format YOLO à partir de Construction Safety (RF100).

Source publique, licence CC BY 4.0 :
https://huggingface.co/datasets/LibreYOLO/construction-safety-gsnvb
https://universe.roboflow.com/roboflow-100/construction-safety-gsnvb/dataset/1

Les classes retenues sont person, helmet et vest. Les classes no-helmet et
no-vest sont retirées des annotations. Aucun entraînement n'est lancé.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from PIL import Image
from ultralytics.data.augment import LetterBox
from ultralytics.utils.instance import Instances

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw" / "construction-safety-gsnvb"
OUT = ROOT / "outputs" / "dataset_analysis"

REPO_ID = "LibreYOLO/construction-safety-gsnvb"
SOURCE_URL = "https://universe.roboflow.com/roboflow-100/construction-safety-gsnvb/dataset/1"
MIRROR_URL = "https://huggingface.co/datasets/LibreYOLO/construction-safety-gsnvb"
LICENSE = "CC BY 4.0"

SPLIT_DIRS = {"train": "train", "val": "valid", "test": "test"}
TARGET_NAMES = {0: "person", 1: "helmet", 2: "vest"}
KEEP = {"person": 0, "helmet": 1, "vest": 2}
EXPECTED_SOURCE = ["helmet", "no-helmet", "no-vest", "person", "vest"]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
IMGSZ = 416
COLORS = {0: (60, 160, 60), 1: (0, 165, 255), 2: (220, 120, 40)}


def ensure_raw() -> None:
    if (RAW / "data.yaml").is_file():
        print(f"Source déjà présente : {RAW}")
        return
    from huggingface_hub import snapshot_download

    RAW.parent.mkdir(parents=True, exist_ok=True)
    print(f"Téléchargement de {REPO_ID} ...")
    snapshot_download(repo_id=REPO_ID, repo_type="dataset", local_dir=str(RAW))
    if not (RAW / "data.yaml").is_file():
        raise FileNotFoundError(f"data.yaml introuvable après téléchargement : {RAW}")


def load_source_names() -> list[str]:
    with (RAW / "data.yaml").open(encoding="utf-8") as handle:
        content = yaml.safe_load(handle)
    names = content["names"]
    if isinstance(names, dict):
        names = [names[key] for key in sorted(names, key=lambda item: int(item))]
    if list(names) != EXPECTED_SOURCE:
        raise RuntimeError(f"Classes source inattendues : {names}")
    return list(names)


def parse_label(path: Path) -> tuple[list[tuple[int, float, float, float, float]], list[str]]:
    rows: list[tuple[int, float, float, float, float]] = []
    errors: list[str] = []
    if not path.is_file():
        return rows, ["fichier manquant"]
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            errors.append(f"ligne {line_no}: {len(parts)} champs")
            continue
        try:
            class_value = float(parts[0])
            if not class_value.is_integer() or not 0 <= class_value < len(EXPECTED_SOURCE):
                errors.append(f"ligne {line_no}: identifiant de classe invalide")
                continue
            class_id = int(class_value)
            x_center, y_center, width, height = (float(value) for value in parts[1:])
        except ValueError:
            errors.append(f"ligne {line_no}: valeur non numérique")
            continue
        rows.append((class_id, x_center, y_center, width, height))
    return rows, errors


def clip_box(x_center: float, y_center: float, width: float, height: float) -> tuple[tuple[float, float, float, float] | None, str]:
    values = (x_center, y_center, width, height)
    if not all(np.isfinite(values)):
        return None, "rejected"
    if width <= 0 or height <= 0 or width > 1.5 or height > 1.5:
        return None, "rejected"
    if not (-0.05 <= x_center <= 1.05 and -0.05 <= y_center <= 1.05):
        return None, "rejected"
    x1 = x_center - width / 2
    y1 = y_center - height / 2
    x2 = x_center + width / 2
    y2 = y_center + height / 2
    overflow = max(0.0, -x1, -y1, x2 - 1.0, y2 - 1.0)
    x1, y1 = max(0.0, x1), max(0.0, y1)
    x2, y2 = min(1.0, x2), min(1.0, y2)
    new_width, new_height = x2 - x1, y2 - y1
    if new_width < 1e-3 or new_height < 1e-3:
        return None, "rejected"
    box = ((x1 + x2) / 2, (y1 + y2) / 2, new_width, new_height)
    return box, ("clipped" if overflow > 1e-4 else "ok")


def list_images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        raise FileNotFoundError(f"Dossier d'images introuvable : {folder}")
    return sorted(
        path for path in folder.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def image_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as image:
        width, height = image.size
        image.load()
    return width, height


def collect_records(source_names: list[str]) -> tuple[list[dict], dict]:
    stats = {
        "source_boxes": {name: 0 for name in source_names},
        "malformed_lines": 0,
        "missing_labels": 0,
        "rejected_boxes": 0,
        "clipped_boxes": 0,
        "dropped_class_boxes": {name: 0 for name in source_names if name not in KEEP},
        "unreadable_images": [],
    }
    records = []
    for split, raw_split in SPLIT_DIRS.items():
        image_dir = RAW / raw_split / "images"
        label_dir = RAW / raw_split / "labels"
        for image_path in list_images(image_dir):
            label_path = label_dir / f"{image_path.stem}.txt"
            rows, errors = parse_label(label_path)
            if not label_path.is_file():
                stats["missing_labels"] += 1
            stats["malformed_lines"] += sum(1 for error in errors if error != "fichier manquant")
            kept = []
            for class_id, x_center, y_center, width, height in rows:
                if class_id < 0 or class_id >= len(source_names):
                    stats["rejected_boxes"] += 1
                    continue
                class_name = source_names[class_id]
                stats["source_boxes"][class_name] += 1
                if class_name not in KEEP:
                    stats["dropped_class_boxes"][class_name] += 1
                    continue
                box, status = clip_box(x_center, y_center, width, height)
                if box is None:
                    stats["rejected_boxes"] += 1
                    continue
                if status == "clipped":
                    stats["clipped_boxes"] += 1
                kept.append((KEEP[class_name], *box))
            try:
                width, height = image_size(image_path)
            except Exception as exc:
                stats["unreadable_images"].append(f"{image_path.name}: {exc}")
                continue
            records.append(
                {
                    "split": split,
                    "src": image_path,
                    "stem": image_path.stem,
                    "suffix": image_path.suffix.lower(),
                    "width": width,
                    "height": height,
                    "boxes": kept,
                    "sha256": sha256(image_path),
                }
            )
    return records, stats


def drop_duplicates(records: list[dict]) -> tuple[list[dict], list[dict]]:
    """Conserve le doublon du split le plus tenu à l'écart (test, puis val, puis train)."""
    priority = {"test": 0, "val": 1, "train": 2}
    grouped: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        grouped[record["sha256"]].append(record)
    kept, removed = [], []
    for group in grouped.values():
        ordered = sorted(group, key=lambda item: (priority[item["split"]], item["stem"]))
        kept.append(ordered[0])
        removed.extend(ordered[1:])
    return kept, removed


def reset_output_dirs() -> None:
    for split in SPLIT_DIRS:
        for kind in ("images", "labels"):
            folder = DATA / kind / split
            if folder.exists():
                shutil.rmtree(folder)
            folder.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "examples").mkdir()
    (OUT / "letterbox_416").mkdir()


def write_dataset(records: list[dict]) -> None:
    for record in records:
        split = record["split"]
        destination = DATA / "images" / split / f"{record['stem']}{record['suffix']}"
        shutil.copy2(record["src"], destination)
        label_path = DATA / "labels" / split / f"{record['stem']}.txt"
        lines = [f"{class_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for class_id, x, y, w, h in record["boxes"]]
        label_path.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")
        record["image"] = destination
        record["label"] = label_path


def write_data_yaml() -> None:
    text = f"""# Detection of Personal Protective Equipment (PPE)
# Source : {SOURCE_URL}
# Miroir : {MIRROR_URL}
# Licence : {LICENSE}
# Classes source retirees des annotations : no-helmet, no-vest.
# Redimensionnement : Ultralytics LetterBox, imgsz={IMGSZ} (proportions conservees).
# Ce champ n'est pas lu par Ultralytics ; il se passe a l'entrainement : imgsz={IMGSZ}.

path: .
train: images/train
val: images/val
test: images/test

nc: 3
names:
  0: person
  1: helmet
  2: vest
"""
    (DATA / "data.yaml").write_text(text, encoding="utf-8")


def count_prepared(records: list[dict]) -> dict:
    summary = {}
    for split in SPLIT_DIRS:
        chosen = [record for record in records if record["split"] == split]
        boxes = {name: 0 for name in TARGET_NAMES.values()}
        images_with_class = {name: 0 for name in TARGET_NAMES.values()}
        empty = 0
        for record in chosen:
            present = set()
            if not record["boxes"]:
                empty += 1
            for class_id, *_ in record["boxes"]:
                name = TARGET_NAMES[class_id]
                boxes[name] += 1
                present.add(name)
            for name in present:
                images_with_class[name] += 1
        summary[split] = {
            "images": len(chosen),
            "boxes": boxes,
            "images_with_class": images_with_class,
            "images_without_target_box": empty,
        }
    return summary


def draw_boxes(image: np.ndarray, boxes: list[tuple[float, float, float, float]], absolute: bool) -> np.ndarray:
    canvas = image.copy()
    height, width = canvas.shape[:2]
    for class_id, x1, y1, x2, y2 in boxes:
        if not absolute:
            x_center, y_center, box_w, box_h = x1, y1, x2, y2
            x1 = int((x_center - box_w / 2) * width)
            y1 = int((y_center - box_h / 2) * height)
            x2 = int((x_center + box_w / 2) * width)
            y2 = int((y_center + box_h / 2) * height)
        else:
            x1, y1, x2, y2 = (int(round(value)) for value in (x1, y1, x2, y2))
        color = COLORS[class_id]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            canvas,
            TARGET_NAMES[class_id],
            (x1, max(16, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )
    return canvas


def letterbox_image(image: np.ndarray, boxes: list[tuple[int, float, float, float, float]]):
    transform = LetterBox(new_shape=(IMGSZ, IMGSZ), auto=False, scaleup=True, center=True, stride=32)
    if not boxes:
        resized = transform(image=image)
        return resized, np.zeros((0, 4), dtype=np.float32), 0.0
    array = np.array([[x, y, w, h] for _, x, y, w, h in boxes], dtype=np.float32)
    instances = Instances(array, bbox_format="xywh", normalized=True)
    output = transform(labels={"img": image, "instances": instances})
    predicted = np.asarray(output["instances"].bboxes, dtype=np.float32)
    manual = []
    height, width = image.shape[:2]
    ratio = min(IMGSZ / height, IMGSZ / width)
    new_width = max(round(width * ratio), 1)
    new_height = max(round(height * ratio), 1)
    pad_w = (IMGSZ - new_width) / 2
    pad_h = (IMGSZ - new_height) / 2
    left = round(pad_w - 0.1)
    top = round(pad_h - 0.1)
    for _, x_center, y_center, box_w, box_h in boxes:
        manual.append(
            [
                (x_center - box_w / 2) * width * ratio + left,
                (y_center - box_h / 2) * height * ratio + top,
                (x_center + box_w / 2) * width * ratio + left,
                (y_center + box_h / 2) * height * ratio + top,
            ]
        )
    manual_array = np.array(manual, dtype=np.float32)
    error = float(np.max(np.abs(predicted - manual_array))) if len(manual_array) else 0.0
    return output["img"], predicted, error


def check_letterbox(records: list[dict]) -> dict:
    errors = []
    shapes = set()
    max_error = 0.0
    checked = 0
    for record in records:
        image = cv2.imread(str(record["image"]))
        if image is None:
            errors.append(record["image"].name)
            continue
        resized, _, error = letterbox_image(image, record["boxes"])
        shapes.add(tuple(int(value) for value in resized.shape))
        max_error = max(max_error, error)
        checked += 1
    return {
        "images_checked": checked,
        "unreadable": errors,
        "output_shapes": [list(shape) for shape in sorted(shapes)],
        "max_abs_error_px": max_error,
        "imgsz": IMGSZ,
        "method": "ultralytics.data.augment.LetterBox",
        "auto": False,
        "scale_fill": False,
    }


def save_examples(records: list[dict]) -> list[str]:
    saved = []
    for split in SPLIT_DIRS:
        chosen = [record for record in records if record["split"] == split]
        chosen.sort(
            key=lambda record: (
                -len({class_id for class_id, *_ in record["boxes"]}),
                -len(record["boxes"]),
                record["stem"],
            )
        )
        for record in chosen[:2]:
            image = cv2.imread(str(record["image"]))
            annotated = draw_boxes(image, [(class_id, x, y, w, h) for class_id, x, y, w, h in record["boxes"]], False)
            name = f"{split}_{record['stem']}.jpg"
            cv2.imwrite(str(OUT / "examples" / name), annotated)
            resized, xyxy, _ = letterbox_image(image, record["boxes"])
            boxed = [
                (record["boxes"][index][0], *xyxy[index].tolist())
                for index in range(len(record["boxes"]))
            ]
            letterboxed = draw_boxes(resized, boxed, True)
            cv2.imwrite(str(OUT / "letterbox_416" / name), letterboxed)
            saved.append(name)
    return saved


def save_distribution_plot(counts: dict) -> None:
    classes = [TARGET_NAMES[index] for index in range(3)]
    splits = list(SPLIT_DIRS)
    positions = np.arange(len(classes))
    width = 0.25
    figure, axis = plt.subplots(figsize=(8, 4.8))
    for index, split in enumerate(splits):
        values = [counts[split]["boxes"][name] for name in classes]
        bars = axis.bar(positions + (index - 1) * width, values, width, label=split)
        for bar, value in zip(bars, values):
            axis.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), str(value), ha="center", va="bottom", fontsize=8)
    axis.set_xticks(positions)
    axis.set_xticklabels(classes)
    axis.set_ylabel("Nombre de boîtes")
    axis.set_title("Distribution des classes")
    axis.legend()
    figure.tight_layout()
    figure.savefig(OUT / "class_distribution.png", dpi=120)
    plt.close(figure)


def correspondence_issues(records: list[dict]) -> list[str]:
    issues = []
    for split in SPLIT_DIRS:
        image_stems = {path.stem for path in (DATA / "images" / split).iterdir() if path.is_file()}
        label_stems = {path.stem for path in (DATA / "labels" / split).iterdir() if path.suffix == ".txt"}
        if image_stems != label_stems:
            issues.append(
                f"{split}: images sans label {sorted(image_stems - label_stems)[:5]}, "
                f"labels sans image {sorted(label_stems - image_stems)[:5]}"
            )
    hashes: dict[str, list[str]] = defaultdict(list)
    for record in records:
        hashes[record["sha256"]].append(f"{record['split']}/{record['stem']}")
    for digest, locations in hashes.items():
        if len(locations) > 1:
            issues.append(f"doublon restant {digest[:12]} : {locations}")
    return issues


def write_summary(payload: dict) -> None:
    (OUT / "summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    counts = payload["splits"]
    lines = [
        "Récapitulatif du dataset PPE",
        "",
        f"Source : {SOURCE_URL}",
        f"Miroir : {MIRROR_URL}",
        f"Licence : {LICENSE}",
        f"Images conservées : {payload['images_total']}",
        f"Sous-échantillonnage : non ({payload['images_total']} images, taille déjà adaptée)",
        "",
        "Split        Images   person   helmet   vest   images sans boîte cible",
    ]
    for split in SPLIT_DIRS:
        item = counts[split]
        lines.append(
            f"{split:<12} {item['images']:<8} {item['boxes']['person']:<8} "
            f"{item['boxes']['helmet']:<8} {item['boxes']['vest']:<8} {item['images_without_target_box']}"
        )
    lines.extend(
        [
            "",
            "Boîtes source (avant filtre) : " + json.dumps(payload["source_boxes"], ensure_ascii=False),
            "Boîtes retirées : " + json.dumps(payload["dropped_class_boxes"], ensure_ascii=False),
            f"Boîtes rejetées : {payload['rejected_boxes']}",
            f"Boîtes rognées aux bords : {payload['clipped_boxes']}",
            f"Labels source manquants : {payload['missing_labels']}",
            f"Lignes mal formées : {payload['malformed_lines']}",
            f"Doublons retirés : {payload['duplicates_removed']}",
            f"Correspondance images/labels : {payload['correspondence']}",
            f"Tailles d'images : {payload['image_sizes']}",
            f"Letterbox {IMGSZ} : {json.dumps(payload['letterbox'], ensure_ascii=False)}",
            "",
            payload["roboflow_note"],
        ]
    )
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def roboflow_note() -> str:
    path = RAW / "README.roboflow.txt"
    if not path.is_file():
        return "Note d'export Roboflow absente."
    interesting = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip().startswith("*") or "includes" in line
    ]
    return "Export Roboflow : " + " | ".join(interesting)


def main() -> None:
    ensure_raw()
    source_names = load_source_names()
    records, stats = collect_records(source_names)
    records, removed = drop_duplicates(records)
    reset_output_dirs()
    write_dataset(records)
    write_data_yaml()
    counts = count_prepared(records)
    issues = correspondence_issues(records)
    letterbox = check_letterbox(records)
    examples = save_examples(records)
    save_distribution_plot(counts)
    sizes: dict[str, int] = defaultdict(int)
    for record in records:
        sizes[f"{record['width']}x{record['height']}"] += 1
    payload = {
        "source_url": SOURCE_URL,
        "mirror_url": MIRROR_URL,
        "license": LICENSE,
        "source_classes": source_names,
        "target_classes": {str(index): name for index, name in TARGET_NAMES.items()},
        "images_total": len(records),
        "subsampling": False,
        "splits": counts,
        "source_boxes": stats["source_boxes"],
        "dropped_class_boxes": stats["dropped_class_boxes"],
        "rejected_boxes": stats["rejected_boxes"],
        "clipped_boxes": stats["clipped_boxes"],
        "missing_labels": stats["missing_labels"],
        "malformed_lines": stats["malformed_lines"],
        "unreadable_images": stats["unreadable_images"],
        "duplicates_removed": [
            {"split": item["split"], "stem": item["stem"], "sha256": item["sha256"]} for item in removed
        ],
        "correspondence": "ok" if not issues else issues,
        "image_sizes": dict(sizes),
        "letterbox": letterbox,
        "examples": examples,
        "roboflow_note": roboflow_note(),
    }
    write_summary(payload)
    print(json.dumps({key: payload[key] for key in ("images_total", "splits", "source_boxes", "dropped_class_boxes", "letterbox", "correspondence", "image_sizes")}, indent=2, ensure_ascii=False))
    if stats["unreadable_images"] or issues or letterbox["unreadable"]:
        raise SystemExit(1)
    if letterbox["output_shapes"] != [[IMGSZ, IMGSZ, 3]]:
        raise SystemExit(f"Taille letterbox inattendue : {letterbox['output_shapes']}")
    if letterbox["max_abs_error_px"] > 1.5:
        raise SystemExit(f"Erreur letterbox trop grande : {letterbox['max_abs_error_px']}")


if __name__ == "__main__":
    main()
