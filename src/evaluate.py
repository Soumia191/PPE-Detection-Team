"""Évalue models/best.pt sur les 90 images de test, puis chronomètre l'inférence CPU.

Le split test ne sert pas à choisir les hyperparamètres : ils sont fixés dans
src/train.py. Les graphiques d'entraînement restent ceux produits pendant le
fine-tuning.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DATA_YAML = ROOT / "data" / "data.yaml"
WEIGHTS = ROOT / "models" / "best.pt"
TRAIN_DIR = ROOT / "outputs" / "training" / "ppe_yolov8n"
OUT = ROOT / "outputs" / "evaluation"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def test_images() -> list[Path]:
    folder = ROOT / "data" / "images" / "test"
    paths = sorted(path for path in folder.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)
    if len(paths) != 90:
        raise RuntimeError(f"Le split test contient {len(paths)} images, 90 attendues.")
    return paths


def per_class(metrics) -> list[dict]:
    summary = metrics.summary()
    rows = []
    for row in summary:
        if row.get("Class") == "all":
            continue
        rows.append(
            {
                "class": row.get("Class"),
                "images": row.get("Images"),
                "instances": row.get("Instances"),
                "precision": row.get("Box-P"),
                "recall": row.get("Box-R"),
                "map50": row.get("mAP50"),
                "map50_95": row.get("mAP50-95"),
            }
        )
    return rows


def time_cpu(model: YOLO, paths: list[Path]) -> dict:
    model.predict(source=str(paths[0]), imgsz=416, device="cpu", verbose=False)
    durations = []
    for path in paths:
        started = time.perf_counter()
        model.predict(source=str(path), imgsz=416, device="cpu", verbose=False)
        durations.append(time.perf_counter() - started)
    array = np.array(durations)
    return {
        "device": "cpu",
        "imgsz": 416,
        "images": len(paths),
        "warmup_excluded": True,
        "total_s": float(array.sum()),
        "mean_s": float(array.mean()),
        "median_s": float(np.median(array)),
        "min_s": float(array.min()),
        "max_s": float(array.max()),
    }


def main() -> None:
    if not WEIGHTS.is_file():
        raise FileNotFoundError(WEIGHTS)
    paths = test_images()
    OUT.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(WEIGHTS))
    metrics = model.val(
        data=str(DATA_YAML),
        split="test",
        imgsz=416,
        batch=16,
        device="cpu",
        workers=0,
        plots=True,
        project=str(OUT),
        name="test",
        exist_ok=True,
    )
    test_dir = OUT / "test"
    for name in ("results.png", "results.csv"):
        source = TRAIN_DIR / name
        if source.is_file():
            shutil.copy2(source, test_dir / name)
    timing = time_cpu(model, paths)
    examples = paths[:6]
    model.predict(
        source=[str(path) for path in examples],
        imgsz=416,
        device="cpu",
        save=True,
        project=str(OUT),
        name="predictions",
        exist_ok=True,
    )
    overall = {
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "map50": float(metrics.box.map50),
        "map50_95": float(metrics.box.map),
        "fitness": float(metrics.fitness),
    }
    report = {
        "weights": str(WEIGHTS),
        "split": "test",
        "images": len(paths),
        "imgsz": 416,
        "device_metrics": "cpu",
        "overall": overall,
        "per_class": per_class(metrics),
        "results_dict": {key: float(value) for key, value in metrics.results_dict.items()},
        "cpu_inference": timing,
        "curves": {
            "training_results": str(test_dir / "results.png"),
            "confusion_matrix": str(test_dir / "confusion_matrix.png"),
            "predictions": str(OUT / "predictions"),
        },
    }
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
