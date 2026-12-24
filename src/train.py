"""Fine-tune YOLOv8n sur les trois classes PPE.

La configuration demandée est volontairement courte : 20 epochs, image 416,
patience 5, batch 16 sur MPS. Un passage avant/arrière est exécuté avant
l'entraînement complet. En cas de mémoire insuffisante, le batch passe à 8.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import torch
from ultralytics import YOLO
from ultralytics.data.utils import check_det_dataset

ROOT = Path(__file__).resolve().parents[1]
DATA_YAML = ROOT / "data" / "data.yaml"
PROJECT = ROOT / "outputs" / "training"
RUN_NAME = "ppe_yolov8n"
EXPECTED_IMAGES = {"train": 997, "val": 119, "test": 90}


def verify_dataset() -> dict:
    resolved = check_det_dataset(str(DATA_YAML), autodownload=False)
    print("Dataset résolu par Ultralytics :")
    for split in ("train", "val", "test"):
        folder = Path(resolved[split])
        images = [path for path in folder.iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        print(f"  {split}: {folder} ({len(images)} images)")
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        if len(images) != EXPECTED_IMAGES[split]:
            raise RuntimeError(f"{split}: {len(images)} images, {EXPECTED_IMAGES[split]} attendues")
    names = resolved["names"]
    ordered = [names[index] for index in range(len(names))]
    if ordered != ["person", "helmet", "vest"]:
        raise RuntimeError(f"Classes inattendues : {ordered}")
    return resolved


def mps_smoke(batch: int) -> None:
    """Un passage avant et arrière du réseau YOLOv8n sur MPS."""
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS n'est pas disponible sur cette machine.")
    yolo = YOLO(str(ROOT / "yolov8n.pt"))
    network = yolo.model
    network.requires_grad_(True)
    network.train()
    network.to("mps")
    images = torch.rand(batch, 3, 416, 416, device="mps")
    predictions = network.predict(images)
    if isinstance(predictions, dict) and "one2many" in predictions:
        boxes = predictions["one2many"]["boxes"]
    elif isinstance(predictions, dict):
        boxes = predictions["boxes"]
    else:
        boxes = predictions[0]
    boxes.float().sum().backward()
    torch.mps.synchronize()
    print(f"Test MPS réussi : batch={batch}, sortie={tuple(boxes.shape)}")
    network.zero_grad(set_to_none=True)
    network.to("cpu")
    torch.mps.empty_cache()


def choose_batch() -> int:
    try:
        mps_smoke(16)
        return 16
    except RuntimeError as error:
        message = str(error).lower()
        memory_error = "memory" in message or "mps" in message and "alloc" in message
        if not memory_error:
            raise
        print("Mémoire MPS insuffisante avec batch=16.")
        print(error)
        print("Nouvel essai avec batch=8.")
        mps_smoke(8)
        return 8


def read_training_table(save_dir: Path) -> dict:
    csv_path = save_dir / "results.csv"
    lines = csv_path.read_text(encoding="utf-8").strip().splitlines()
    headers = [item.strip() for item in lines[0].split(",")]
    rows = []
    for line in lines[1:]:
        values = [item.strip() for item in line.split(",")]
        rows.append({key: float(value) for key, value in zip(headers, values)})
    map_key = "metrics/mAP50-95(B)"
    map50_key = "metrics/mAP50(B)"
    best = max(rows, key=lambda row: row[map_key])
    return {
        "epochs_completed": len(rows),
        "best_epoch": int(best["epoch"]),
        "best_fitness_mAP50": best[map50_key],
        "best_fitness_mAP50_95": best[map_key],
        "last_epoch_metrics": rows[-1],
    }


def main() -> None:
    verify_dataset()
    if not (ROOT / "yolov8n.pt").is_file():
        YOLO("yolov8n.pt")
    batch = choose_batch()
    model = YOLO(str(ROOT / "yolov8n.pt"))
    started = time.perf_counter()
    model.train(
        data=str(DATA_YAML),
        imgsz=416,
        epochs=20,
        batch=batch,
        device="mps",
        patience=5,
        workers=0,
        seed=42,
        plots=True,
        project=str(PROJECT),
        name=RUN_NAME,
        exist_ok=True,
    )
    elapsed = time.perf_counter() - started
    save_dir = Path(model.trainer.save_dir)
    best = save_dir / "weights" / "best.pt"
    if not best.is_file():
        raise FileNotFoundError(best)
    destination = ROOT / "models" / "best.pt"
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, destination)
    report = {
        "seconds": elapsed,
        "batch": batch,
        "device": "mps",
        "imgsz": 416,
        "epochs_requested": 20,
        "patience": 5,
        "workers": 0,
        "seed": 42,
        "save_dir": str(save_dir),
        "best_weights": str(destination),
        **read_training_table(save_dir),
    }
    (save_dir / "run_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
