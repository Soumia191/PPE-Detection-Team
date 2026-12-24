"""Inférence CPU du détecteur PPE déjà entraîné.

Le modèle models/best.pt n'est pas réentraîné. L'image est lue en JPG, JPEG
ou PNG, puis passée à Ultralytics avec imgsz=416.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "models" / "best.pt"
IMGSZ = 416
DEVICE = "cpu"
DEFAULT_CONFIDENCE = 0.25
ALLOWED_SUFFIXES = {".jpg", ".jpeg", ".png"}
CLASS_COLORS = {
    "person": (60, 160, 60),
    "helmet": (0, 165, 255),
    "vest": (220, 120, 40),
}


@dataclass(frozen=True)
class Detection:
    """Une boîte en pixels de l'image d'origine."""

    class_id: int
    class_name: str
    confidence: float
    xyxy: tuple[float, float, float, float]

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.xyxy
        return (x1 + x2) / 2, (y1 + y2) / 2


@dataclass(frozen=True)
class InferenceResult:
    detections: list[Detection]
    annotated_bgr: np.ndarray
    elapsed_s: float
    width: int
    height: int
    confidence_threshold: float


def load_model(weights: Path | None = None) -> YOLO:
    path = Path(weights or WEIGHTS)
    if not path.is_file():
        raise FileNotFoundError(f"Poids introuvables : {path}")
    return YOLO(str(path))


def load_image(path: Path) -> np.ndarray:
    if path.suffix.lower() not in ALLOWED_SUFFIXES:
        raise ValueError(f"Format non accepté ({path.suffix}). Utiliser JPG, JPEG ou PNG.")
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Image illisible : {path}")
    return image


def infer_image(
    model: YOLO,
    image_bgr: np.ndarray,
    confidence: float = DEFAULT_CONFIDENCE,
) -> InferenceResult:
    """Exécute une inférence CPU et mesure le temps du seul appel predict."""
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Image vide.")
    if not 0.0 < confidence <= 1.0:
        raise ValueError("Le seuil de confiance doit être dans l'intervalle (0, 1].")
    started = time.perf_counter()
    prediction = model.predict(
        source=image_bgr,
        imgsz=IMGSZ,
        conf=confidence,
        device=DEVICE,
        verbose=False,
    )[0]
    elapsed = time.perf_counter() - started
    detections = _read_detections(prediction)
    height, width = image_bgr.shape[:2]
    return InferenceResult(
        detections=detections,
        annotated_bgr=draw_detections(image_bgr, detections),
        elapsed_s=elapsed,
        width=width,
        height=height,
        confidence_threshold=confidence,
    )


def _read_detections(prediction) -> list[Detection]:
    boxes = prediction.boxes
    if boxes is None or len(boxes) == 0:
        return []
    names = prediction.names
    detections = []
    for box in boxes:
        class_id = int(box.cls.item())
        x1, y1, x2, y2 = (float(value) for value in box.xyxy[0].tolist())
        detections.append(
            Detection(
                class_id=class_id,
                class_name=str(names[class_id]),
                confidence=float(box.conf.item()),
                xyxy=(x1, y1, x2, y2),
            )
        )
    return detections


def draw_detections(image_bgr: np.ndarray, detections: list[Detection]) -> np.ndarray:
    canvas = image_bgr.copy()
    for detection in detections:
        x1, y1, x2, y2 = (int(round(value)) for value in detection.xyxy)
        color = CLASS_COLORS.get(detection.class_name, (255, 255, 255))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        label = f"{detection.class_name} {detection.confidence:.2f}"
        cv2.putText(
            canvas,
            label,
            (x1, max(16, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )
    return canvas
