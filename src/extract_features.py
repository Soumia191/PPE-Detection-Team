"""Extrait des cartes de caractéristiques du backbone YOLOv8n pré-entraîné.

Les couches sont celles du modèle Ultralytics. Aucun réseau séparé n'est créé.
Les poids officiels yolov8n.pt sont téléchargés dans la racine du projet s'ils
ne sont pas déjà présents.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "feature_extraction"
IMGSZ = 416
# Couches du backbone CSPDarknet de yolov8.yaml : P2, P3, P4 et SPPF (P5).
LAYER_INDEXES = (1, 4, 6, 9)


def choose_image() -> Path:
    """Choisit une image de validation qui contient les trois classes."""
    label_dir = ROOT / "data" / "labels" / "val"
    image_dir = ROOT / "data" / "images" / "val"
    for label_path in sorted(label_dir.glob("*.txt")):
        classes = set()
        for line in label_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                classes.add(int(line.split()[0]))
        if {0, 1, 2} <= classes:
            matches = list(image_dir.glob(label_path.stem + ".*"))
            if matches:
                return matches[0]
    raise FileNotFoundError("Aucune image de validation ne contient person, helmet et vest.")


def layer_rows(model) -> list[dict]:
    rows = []
    for index, module in enumerate(model.model):
        rows.append(
            {
                "index": index,
                "type": module.__class__.__name__,
                "from": module.f if isinstance(module.f, int) else list(module.f),
            }
        )
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    image_path = choose_image()
    yolo = YOLO("yolov8n.pt")
    network = yolo.model
    network.eval()
    rows = layer_rows(network)
    selected = [row for row in rows if row["index"] in LAYER_INDEXES]
    found = [row["index"] for row in selected]
    if found != list(LAYER_INDEXES):
        raise RuntimeError(f"Couches backbone introuvables : {rows}")

    bgr = cv2.imread(str(image_path))
    if bgr is None:
        raise RuntimeError(f"Image illisible : {image_path}")
    letterboxed = LetterBox(new_shape=(IMGSZ, IMGSZ), auto=False, scaleup=True, stride=32)(image=bgr)
    rgb = cv2.cvtColor(letterboxed, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float() / 255.0

    captured: dict[int, torch.Tensor] = {}

    def hook(index):
        def callback(_module, _inputs, output):
            if isinstance(output, torch.Tensor):
                captured[index] = output.detach().cpu()

        return callback

    handles = [network.model[index].register_forward_hook(hook(index)) for index in LAYER_INDEXES]
    with torch.no_grad():
        network.predict(tensor)
    for handle in handles:
        handle.remove()

    missing = [index for index in LAYER_INDEXES if index not in captured]
    if missing:
        raise RuntimeError(f"Aucune carte extraite pour les couches {missing}")

    figure, axes = plt.subplots(len(LAYER_INDEXES), 6, figsize=(16, 10))
    documented = []
    for row_index, layer_index in enumerate(LAYER_INDEXES):
        feature = captured[layer_index]
        layer = next(item for item in selected if item["index"] == layer_index)
        mean_map = feature[0].mean(dim=0).numpy()
        axes[row_index, 0].imshow(mean_map, cmap="viridis")
        axes[row_index, 0].set_title(
            f"{layer_index} {layer['type']}\nmoyenne {tuple(feature.shape)}",
            fontsize=8,
        )
        axes[row_index, 0].axis("off")
        channel_ids = list(range(min(5, feature.shape[1])))
        for column, channel in enumerate(channel_ids, start=1):
            axes[row_index, column].imshow(feature[0, channel].numpy(), cmap="magma")
            axes[row_index, column].set_title(f"canal {channel}", fontsize=8)
            axes[row_index, column].axis("off")
        for column in range(len(channel_ids) + 1, 6):
            axes[row_index, column].axis("off")
        documented.append(
            {
                "index": layer_index,
                "type": layer["type"],
                "role": "backbone",
                "tensor_shape_nchw": list(feature.shape),
                "channels_shown": channel_ids,
            }
        )

    figure.suptitle(
        f"Cartes du backbone YOLOv8n — {image_path.name} — letterbox {IMGSZ}×{IMGSZ}",
        fontsize=12,
    )
    figure.tight_layout()
    figure_path = OUT / "feature_maps.png"
    figure.savefig(figure_path, dpi=120)
    plt.close(figure)
    cv2.imwrite(str(OUT / "input_letterbox.jpg"), letterboxed)

    parameters = sum(parameter.numel() for parameter in network.parameters())
    summary = {
        "weights": str((ROOT / "yolov8n.pt").resolve()),
        "image": str(image_path.relative_to(ROOT)),
        "input_shape_nchw": list(tensor.shape),
        "device": "cpu",
        "parameters": parameters,
        "layers": rows,
        "extracted": documented,
        "figure": str(figure_path.relative_to(ROOT)),
        "note": (
            "Les cartes sont les activations des modules du backbone YOLOv8n. "
            "Le fine-tuning réutilise ce même réseau ; aucun extracteur externe n'est entraîné."
        ),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    lines = [
        "Feature extraction YOLOv8n",
        f"Poids : {summary['weights']}",
        f"Image : {summary['image']}",
        f"Entrée : {summary['input_shape_nchw']}",
        f"Paramètres : {parameters}",
        "",
        "Architecture (modules du modèle chargé) :",
    ]
    for row in rows:
        mark = "  <-- extraite" if row["index"] in LAYER_INDEXES else ""
        lines.append(f"{row['index']:2d}  {row['type']:<12} from={row['from']}{mark}")
    lines.append("")
    for item in documented:
        lines.append(f"Couche {item['index']} ({item['type']}) : {item['tensor_shape_nchw']}")
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
