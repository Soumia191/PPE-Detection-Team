"""Associe casques et gilets aux personnes par la géométrie des boîtes.

Règle, volontairement simple :

- La zone de tête est les 30 % supérieurs de la boîte de la personne.
- La zone de torse va de 30 % à 75 % de la hauteur, avec une marge
  horizontale de 10 %.
- Un casque n'est porté que si son centre tombe dans la zone de tête.
  Un casque tenu plus bas, typiquement à la main, n'est pas retenu.
- Un gilet n'est porté que si son centre tombe dans la zone de torse.
- Chaque casque et chaque gilet est attribué à au plus une personne.
  L'attribution est gloutonne, par ordre d'intersection avec la zone.
- Si deux personnes obtiennent des scores proches pour le même équipement
  (le second vaut au moins 75 % du premier), l'association est ambiguë.

Statuts :

- CONFORME : un casque et un gilet sont associés.
- NON CONFORME — SUSPECTÉ : au moins un équipement manque alors que sa zone
  paraît assez visible.
- INDÉTERMINÉ : personne coupée par le bord, trop petite, ou association
  ambiguë, sans manquement sur une zone clairement visible.

L'absence de détection ne prouve pas l'absence de l'équipement. Le modèle
peut manquer un casque ou un gilet présent. Le statut suspecté n'est donc
pas une preuve de non-port.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from inference import Detection

HEAD_FRACTION = 0.30
TORSO_TOP = 0.30
TORSO_BOTTOM = 0.75
TORSO_INSET = 0.10
MIN_HEIGHT_RATIO = 0.12
BORDER_PX = 2
AMBIGUITY_RATIO = 0.75

STATUS_COMPLIANT = "CONFORME"
STATUS_SUSPECTED = "NON CONFORME — SUSPECTÉ"
STATUS_UNKNOWN = "INDÉTERMINÉ"

ASSOCIATED = "associé"
MISSING_VISIBLE = "non détecté, zone visible"
NOT_VISIBLE = "visibilité insuffisante"
AMBIGUOUS = "association ambiguë"

STATUS_COLORS = {
    STATUS_COMPLIANT: (128, 222, 74),
    STATUS_SUSPECTED: (129, 113, 251),
    STATUS_UNKNOWN: (36, 191, 251),
}


@dataclass(frozen=True)
class PersonCompliance:
    person_index: int
    xyxy: tuple[float, float, float, float]
    status: str
    helmet: str
    vest: str
    helmet_index: int | None
    vest_index: int | None
    reason: str


@dataclass(frozen=True)
class ComplianceReport:
    persons: list[PersonCompliance]
    assigned_equipment: set[int]
    ambiguous_equipment: set[int]

    @property
    def counts(self) -> dict[str, int]:
        counts = {STATUS_COMPLIANT: 0, STATUS_SUSPECTED: 0, STATUS_UNKNOWN: 0}
        for person in self.persons:
            counts[person.status] += 1
        return counts


def assess(
    detections: list[Detection],
    image_width: int,
    image_height: int,
) -> ComplianceReport:
    people = [(index, detection) for index, detection in enumerate(detections) if detection.class_name == "person"]
    equipment = {
        "helmet": [(index, detection) for index, detection in enumerate(detections) if detection.class_name == "helmet"],
        "vest": [(index, detection) for index, detection in enumerate(detections) if detection.class_name == "vest"],
    }
    zones = {index: _zones(detection.xyxy) for index, detection in people}
    candidates = []
    for kind, items in equipment.items():
        zone_name = "head" if kind == "helmet" else "torso"
        for equipment_index, detection in items:
            for person_index, _person in people:
                zone = zones[person_index][zone_name]
                if zone is None or not _contains(zone, detection.center):
                    continue
                score = _iou(detection.xyxy, zone)
                if score > 0:
                    candidates.append((score, person_index, equipment_index, kind))

    ambiguous = _ambiguous_equipment(candidates)
    assignment = _assign(candidates, ambiguous)
    persons = []
    for person_index, detection in people:
        helmet_index = assignment.get((person_index, "helmet"))
        vest_index = assignment.get((person_index, "vest"))
        visible = _visibility(detection.xyxy, image_width, image_height, zones[person_index])
        helmet_state = _item_state(helmet_index, "helmet", person_index, ambiguous, candidates, visible["head"])
        vest_state = _item_state(vest_index, "vest", person_index, ambiguous, candidates, visible["torso"])
        status, reason = _status(helmet_state, vest_state)
        persons.append(
            PersonCompliance(
                person_index=person_index,
                xyxy=detection.xyxy,
                status=status,
                helmet=helmet_state,
                vest=vest_state,
                helmet_index=helmet_index,
                vest_index=vest_index,
                reason=reason,
            )
        )
    assigned = {index for index in assignment.values() if index is not None}
    return ComplianceReport(persons=persons, assigned_equipment=assigned, ambiguous_equipment=ambiguous)


HELMET_COLOR = (60, 146, 251)
VEST_COLOR = (250, 139, 167)
UNWORN_COLOR = (130, 138, 148)
HEAD_ZONE_COLOR = (36, 191, 251)
TORSO_ZONE_COLOR = (250, 139, 167)


@dataclass
class DrawOptions:
    """Options d'affichage uniquement — n'affecte pas assess()."""

    show_persons: bool = True
    show_helmets: bool = True
    show_vests: bool = True
    show_scores: bool = True
    show_zones: bool = False


@dataclass
class _LabelPlacement:
    x1: int
    y1: int
    x2: int
    y2: int


def draw_compliance(
    image_bgr: np.ndarray,
    detections: list[Detection],
    report: ComplianceReport,
    options: DrawOptions | None = None,
) -> np.ndarray:
    opts = options or DrawOptions()
    canvas = image_bgr.copy()
    linked = {person.person_index: person for person in report.persons}
    person_numbers = {person.person_index: number for number, person in enumerate(report.persons, start=1)}
    person_thickness = _scaled_thickness(canvas, base=4)
    equipment_thickness = _scaled_thickness(canvas, base=3)
    scale = _text_scale(canvas)
    label_slots: list[_LabelPlacement] = []

    if opts.show_zones:
        _draw_zones(canvas, report.persons)

    for index, detection in enumerate(detections):
        if detection.class_name == "person" and not opts.show_persons:
            continue
        if detection.class_name == "helmet" and not opts.show_helmets:
            continue
        if detection.class_name == "vest" and not opts.show_vests:
            continue

        person = linked.get(index)
        x1, y1, x2, y2 = (int(round(value)) for value in detection.xyxy)
        if person is not None:
            color = STATUS_COLORS[person.status]
            short = person.status.split("—")[0].strip()
            number = person_numbers[index]
            label = f"P{number:02d} · {short}"
            if opts.show_scores:
                label = f"{label} · {detection.confidence:.0%}"
            thickness = person_thickness
        elif detection.class_name in {"helmet", "vest"} and index not in report.assigned_equipment:
            color = UNWORN_COLOR
            label = f"{detection.class_name} (non associé)"
            if opts.show_scores:
                label = f"{label} · {detection.confidence:.0%}"
            thickness = equipment_thickness
        elif detection.class_name == "helmet":
            color = HELMET_COLOR
            label = "helmet"
            if opts.show_scores:
                label = f"{label} · {detection.confidence:.0%}"
            thickness = equipment_thickness
        elif detection.class_name == "vest":
            color = VEST_COLOR
            label = "vest"
            if opts.show_scores:
                label = f"{label} · {detection.confidence:.0%}"
            thickness = equipment_thickness
        else:
            color = (220, 225, 235)
            label = detection.class_name
            if opts.show_scores:
                label = f"{label} · {detection.confidence:.0%}"
            thickness = equipment_thickness
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
        _put_label(canvas, label, (x1, y1, x2, y2), color, scale, label_slots)
    return canvas


def _scaled_thickness(canvas: np.ndarray, base: int) -> int:
    reference = max(canvas.shape[:2])
    return max(2, int(round(base * reference / 900)))


def _text_scale(canvas: np.ndarray) -> float:
    reference = max(canvas.shape[:2])
    return max(0.5, min(1.05, reference / 1100))


def _draw_zones(canvas: np.ndarray, persons: list[PersonCompliance]) -> None:
    overlay = canvas.copy()
    for person in persons:
        zones = _zones(person.xyxy)
        head = zones["head"]
        if head is not None:
            _filled_zone(overlay, head, HEAD_ZONE_COLOR)
        torso = zones["torso"]
        if torso is not None:
            _filled_zone(overlay, torso, TORSO_ZONE_COLOR)
    cv2.addWeighted(overlay, 0.22, canvas, 0.78, 0, canvas)
    for person in persons:
        zones = _zones(person.xyxy)
        for zone, color in ((zones["head"], HEAD_ZONE_COLOR), (zones["torso"], TORSO_ZONE_COLOR)):
            if zone is None:
                continue
            x1, y1, x2, y2 = (int(round(value)) for value in zone)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 1)


def _filled_zone(overlay: np.ndarray, zone: tuple[float, float, float, float], color: tuple[int, int, int]) -> None:
    x1, y1, x2, y2 = (int(round(value)) for value in zone)
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)


def _put_label(
    canvas: np.ndarray,
    text: str,
    box: tuple[int, int, int, int],
    color: tuple[int, int, int],
    scale: float,
    label_slots: list[_LabelPlacement],
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = max(1, int(round(scale * 3.5)))
    (text_width, text_height), baseline = cv2.getTextSize(text, font, scale, thickness)
    pad = 6
    x1, y1, x2, y2 = box
    height, width = canvas.shape[:2]
    label_h = text_height + baseline + pad * 2
    label_w = text_width + pad * 2

    preferred_top = y1 - label_h - 4
    if preferred_top >= 4:
        top = preferred_top
    elif y2 + label_h + 4 <= height:
        top = y2 + 4
    else:
        top = max(4, min(y1, height - label_h - 4))
    left = max(4, min(x1, width - label_w - 4))

    for attempt in range(6):
        rect = _LabelPlacement(left, top, left + label_w, top + label_h)
        if not _overlaps_label(rect, label_slots):
            break
        top += label_h + 2
        if top + label_h > height - 4:
            top = max(4, y1 - label_h - 4 - attempt * 4)
        left = min(left + 12, width - label_w - 4)

    bottom = top + label_h
    cv2.rectangle(canvas, (left, top), (left + label_w, bottom), color, -1)
    cv2.putText(
        canvas,
        text,
        (left + pad, bottom - baseline - pad // 2),
        font,
        scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )
    label_slots.append(_LabelPlacement(left, top, left + label_w, bottom))


def _overlaps_label(candidate: _LabelPlacement, occupied: list[_LabelPlacement]) -> bool:
    for slot in occupied:
        if candidate.x1 < slot.x2 and candidate.x2 > slot.x1 and candidate.y1 < slot.y2 and candidate.y2 > slot.y1:
            return True
    return False


def _zones(xyxy: tuple[float, float, float, float]) -> dict[str, tuple[float, float, float, float] | None]:
    x1, y1, x2, y2 = xyxy
    width, height = x2 - x1, y2 - y1
    head = (x1, y1, x2, y1 + HEAD_FRACTION * height)
    torso_x1 = x1 + TORSO_INSET * width
    torso_x2 = x2 - TORSO_INSET * width
    torso = (torso_x1, y1 + TORSO_TOP * height, torso_x2, y1 + TORSO_BOTTOM * height)
    if torso_x2 <= torso_x1 or torso[3] <= torso[1]:
        torso = None
    return {"head": head, "torso": torso}


def _visibility(xyxy, width: int, height: int, zones: dict) -> dict[str, bool]:
    x1, y1, x2, y2 = xyxy
    person_height = y2 - y1
    horizontal_clip = x1 <= BORDER_PX or x2 >= width - 1 - BORDER_PX
    top_clip = y1 <= BORDER_PX
    bottom_clip = y2 >= height - 1 - BORDER_PX
    large_enough = person_height >= MIN_HEIGHT_RATIO * height
    head_visible = zones["head"] is not None and large_enough and not horizontal_clip and not top_clip
    torso_visible = zones["torso"] is not None and large_enough and not horizontal_clip and not bottom_clip
    return {"head": head_visible, "torso": torso_visible}


def _item_state(assigned_index, kind, person_index, ambiguous, candidates, zone_visible: bool) -> str:
    if assigned_index is not None:
        return ASSOCIATED
    if any(item[2] in ambiguous and item[1] == person_index and item[3] == kind for item in candidates):
        return AMBIGUOUS
    if zone_visible:
        return MISSING_VISIBLE
    return NOT_VISIBLE


def _status(helmet_state: str, vest_state: str) -> tuple[str, str]:
    if helmet_state == ASSOCIATED and vest_state == ASSOCIATED:
        return STATUS_COMPLIANT, "Casque dans la zone de tête et gilet dans la zone de torse."
    if MISSING_VISIBLE in {helmet_state, vest_state}:
        missing = []
        if helmet_state == MISSING_VISIBLE:
            missing.append("casque")
        if vest_state == MISSING_VISIBLE:
            missing.append("gilet")
        return (
            STATUS_SUSPECTED,
            "Non détecté alors que la zone semble visible : " + ", ".join(missing) + ". Ce n'est pas une preuve.",
        )
    return (
        STATUS_UNKNOWN,
        "Visibilité insuffisante, personne partielle ou association ambiguë. "
        "L'absence de détection ne prouve pas l'absence de l'équipement.",
    )


def _ambiguous_equipment(candidates: list[tuple]) -> set[int]:
    grouped: dict[int, list[float]] = {}
    for score, _person, equipment_index, _kind in candidates:
        grouped.setdefault(equipment_index, []).append(score)
    ambiguous = set()
    for equipment_index, scores in grouped.items():
        ordered = sorted(scores, reverse=True)
        if len(ordered) >= 2 and ordered[1] >= AMBIGUITY_RATIO * ordered[0]:
            ambiguous.add(equipment_index)
    return ambiguous


def _assign(candidates: list[tuple], ambiguous: set[int]) -> dict[tuple[int, str], int]:
    assignment: dict[tuple[int, str], int] = {}
    used_equipment = set(ambiguous)
    used_slots = set()
    for score, person_index, equipment_index, kind in sorted(candidates, reverse=True):
        if equipment_index in used_equipment or (person_index, kind) in used_slots:
            continue
        assignment[(person_index, kind)] = equipment_index
        used_equipment.add(equipment_index)
        used_slots.add((person_index, kind))
        del score
    return assignment


def _contains(zone: tuple[float, float, float, float], point: tuple[float, float]) -> bool:
    x, y = point
    x1, y1, x2, y2 = zone
    return x1 <= x <= x2 and y1 <= y <= y2


def _iou(first: tuple[float, float, float, float], second: tuple[float, float, float, float]) -> float:
    x1 = max(first[0], second[0])
    y1 = max(first[1], second[1])
    x2 = min(first[2], second[2])
    y2 = min(first[3], second[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if intersection == 0:
        return 0.0
    area_first = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    area_second = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = area_first + area_second - intersection
    return intersection / union if union > 0 else 0.0
