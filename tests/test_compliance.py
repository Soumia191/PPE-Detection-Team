"""Règles géométriques de conformité, sans charger le modèle."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from compliance import STATUS_COMPLIANT, STATUS_SUSPECTED, STATUS_UNKNOWN, assess
from inference import Detection


def box(class_name: str, xyxy: tuple[float, float, float, float], confidence: float = 0.9) -> Detection:
    class_id = {"person": 0, "helmet": 1, "vest": 2}[class_name]
    return Detection(class_id, class_name, confidence, xyxy)


class ComplianceTests(unittest.TestCase):
    def test_helmet_and_vest_on_the_body_are_compliant(self):
        person = box("person", (10, 10, 110, 210))
        helmet = box("helmet", (40, 16, 80, 50))
        vest = box("vest", (30, 90, 90, 150))
        report = assess([person, helmet, vest], 400, 400)
        self.assertEqual(report.persons[0].status, STATUS_COMPLIANT)
        self.assertEqual(report.persons[0].helmet_index, 1)
        self.assertEqual(report.persons[0].vest_index, 2)

    def test_helmet_held_low_is_not_worn(self):
        person = box("person", (10, 10, 110, 210))
        helmet = box("helmet", (40, 150, 80, 190))
        vest = box("vest", (30, 90, 90, 150))
        report = assess([person, helmet, vest], 400, 400)
        self.assertEqual(report.persons[0].status, STATUS_SUSPECTED)
        self.assertIsNone(report.persons[0].helmet_index)
        self.assertEqual(report.persons[0].vest_index, 2)
        self.assertNotIn(1, report.assigned_equipment)

    def test_same_helmet_is_not_given_to_two_people(self):
        first = box("person", (0, 0, 100, 220))
        second = box("person", (130, 0, 230, 220))
        helmet = box("helmet", (30, 10, 70, 40))
        report = assess([first, second, helmet], 400, 400)
        assigned = [person.helmet_index for person in report.persons]
        self.assertEqual(assigned.count(2), 1)
        self.assertEqual(len(report.assigned_equipment), 1)

    def test_overlapping_candidates_stay_undetermined(self):
        first = box("person", (40, 40, 180, 300))
        second = box("person", (70, 40, 210, 300))
        helmet = box("helmet", (100, 50, 140, 90))
        vest_first = box("vest", (55, 140, 80, 200))
        vest_second = box("vest", (170, 140, 195, 200))
        report = assess([first, second, helmet, vest_first, vest_second], 400, 400)
        self.assertTrue(all(person.status == STATUS_UNKNOWN for person in report.persons))
        self.assertIn(2, report.ambiguous_equipment)
        self.assertTrue(all(person.helmet_index is None for person in report.persons))

    def test_no_person_produces_no_compliance_decision(self):
        helmet = box("helmet", (40, 16, 80, 50))
        vest = box("vest", (30, 90, 90, 150))
        report = assess([helmet, vest], 400, 400)
        self.assertEqual(report.persons, [])
        self.assertEqual(report.assigned_equipment, set())

    def test_visible_person_without_helmet_is_suspected(self):
        person = box("person", (10, 10, 110, 210))
        vest = box("vest", (30, 90, 90, 150))
        report = assess([person, vest], 400, 400)
        self.assertEqual(report.persons[0].status, STATUS_SUSPECTED)
        self.assertEqual(report.persons[0].helmet, "non détecté, zone visible")
        self.assertEqual(report.persons[0].vest, "associé")

    def test_visible_person_without_vest_is_suspected(self):
        person = box("person", (10, 10, 110, 210))
        helmet = box("helmet", (40, 16, 80, 50))
        report = assess([person, helmet], 400, 400)
        self.assertEqual(report.persons[0].status, STATUS_SUSPECTED)
        self.assertEqual(report.persons[0].helmet, "associé")
        self.assertEqual(report.persons[0].vest, "non détecté, zone visible")

    def test_partially_visible_person_is_undetermined(self):
        person = box("person", (0, 0, 100, 220))
        report = assess([person], 400, 400)
        self.assertEqual(report.persons[0].status, STATUS_UNKNOWN)
        self.assertEqual(report.persons[0].helmet, "visibilité insuffisante")
        self.assertEqual(report.persons[0].vest, "visibilité insuffisante")

    def test_ambiguous_association_is_undetermined(self):
        first = box("person", (40, 40, 180, 300))
        second = box("person", (70, 40, 210, 300))
        helmet = box("helmet", (100, 50, 140, 90))
        vest_first = box("vest", (55, 140, 80, 200))
        vest_second = box("vest", (170, 140, 195, 200))
        report = assess([first, second, helmet, vest_first, vest_second], 400, 400)
        self.assertTrue(all(person.status == STATUS_UNKNOWN for person in report.persons))
        self.assertTrue(all(person.helmet == "association ambiguë" for person in report.persons))
        self.assertIn(2, report.ambiguous_equipment)


if __name__ == "__main__":
    unittest.main()
