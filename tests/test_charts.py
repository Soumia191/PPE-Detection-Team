"""Sérialisation Altair des graphiques PPE Vision (régression Altair 6)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from app import (
    build_class_comparison_chart,
    build_detection_bar_chart,
    build_donut_chart,
    build_overall_metrics_chart,
)
from compliance import STATUS_COMPLIANT, STATUS_SUSPECTED, STATUS_UNKNOWN, assess, draw_compliance
from inference import infer_image, load_model


class ChartSerializationTests(unittest.TestCase):
    def test_overall_metrics_chart_validates(self) -> None:
        build_overall_metrics_chart().to_dict(validate=True)

    def test_class_comparison_chart_validates(self) -> None:
        build_class_comparison_chart().to_dict(validate=True)

    def test_detection_bar_chart_validates(self) -> None:
        build_detection_bar_chart({"person": 3, "helmet": 2, "vest": 1}).to_dict(validate=True)

    def test_donut_chart_validates_with_persons(self) -> None:
        counts = {STATUS_COMPLIANT: 2, STATUS_SUSPECTED: 1, STATUS_UNKNOWN: 0}
        chart = build_donut_chart(counts, n_persons=3)
        assert chart is not None
        chart.to_dict(validate=True)

    def test_donut_chart_empty_when_no_person(self) -> None:
        counts = {STATUS_COMPLIANT: 0, STATUS_SUSPECTED: 0, STATUS_UNKNOWN: 0}
        self.assertIsNone(build_donut_chart(counts, n_persons=0))


class InferencePipelineSmokeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = load_model()

    def test_inference_and_overlay(self) -> None:
        image = np.zeros((640, 640, 3), dtype=np.uint8)
        image[:] = (48, 48, 48)
        result = infer_image(self.model, image, confidence=0.25)
        report = assess(result.detections, result.width, result.height)
        overlay = draw_compliance(image, result.detections, report)
        self.assertEqual(overlay.shape, image.shape)
        counts = report.counts
        class_counts = {"person": 0, "helmet": 0, "vest": 0}
        for detection in result.detections:
            if detection.class_name in class_counts:
                class_counts[detection.class_name] += 1
        build_detection_bar_chart(class_counts).to_dict(validate=True)
        n_persons = len(report.persons)
        donut = build_donut_chart(counts, n_persons)
        if n_persons > 0 and any(counts.values()):
            assert donut is not None
            donut.to_dict(validate=True)


if __name__ == "__main__":
    unittest.main()