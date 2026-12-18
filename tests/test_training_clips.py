"""Clip coverage, marker import, grouped validation, and label persistence."""

import os
from pathlib import Path
import tempfile
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
import pandas as pd
from PyQt6 import QtCore, QtTest, QtWidgets as W

from lobsort.clip_labeler import ClipLabeler
from lobsort.demo import demo_channels
from lobsort.engine import PipelineSession, default_settings
from lobsort.experimental_timeline import TimelineDialog
from lobsort.training_clips import clip_validation_groups, normalize_phases, plan_clips


class TrainingClipTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = W.QApplication.instance() or W.QApplication([])

    def test_every_phase_covered_even_when_short(self):
        phases = normalize_phases(
            [("RPCH", 63), ("Baseline", 10), ("Ramp", 60)], 10, 120
        )
        clips = plan_clips(10, 120, phases, count=2, duration=15)
        self.assertEqual([clip[2] for clip in clips], ["Baseline", "Ramp", "RPCH"])
        self.assertEqual(clips[1], (60, 63, "Ramp"))
        self.assertEqual(plan_clips(4, 9, [], 8, 15), [(4, 9, "Recording")])
        with self.assertRaisesRegex(ValueError, "one phase per onset"):
            normalize_phases([("Ramp", 60), ("RPCH", 60)], 10, 120)

    def test_overlapping_clips_and_legacy_examples_share_groups(self):
        frame = pd.DataFrame(
            dict(
                time_seconds=[3, 18, 8, 28, 33],
                clip_start=[0, 10, np.nan, 20, 30],
                clip_stop=[15, 20, np.nan, 30, 45],
            )
        )
        groups = clip_validation_groups(frame, 30)
        np.testing.assert_array_equal(groups, [0, 0, 0, 1, 2])
        self.assertIsNone(clip_validation_groups(frame[["time_seconds"]], 30))

    def test_marker_picker_imports_selected_segment_only(self):
        marker = dict(
            segment=0, channel="TextMark", time_seconds=5.25, label="RPCH\x00"
        )
        other = dict(marker, segment=1, label="Wrong segment")
        dialog = TimelineDialog([], [marker, other], 0, 0, 15)

        def select_marker():
            picker = W.QApplication.activeModalWidget()
            items = picker.findChild(W.QListWidget)
            items.item(0).setSelected(True)
            picker.accept()

        QtCore.QTimer.singleShot(0, select_marker)
        dialog.choose_markers()
        dialog.save()
        self.assertEqual(dialog.phases, [{"name": "RPCH", "onset": 5.25}])

    def test_batch_label_clear_undo_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            settings = default_settings()
            settings.update(threshold_factor=4.0, label_targets={"PD": 20, "Noise": 20})
            session = PipelineSession(
                demo_channels(30), settings, Path(directory), lambda _: None
            ).prepare()
            phases = [{"name": "Baseline", "onset": 0}, {"name": "Ramp", "onset": 15}]
            window = ClipLabeler(session, phases)
            positions = window.visible[:2]
            indices = window.indices[positions]
            window.show()
            self.app.processEvents()
            plot = window.plot
            xs = window.candidate_times[positions]
            ys = window.signal[indices]
            left = (
                (xs[0] + window.candidate_times[positions[0] - 1]) / 2
                if positions[0]
                else xs[0] - 0.01
            )
            right = (xs[1] + window.candidate_times[positions[1] + 1]) / 2
            bottom, top = min(ys) - 10, max(ys) + 10
            plot.setXRange(left - 0.1, right + 0.1, padding=0)
            plot.setYRange(bottom - 10, top + 10, padding=0)
            self.app.processEvents()

            def pixel(x, y):
                return plot.mapFromScene(
                    window.view.mapViewToScene(QtCore.QPointF(x, y))
                )

            button = QtCore.Qt.MouseButton.LeftButton
            QtTest.QTest.mouseClick(plot.viewport(), button, pos=pixel(xs[0], ys[0]))
            self.assertEqual(list(window.labels.index), [indices[0]])
            window.undo()
            window.mode.setCurrentText("Lasso")
            start = pixel(left, bottom)
            QtTest.QTest.mousePress(plot.viewport(), button, pos=start)
            for x, y in [(left, top), (right, top), (right, bottom), (left, bottom)]:
                QtTest.QTest.mouseMove(plot.viewport(), pixel(x, y), delay=10)
            QtTest.QTest.mouseRelease(plot.viewport(), button, pos=start)
            written = pd.read_csv(window.path)
            np.testing.assert_array_equal(written.sample_index, indices)
            self.assertEqual(written.manual_label.tolist(), ["PD", "PD"])
            self.assertEqual(
                written.experimental_phase.tolist(), ["Baseline", "Baseline"]
            )
            window.label_picker.setCurrentText("Clear label")
            window.assign(positions[:1])
            self.assertEqual(len(pd.read_csv(window.path)), 1)
            window.undo()
            self.assertEqual(len(pd.read_csv(window.path)), 2)
            window.finish_clip()
            window.close()
            reopened = ClipLabeler(session, phases)
            self.assertEqual(reopened.clip_picker.currentIndex(), 1)
            self.assertEqual(len(reopened.labels), 2)
            reopened.close()

    def test_both_classifiers_use_whole_clip_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            settings = default_settings()
            settings.update(
                threshold_factor=4.0,
                label_targets={"PD": 20, "Noise": 20},
                context_training_speed="custom",
                number_of_trees=10,
                number_of_waveform_pcs=2,
            )
            log = []
            session = PipelineSession(
                demo_channels(35), settings, directory, log.append
            ).prepare()
            times = session.ns["candidate_times"]
            frame = pd.DataFrame(
                dict(
                    sample_index=session.ns["candidate_indices"],
                    time_seconds=times,
                    manual_label=np.where(
                        np.arange(len(times)) % 2 == 0, "PD", "Noise"
                    ),
                    clip_start=np.floor(times / 10) * 10,
                    clip_stop=np.floor(times / 10) * 10 + 10,
                )
            )
            frame.to_csv(session.ns["training_labels_path"], index=False)
            for kind in ("context", "waveform"):
                with self.subTest(kind=kind):
                    log.clear()
                    table = session.train(kind)
                    self.assertEqual(len(table), len(frame))
                    self.assertIn("Whole-clip validation", "\n".join(log))
                    self.assertNotIn("random split", "\n".join(log))
