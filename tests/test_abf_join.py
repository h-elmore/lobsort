"""Exercise Neo signal and event handling without lab recordings."""
import tempfile
import unittest
from unittest.mock import patch

import neo
import numpy as np
import pandas as pd
import quantities as pq

from lobsort.demo import demo_channels
from lobsort.engine import PipelineSession, default_settings, join_abfs


def block(starts, rate=5000, units="mV"):
    result = neo.Block()
    data = np.column_stack([c["values"] for c in demo_channels(10)])
    for start in starts:
        segment = neo.Segment()
        signal = neo.AnalogSignal(data + start / 10, units=units,
                                  sampling_rate=rate * pq.Hz, t_start=start * pq.s)
        signal.array_annotate(channel_names=["Red", "Green"])
        segment.analogsignals.append(signal)
        # Mimic AxonIO returning every tag for every sweep.
        segment.events.append(neo.Event(times=(np.array(starts) + 1) * pq.s,
                                        labels=["tag"] * len(starts), name="Tag"))
        result.segments.append(segment)
    return result


class JoinTests(unittest.TestCase):
    @patch("neo.io.AxonIO")
    def test_offsets_and_training(self, reader):
        reader.return_value.read_block.side_effect = [block([0, 20]), block([0])]
        channels, events, sources = join_abfs(["part2.abf", "part10.abf"])
        self.assertEqual([e["time_seconds"] for e in events], [1, 11, 21])
        self.assertEqual([e["source_sweep"] for e in events], [0, 1, 0])
        self.assertTrue(all(e["segment"] == 0 for e in events))
        self.assertEqual([s["start_sample"] for s in sources], [0, 50000, 100000])
        np.testing.assert_allclose(channels[0]["time"], np.arange(150000) / 5000)
        self.assertEqual([c["name"] for c in channels], ["Red", "Green"])
        with tempfile.TemporaryDirectory() as folder:
            settings = default_settings()
            settings.update(threshold_factor=4., number_of_trees=10,
                            context_training_speed="custom", number_of_waveform_pcs=2)
            session = PipelineSession(channels, settings, folder, lambda _: None).prepare()
            mask = session.ns["processed_channels"]["Red"]["artifact_mask"]
            for edge in channels[0]["joins"]:
                self.assertTrue(mask[edge - 1:edge + 1].all())
            times = session.ns["candidate_times"]
            self.assertEqual(set(times // 10), {0, 1, 2})
            labels = pd.DataFrame(dict(
                sample_index=session.ns["candidate_indices"], time_seconds=times,
                manual_label=np.where(np.arange(len(times)) % 2, "PY", "Noise"),
                clip_start=times // 10 * 10, clip_stop=times // 10 * 10 + 10,
            ))
            labels.to_csv(session.ns["training_labels_path"], index=False)
            for kind in ("waveform", "context"):
                self.assertEqual(len(session.train(kind)), len(times))

    @patch("neo.io.AxonIO")
    def test_reject_incompatible_inputs(self, reader):
        for other in [block([0], rate=4000), block([0], units="pA")]:
            reader.return_value.read_block.side_effect = [block([0]), other]
            with self.assertRaisesRegex(ValueError, "b.abf"):
                join_abfs(["a.abf", "b.abf"])
        for paths in [[], ["a.abf", "a.abf"], ["a.abf", "b.smr"]]:
            with self.assertRaises(ValueError):
                join_abfs(paths)

    @patch("neo.io.AxonIO")
    def test_picker_and_saved_review(self, reader):
        import os
        from pathlib import Path
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from lobsort.gui import MainWindow, W

        app = W.QApplication.instance() or W.QApplication([])
        window = MainWindow()
        paths = ["part10.abf", "part2.abf"]
        with patch.object(W.QFileDialog, "getOpenFileNames", return_value=(paths, "")), \
                patch.object(W.QDialog, "exec", return_value=1):
            window.choose_abfs()
        self.assertEqual(window.pending_abfs, paths[::-1])
        self.assertFalse(window.segment.isEnabled())
        reader.return_value.read_block.side_effect = [block([0]), block([0])]
        with patch.object(window, "run", side_effect=lambda fn, done: done(fn())):
            window.load_file()
        self.assertEqual(window.markers[1]["time_seconds"], 11)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "joined.lobsort"
            window.review.save(path)
            restored = MainWindow()
            with patch.object(W.QFileDialog, "getOpenFileName", return_value=(str(path), "")), \
                    patch.object(restored, "failed", side_effect=AssertionError):
                restored.open_project()
            self.assertEqual(restored.abf_sources, window.abf_sources)
            self.assertEqual(restored.channels[0]["joins"], [50000])
            self.assertEqual(restored.pending_abfs, window.pending_abfs)
            self.assertEqual(restored.markers, window.markers)
        app.processEvents()
