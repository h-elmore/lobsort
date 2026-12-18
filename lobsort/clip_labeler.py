"""Label detected candidates in continuous recording clips."""

import json
from tempfile import NamedTemporaryFile
from pathlib import Path

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PyQt6 import QtCore, QtGui, QtWidgets as W

from .training_clips import plan_clips

COLORS = ("#60e4b9", "#8ac4ff", "#f6a4ef", "#ff916d", "#b0e76e", "#c5afff")
UNLABELED = "#ffd166"


def atomic_write(path, write):
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False
    ) as handle:
        temporary = Path(handle.name)
        try:
            write(handle)
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


class LassoView(pg.ViewBox):
    def __init__(self, on_selection):
        super().__init__(enableMenu=False)
        self.on_selection = on_selection
        self.lasso_enabled = False
        self.vertices = []
        self.outline = pg.PlotCurveItem(pen=pg.mkPen("#e4ecf7", width=2))
        self.addItem(self.outline, ignoreBounds=True)

    def attach(self, plot):
        self.plot_widget = plot
        self.viewport = plot.viewport()
        self.viewport.installEventFilter(self)

    def eventFilter(self, watched, event):
        if watched is not getattr(self, "viewport", None) or not self.lasso_enabled:
            return super().eventFilter(watched, event)
        kind = event.type()
        types = QtCore.QEvent.Type
        if (
            kind == types.MouseButtonPress
            and event.button() == QtCore.Qt.MouseButton.LeftButton
        ):
            scene = self.plot_widget.mapToScene(event.position().toPoint())
            if self.sceneBoundingRect().contains(scene):
                self.vertices = [self.mapSceneToView(scene)]
                return True
        elif self.vertices and kind in (types.MouseMove, types.MouseButtonRelease):
            scene = self.plot_widget.mapToScene(event.position().toPoint())
            self.vertices.append(self.mapSceneToView(scene))
            if kind == types.MouseButtonRelease:
                polygon = QtGui.QPolygonF(self.vertices)
                self.outline.setData([], [])
                self.vertices = []
                if len(polygon) >= 3:
                    self.on_selection(polygon)
            else:
                outline = self.vertices + self.vertices[:1]
                self.outline.setData([p.x() for p in outline], [p.y() for p in outline])
            return True
        return super().eventFilter(watched, event)


class ClipLabeler(W.QDialog):
    def __init__(self, session, phases, parent=None):
        super().__init__(parent)
        self.resize(1230, 780)
        ns = session.ns
        self.path = ns["training_labels_path"]
        self.progress_path = self.path.with_name("training_clips.json")
        self.labels = (
            pd.read_csv(self.path)
            .drop_duplicates("sample_index", keep="last")
            .set_index("sample_index")
        )
        self.times = ns["candidate_time"]
        self.signal = ns["candidate_signal"]
        self.indices = ns["candidate_indices"]
        self.candidate_times = ns["candidate_times"]
        self.snr = ns["candidate_snr"]
        self.reference_time = ns["reference_time"]
        self.reference_signal = ns["reference_signal"]
        self.threshold = ns["candidate_result"]["lower_threshold_trace"]
        self.polarity = ns["candidate_result"]["polarity_mode"]
        self.targets = session.training_targets()
        self.colors = {
            name: "#9ba6b5" if name == "Noise" else COLORS[i % len(COLORS)]
            for i, name in enumerate(self.targets)
        }
        self.start = float(self.times[0])
        self.stop = float(self.times[-1] + 1 / ns["candidate_result"]["sampling_rate"])
        self.phases = [
            phase for phase in phases if self.start <= phase["onset"] < self.stop
        ]
        earlier = [phase for phase in phases if phase["onset"] < self.start]
        if earlier and (not self.phases or self.phases[0]["onset"] > self.start):
            self.phases.insert(0, {**earlier[-1], "onset": self.start})
        self.history = []
        try:
            saved = json.loads(self.progress_path.read_text())
        except (OSError, ValueError):
            saved = {}
        self.reviewed = [tuple(clip) for clip in saved.get("reviewed", [])]
        self.pinned = [tuple(clip) for clip in saved.get("pinned", [])]

        layout = W.QVBoxLayout(self)
        navigation = W.QHBoxLayout()
        layout.addLayout(navigation)
        self.count = W.QSpinBox()
        self.count.setRange(1, 200)
        self.count.setValue(saved.get("count", 8))
        self.count.setPrefix("Clips: ")
        navigation.addWidget(self.count)
        self.duration = W.QDoubleSpinBox()
        self.duration.setRange(0.1, 120)
        self.duration.setValue(saved.get("duration", 15))
        self.duration.setSuffix(" s per clip")
        navigation.addWidget(self.duration)
        self.button(navigation, "Update clips", self.rebuild)
        self.clip_picker = W.QComboBox()
        navigation.addWidget(self.clip_picker, 1)
        self.pin_time = W.QDoubleSpinBox()
        self.pin_time.setDecimals(6)
        self.pin_time.setRange(self.start, float(self.times[-1]))
        self.pin_time.setSingleStep(1)
        self.pin_time.setPrefix("Start: ")
        self.pin_time.setSuffix(" s")
        navigation.addWidget(self.pin_time)
        self.button(navigation, "Add clip at start", self.add_clip)

        tools = W.QHBoxLayout()
        layout.addLayout(tools)
        tools.addWidget(W.QLabel("Assign"))
        self.label_picker = W.QComboBox()
        for label, color in self.colors.items():
            self.label_picker.addItem(label)
            self.label_picker.setItemData(
                self.label_picker.count() - 1,
                QtGui.QColor(color),
                QtCore.Qt.ItemDataRole.ForegroundRole,
            )
        self.label_picker.addItem("Clear label", None)
        tools.addWidget(self.label_picker)
        self.mode = W.QComboBox()
        self.mode.addItems(["Click spike", "Lasso", "Pan / zoom"])
        tools.addWidget(self.mode)
        self.button(tools, "Undo", self.undo)
        self.button(tools, "Reset zoom", self.reset_zoom)
        tools.addStretch()
        self.button(tools, "Previous", lambda: self.navigate(-1))
        self.button(tools, "Save & next", self.finish_clip)
        shortcut = QtGui.QShortcut(QtGui.QKeySequence.StandardKey.Undo, self)
        shortcut.activated.connect(self.undo)
        layout.addWidget(
            W.QLabel(
                "Gold markers are unlabeled. Click a marker or drag a lasso around candidate peaks. Scroll to zoom."
            )
        )

        names = session.settings.get("channel_names", {})
        target = session.settings["channel_name"]
        self.setWindowTitle(f"Label training clips · {names.get(target, target)}")
        reference = session.settings["reference_channel_name"]
        self.view = LassoView(self.select_polygon)
        self.mode.currentIndexChanged.connect(self.change_mode)
        self.plot = pg.PlotWidget(viewBox=self.view, title=names.get(target, target))
        self.view.attach(self.plot)
        self.plot.setLabel("left", "Filtered amplitude")
        layout.addWidget(self.plot, 4)
        self.trace = self.add_trace(self.plot, "#53d6bb")
        self.thresholds = [self.add_trace(self.plot, "#967d44") for _ in range(2)]
        self.points = pg.ScatterPlotItem(size=8, pen=None)
        self.points.sigClicked.connect(self.select_points)
        self.plot.addItem(self.points)
        self.ref_plot = None
        if self.reference_time is not None and reference != target:
            self.ref_plot = pg.PlotWidget(title=names.get(reference, reference))
            self.ref_plot.setXLink(self.plot)
            self.ref_trace = self.add_trace(self.ref_plot, "#8ab7e6")
            layout.addWidget(self.ref_plot, 2)
        (self.ref_plot or self.plot).setLabel("bottom", "Recording time", units="s")
        self.status = W.QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.clip_picker.currentIndexChanged.connect(self.show_clip)
        self.rebuild()

    @staticmethod
    def add_trace(plot, color):
        item = plot.plot(pen=pg.mkPen(color))
        item.setDownsampling(auto=True, method="peak")
        item.setClipToView(True)
        return item

    @staticmethod
    def button(row, title, action):
        button = W.QPushButton(title)
        button.setAutoDefault(False)
        button.clicked.connect(action)
        row.addWidget(button)

    def save_progress(self):
        try:
            atomic_write(
                self.progress_path,
                lambda handle: json.dump(
                    dict(
                        count=self.count.value(),
                        duration=self.duration.value(),
                        reviewed=self.reviewed,
                        pinned=self.pinned,
                    ),
                    handle,
                ),
            )
        except OSError as exc:
            W.QMessageBox.warning(self, "Could not save clip progress", str(exc))

    def rebuild(self, preferred=None):
        available = plan_clips(
            self.start,
            self.stop,
            self.phases,
            self.count.value(),
            self.duration.value(),
        )
        self.clips = sorted(set(available + self.pinned))
        self.clip_picker.blockSignals(True)
        self.clip_picker.clear()
        for start, stop, name in self.clips:
            done = "✓  " if (start, stop) in self.reviewed else ""
            self.clip_picker.addItem(f"{done}{name} · {start:.3f}–{stop:.3f} s")
        index = (
            self.clips.index(preferred)
            if preferred in self.clips
            else next(
                (
                    i
                    for i, (start, stop, _) in enumerate(self.clips)
                    if (start, stop) not in self.reviewed
                ),
                0,
            )
        )
        self.clip_picker.setCurrentIndex(index)
        self.clip_picker.blockSignals(False)
        self.show_clip()
        self.save_progress()

    def add_clip(self):
        start = self.pin_time.value()
        stop = min(start + self.duration.value(), self.stop)
        if stop <= start:
            return
        prior = [p["name"] for p in self.phases if p["onset"] <= start]
        changes = [p["name"] for p in self.phases if start < p["onset"] < stop]
        name = " → ".join([prior[-1] if prior else "Custom clip"] + changes)
        clip = (start, stop, name)
        if clip not in self.pinned:
            self.pinned.append(clip)
        self.rebuild(clip)

    def navigate(self, step):
        picker = self.clip_picker
        picker.setCurrentIndex(
            max(0, min(picker.count() - 1, picker.currentIndex() + step))
        )

    def finish_clip(self):
        index = self.clip_picker.currentIndex()
        start, stop, _ = self.clips[index]
        if (start, stop) not in self.reviewed:
            self.reviewed.append((start, stop))
            self.clip_picker.setItemText(
                index, "✓  " + self.clip_picker.itemText(index)
            )
            self.save_progress()
        self.navigate(1)

    def change_mode(self):
        self.view.lasso_enabled = self.mode.currentIndex() == 1

    def show_clip(self):
        start, stop, _ = self.clips[self.clip_picker.currentIndex()]
        left, right = self.times.searchsorted([start, stop])
        x = self.times[left:right]
        self.trace.setData(x, self.signal[left:right])
        signs = {"negative": [-1], "both": [1, -1]}.get(self.polarity, [1])
        for index, curve in enumerate(self.thresholds):
            if index < len(signs):
                curve.setData(x, signs[index] * self.threshold[left:right])
            else:
                curve.setData([], [])
        if self.ref_plot is not None:
            a, b = self.reference_time.searchsorted([start, stop])
            self.ref_trace.setData(self.reference_time[a:b], self.reference_signal[a:b])
            self.ref_plot.enableAutoRange(axis="y")
        a, b = self.candidate_times.searchsorted([start, stop])
        self.visible = np.arange(a, b)
        self.pin_time.setValue(start)
        self.refresh_points()
        self.reset_zoom()

    def reset_zoom(self):
        start, stop, _ = self.clips[self.clip_picker.currentIndex()]
        self.plot.setXRange(start, stop, padding=0)
        self.plot.enableAutoRange(axis="y")

    def refresh_points(self):
        positions = self.visible
        indices = self.indices[positions]
        labels = self.labels["manual_label"].reindex(indices)
        colors = [
            self.colors.get(label, "#778699") if pd.notna(label) else UNLABELED
            for label in labels
        ]
        self.points.setData(
            x=self.candidate_times[positions],
            y=self.signal[indices],
            data=positions,
            brush=[pg.mkBrush(color) for color in colors],
        )
        start, stop, name = self.clips[self.clip_picker.currentIndex()]
        phase = next((p for p in reversed(self.phases) if p["onset"] <= start), None)
        next_onset = next(
            (p["onset"] for p in self.phases if p["onset"] > start), self.stop
        )
        phase_start = phase["onset"] if phase else self.start
        in_phase = self.labels["time_seconds"].ge(phase_start) & self.labels[
            "time_seconds"
        ].lt(next_onset)
        phase_counts = self.labels.loc[in_phase, "manual_label"].value_counts()
        counts = labels.value_counts()
        summary = " · ".join(
            f"{label} {counts.get(label, 0)} / {phase_counts.get(label, 0)}"
            for label in self.targets
        )
        coverage = (
            f"{name} · {len(positions)} candidates · {labels.isna().sum()} unlabeled"
        )
        if stop > next_onset:
            self.status.setText(
                f"{coverage} | In clip: "
                + " · ".join(
                    f"{label} {counts.get(label, 0)}" for label in self.targets
                )
            )
        else:
            self.status.setText(f"{coverage} | In clip / in phase: {summary}")

    def select_points(self, _, points, event):
        if (
            self.mode.currentIndex() != 0
            or event.button() != QtCore.Qt.MouseButton.LeftButton
        ):
            return
        click = event.scenePos()
        point = min(
            points,
            key=lambda p: (self.view.mapViewToScene(p.pos()) - click).manhattanLength(),
        )
        self.assign([point.data()])

    def select_polygon(self, polygon):
        positions = [
            position
            for position in self.visible
            if polygon.containsPoint(
                QtCore.QPointF(
                    self.candidate_times[position], self.signal[self.indices[position]]
                ),
                QtCore.Qt.FillRule.OddEvenFill,
            )
        ]
        self.assign(positions)

    def save_labels(self, labels):
        try:
            atomic_write(self.path, lambda handle: labels.to_csv(handle))
        except OSError as exc:
            W.QMessageBox.warning(self, "Could not save training labels", str(exc))
            return False
        self.labels = labels
        self.refresh_points()
        return True

    def assign(self, positions):
        if not len(positions):
            return
        indices = self.indices[positions]
        previous = self.labels.loc[self.labels.index.intersection(indices)].copy()
        updated = self.labels.drop(index=indices, errors="ignore")
        if self.label_picker.currentIndex() < len(self.targets):
            start, stop, name = self.clips[self.clip_picker.currentIndex()]
            rows = pd.DataFrame(
                dict(
                    sample_index=indices,
                    candidate_position=positions,
                    time_seconds=self.candidate_times[positions],
                    candidate_snr=self.snr[positions],
                    manual_label=self.label_picker.currentText(),
                    clip_start=start,
                    clip_stop=stop,
                    experimental_phase=name,
                )
            ).set_index("sample_index")
            updated = pd.concat([updated, rows])
        if self.save_labels(updated):
            self.history.append((indices, previous))

    def undo(self):
        if self.history:
            indices, previous = self.history[-1]
            updated = pd.concat(
                [self.labels.drop(index=indices, errors="ignore"), previous]
            )
            if self.save_labels(updated):
                self.history.pop()
