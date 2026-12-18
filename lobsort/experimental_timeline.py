"""Edit recording-specific phase onsets and select recorded event markers."""

from PyQt6 import QtCore, QtWidgets as W

from .training_clips import normalize_phases


class TimelineDialog(W.QDialog):
    def __init__(self, phases, markers, segment, start, stop, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Experimental timeline")
        self.resize(700, 480)
        self.start, self.stop = start, stop
        self.phases = phases
        self.markers = sorted(
            (
                m
                for m in markers
                if m.get("segment") == segment and start <= m["time_seconds"] < stop
            ),
            key=lambda m: m["time_seconds"],
        )
        layout = W.QVBoxLayout(self)
        help_text = W.QLabel(
            f"Enter phase onsets in recording seconds ({start:.3f}–{stop:.3f} s), or select "
            "Spike2 markers. Each phase lasts until the next onset. Rename imported markers here."
        )
        help_text.setWordWrap(True)
        layout.addWidget(help_text)
        self.table = W.QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["Experimental phase", "Onset (s)"])
        self.table.horizontalHeader().setSectionResizeMode(
            0, W.QHeaderView.ResizeMode.Stretch
        )
        self.table.setSelectionBehavior(
            W.QAbstractItemView.SelectionBehavior.SelectRows
        )
        layout.addWidget(self.table)
        for phase in phases:
            self.add_row(phase["name"], phase["onset"])
        if not phases:
            self.add_row()
        actions = W.QHBoxLayout()
        layout.addLayout(actions)
        for title, action in [
            ("Add phase", lambda: self.add_row()),
            ("Remove selected", self.remove_rows),
            (f"Choose recording markers ({len(self.markers)})…", self.choose_markers),
        ]:
            button = W.QPushButton(title)
            button.clicked.connect(action)
            actions.addWidget(button)
            if action == self.choose_markers:
                button.setEnabled(bool(self.markers))
        buttons = W.QDialogButtonBox(
            W.QDialogButtonBox.StandardButton.Save
            | W.QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.save)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def add_row(self, name="", onset=""):
        row = self.table.rowCount()
        self.table.insertRow(row)
        self.table.setItem(row, 0, W.QTableWidgetItem(str(name)))
        self.table.setItem(row, 1, W.QTableWidgetItem(str(onset)))

    def remove_rows(self):
        rows = {index.row() for index in self.table.selectedIndexes()}
        for row in sorted(rows, reverse=True):
            self.table.removeRow(row)

    def choose_markers(self):
        dialog = W.QDialog(self)
        dialog.setWindowTitle("Choose experimental markers from this segment")
        dialog.resize(680, 460)
        layout = W.QVBoxLayout(dialog)
        channels = W.QComboBox()
        channels.addItem("All marker channels", None)
        for channel in sorted({m["channel"] for m in self.markers}):
            channels.addItem(channel, channel)
        layout.addWidget(channels)
        events = W.QListWidget()
        events.setSelectionMode(W.QAbstractItemView.SelectionMode.ExtendedSelection)
        layout.addWidget(events)
        for marker in self.markers:
            label = marker["label"].strip().strip("\x00").strip()
            item = W.QListWidgetItem(
                f'{marker["time_seconds"]:.6f} s   {marker["channel"]}   {label}'
            )
            item.setData(QtCore.Qt.ItemDataRole.UserRole, marker)
            events.addItem(item)

        def show_channel():
            channel = channels.currentData()
            for row in range(events.count()):
                item = events.item(row)
                item.setHidden(
                    channel is not None
                    and item.data(QtCore.Qt.ItemDataRole.UserRole)["channel"] != channel
                )
                if item.isHidden():
                    item.setSelected(False)

        channels.currentIndexChanged.connect(show_channel)
        buttons = W.QDialogButtonBox(
            W.QDialogButtonBox.StandardButton.Ok
            | W.QDialogButtonBox.StandardButton.Cancel
        )
        buttons.button(W.QDialogButtonBox.StandardButton.Ok).setText(
            "Add selected markers"
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec():
            for item in events.selectedItems():
                marker = item.data(QtCore.Qt.ItemDataRole.UserRole)
                label = (
                    marker["label"].strip().strip("\x00").strip() or marker["channel"]
                )
                self.add_row(label or "Marker", marker["time_seconds"])

    def save(self):
        rows = [
            (self.table.item(row, 0).text(), self.table.item(row, 1).text())
            for row in range(self.table.rowCount())
        ]
        try:
            self.phases = normalize_phases(rows, self.start, self.stop)
        except ValueError as exc:
            W.QMessageBox.warning(self, "Check phase onsets", str(exc))
            return
        self.accept()
