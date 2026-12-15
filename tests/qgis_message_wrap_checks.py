"""No message of the panels is cut off at their narrowest width.

Run with QGIS's Python (python-qgis-ltr.bat on QGIS 3, python-qgis.bat on
QGIS 4); no network, GPU, or live settings needed (the task is a stand-in).

The message bar of QGIS shows a message on one line. In the classification
panel, which can be as narrow as 380 pixels, the warning shown when another
classifier is clicked during a run was cut after its first words. The
panel's bar now wraps its messages (widgets/panel_messages.py).

Checked here, each panel floating and as narrow as it lets itself be made:

- the warning of a run in progress, and long messages of every level
  (with a file name and a path longer than a line): the whole text is laid
  out inside what is drawn, nothing scrolls, the panel keeps its size, the
  text is as readable as on QGIS's own message bar, and the message is
  still QGIS's (its text, its level, its copy in the Messages tab of the
  log, taken away as before);
- every other line of text of the classification panel (idle, running,
  with the lock screen), of the three tool panels with long status lines,
  of the Setup panel and of the licence window: each label has the room its
  text needs at the width it was given, and none is cut by its panel.

ALC_WRAP_SHOTS (optional) names a folder for the pictures of the panels.
"""
import os
import sys
from pathlib import Path

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS))
# QGIS first: on QGIS 4 for Windows its libraries must be loaded before
# Python's own ssl module (unittest.mock imports it through asyncio).
import qgis_dock_state_checks as base  # noqa: E402  (starts QGIS, offscreen)

import collections  # noqa: E402
import contextlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import unittest  # noqa: E402
from unittest.mock import patch  # noqa: E402

from qgis.core import Qgis  # noqa: E402
from qgis.gui import QgsCollapsibleGroupBox, QgsMessageBar  # noqa: E402
from qgis.PyQt.QtCore import QRect, Qt  # noqa: E402
from qgis.PyQt.QtGui import QColor, QFont, QFontDatabase, QTextCursor, QTextDocument, QTextOption  # noqa: E402
from qgis.PyQt.QtWidgets import QLabel, QScrollArea, QTextEdit, QWidget  # noqa: E402

app = base.app
# Qt's offscreen platform has no font of its own on Windows: without one no
# text has a width and nothing could be checked.
for _name in ("segoeui.ttf", "segoeuib.ttf"):
    if Path("C:/Windows/Fonts", _name).is_file():
        QFontDatabase.addApplicationFont(str(Path("C:/Windows/Fonts", _name)))
        app.setFont(QFont("Segoe UI", 9))

theme = base.module("gui.theme")
WORK = Path(tempfile.mkdtemp(prefix="alc_wrap_"))
SHOTS = Path(os.environ.get("ALC_WRAP_SHOTS") or WORK)
TEXT_MINIMUM = 4.5
TOLERANCE = 0.25           # the edges of small letters are blended with the background
LEVELS = (("info", Qgis.MessageLevel.Info), ("warning", Qgis.MessageLevel.Warning),
          ("critical", Qgis.MessageLevel.Critical), ("success", Qgis.MessageLevel.Success))
LONG_NAME = "a_very_long_tile_name_without_any_space_in_it_survey_2026_block_0042_classified.las"
LONG_PATH = "C:/Users/someone/Documents/deliveries/2026/a/very/long/folder/of/the/project"
# The same folder as Windows writes it: no place where a label would wrap.
WINDOWS_PATH = LONG_PATH.replace("/", "\\")
RUN_WARNING = ("A classification is running with the Airborne classifier. Wait for it to finish, "
               "or cancel it, before opening the Mobile mapping classifier.")


def settle(rounds=8):
    for _ in range(rounds):
        app.processEvents()


def narrowest(window, height):
    """Make ``window`` as narrow as it lets itself be made; returns that width."""
    window.resize(1, height)
    settle()
    return window.width()


def picture(window, name):
    SHOTS.mkdir(parents=True, exist_ok=True)
    window.grab().save(str(SHOTS / f"{name}.png"))


def measure(image, rect):
    """(background, ink, contrast) of what is drawn in ``rect`` (in the
    widget's logical pixels): the most frequent colour, and the one that
    stands out most from it among those on at least two pixels."""
    counts = collections.Counter()
    # A grab at a scale of 150 % has 1.5 image pixels per logical pixel.
    ratio = image.devicePixelRatio()
    if ratio != 1:
        rect = QRect(math.floor(rect.left() * ratio), math.floor(rect.top() * ratio),
                     math.ceil(rect.width() * ratio), math.ceil(rect.height() * ratio))
    rect = rect.intersected(image.rect())
    for y in range(rect.top(), rect.bottom() + 1):
        for x in range(rect.left(), rect.right() + 1):
            counts[image.pixel(x, y) & 0xFFFFFF] += 1
    paper = QColor(counts.most_common(1)[0][0])
    solid = [QColor(value) for value, count in counts.items() if count >= 2] or [paper]
    ink = max(solid, key=lambda colour: theme.contrast(colour, paper))
    return paper, ink, theme.contrast(ink, paper)


# Containers of QGIS that the plugin fills with its own widgets.
FILLED_BY_THE_PLUGIN = ("QgsCollapsibleGroupBox", "QgsScrollArea", "QgsDockWidget", "QgsMessageBar")


def of_qgis(widget, surface):
    """Inside a widget of QGIS itself (a file field, a layer list)?"""
    parent = widget.parentWidget()
    while parent is not None and parent is not surface:
        name = parent.metaObject().className()
        if (name.startswith("Qgs") and type(parent).__module__.startswith("qgis")
                and not name.startswith(FILLED_BY_THE_PLUGIN)):
            return True
        parent = parent.parentWidget()
    return False


def looks_rich(text) -> bool:
    """Would a label read ``text`` as rich text? (A tag in it: the rich
    texts of the plugin all have one, and its plain texts none.)"""
    return re.search(r"<\s*/?\s*[a-zA-Z][^<>]*>", text) is not None


def _number(flag) -> int:
    return int(getattr(flag, "value", flag))


def needed(label, width):
    """(width, height) the text of ``label`` needs when it is given
    ``width``, measured as the label itself lays it out: plain text with
    the metrics of its font, rich text as a document; wrapped at the words
    when the label wraps."""
    text = QLabel.text(label)
    rich = label.textFormat() == Qt.TextFormat.RichText or (
        label.textFormat() == Qt.TextFormat.AutoText and looks_rich(text))
    if not rich:
        flags = _number(label.alignment()) | (_number(Qt.TextFlag.TextWordWrap) if label.wordWrap() else 0)
        bounds = label.fontMetrics().boundingRect(
            QRect(0, 0, width if label.wordWrap() else 100000, 100000), flags, text)
        return bounds.width(), bounds.height()
    document = QTextDocument()
    document.setDefaultFont(label.font())
    document.setDocumentMargin(0)
    option = QTextOption(document.defaultTextOption())
    option.setWrapMode(QTextOption.WrapMode.WordWrap if label.wordWrap() else QTextOption.WrapMode.NoWrap)
    document.setDefaultTextOption(option)
    document.setHtml(text)
    if label.wordWrap():
        document.setTextWidth(width)
    return math.ceil(document.idealWidth()), math.ceil(document.size().height())


def cut_labels(surface):
    """The labels of ``surface`` whose text does not fit where it is drawn,
    and the number of labels looked at."""
    problems, looked_at = [], 0
    for label in surface.findChildren(QLabel):
        text = label.text()
        if not text.strip() or not label.isVisibleTo(surface) or of_qgis(label, surface):
            continue
        if label.pixmap() is not None and not label.pixmap().isNull():
            continue
        looked_at += 1
        room = label.contentsRect().adjusted(label.margin(), label.margin(), -label.margin(), -label.margin())
        wide, high = needed(label, room.width())
        if os.environ.get("ALC_WRAP_DEBUG"):
            print("LABEL", repr(text[:30]), label.width(), room.width(), wide, high, room.height(),
                  label.visibleRegion().boundingRect(), flush=True)
        said = " ".join(QTextDocumentFragmentText(text).split())[:60]
        # 2 px: the label and the document round the width of a line differently.
        if wide > room.width() + 2:
            problems.append(f"{said!r}: {wide} px of text on a line of {room.width()} px")
        elif high > room.height() + 2:
            problems.append(f"{said!r}: {high} px of text in {room.height()} px of height")
        elif 0 < label.visibleRegion().boundingRect().width() < label.width():
            # (Nothing in view at all: scrolled out, which is not a cut.)
            problems.append(f"{said!r}: cut by its panel "
                            f"({label.visibleRegion().boundingRect().width()} of {label.width()} px in view)")
    # The lines that can name a file or a folder (widgets.panel_messages.WrappedText).
    for field in surface.findChildren(QTextEdit, "wrappedMessage"):
        if not field.toPlainText().strip() or not field.isVisibleTo(surface):
            continue
        looked_at += 1
        said = " ".join(field.toPlainText().split())[:60]
        seen = field.visibleRegion().boundingRect()
        if math.ceil(field.document().size().height()) > field.viewport().height() + 1:
            problems.append(f"{said!r}: {math.ceil(field.document().size().height())} px of text in "
                            f"{field.viewport().height()} px of height")
        elif math.ceil(field.document().idealWidth()) > field.viewport().width() + 1:
            problems.append(f"{said!r}: {math.ceil(field.document().idealWidth())} px of text on a line of "
                            f"{field.viewport().width()} px")
        elif 0 < seen.width() < field.width():
            problems.append(f"{said!r}: cut by its panel ({seen.width()} of {field.width()} px in view)")
    return problems, looked_at


def _texts(surface):
    """The labels and the wrapped message fields in view on ``surface``."""
    shown = [label for label in surface.findChildren(QLabel)
             if label.text().strip() and label.isVisibleTo(surface) and not of_qgis(label, surface)
             and (label.pixmap() is None or label.pixmap().isNull())]
    shown += [field for field in surface.findChildren(QTextEdit, "wrappedMessage")
              if field.toPlainText().strip() and field.isVisibleTo(surface)]
    return shown


def _scroll_area_of(widget, surface):
    """The scroll area (not a text field itself) ``widget`` is shown in, or None."""
    parent = widget.parentWidget()
    while parent is not None and parent is not surface:
        if isinstance(parent, QScrollArea):
            return parent
        parent = parent.parentWidget()
    return None


def unreachable_texts(surface):
    """The texts of ``surface`` that cannot be read whole: outside a scroll
    area, part of it is outside what the panel draws; in a scroll area,
    part of it stays out of view once it is scrolled to (or the area cannot
    scroll that far)."""
    problems = []
    for widget in _texts(surface):
        said = " ".join((widget.toPlainText() if isinstance(widget, QTextEdit)
                         else QTextDocumentFragmentText(widget.text())).split())[:60]
        area = _scroll_area_of(widget, surface)
        if area is not None:
            area.ensureWidgetVisible(widget, 0, 0)
            settle(2)
        seen = widget.visibleRegion().boundingRect()
        high = widget.height() if area is None else min(widget.height(), area.viewport().height())
        if seen.width() < widget.width() or seen.height() < high:
            where = "in its scroll area" if area is not None else "in its panel"
            problems.append(f"{said!r}: {seen.width()} x {seen.height()} of {widget.width()} x "
                            f"{widget.height()} px can be seen {where}")
    for area in surface.findChildren(QScrollArea):
        area.verticalScrollBar().setValue(0)
    settle(2)
    return problems


def QTextDocumentFragmentText(text):  # noqa: N802 - reads as the Qt call it wraps
    """The words of ``text`` without its markup."""
    if not looks_rich(text):
        return text
    document = QTextDocument()
    document.setHtml(text)
    return document.toPlainText()


def text_fields(item):
    """The text fields in view in a message of a bar."""
    return [field for field in item.findChildren(QTextEdit) if field.isVisible()]


def whole_text_in_view(field):
    """Is every line of ``field`` inside what it draws, without scrolling?"""
    end = QTextCursor(field.document())
    end.movePosition(QTextCursor.MoveOperation.End)
    last = field.cursorRect(end)
    view = field.viewport().rect()
    return (math.ceil(field.document().size().height()) <= view.height()
            and view.contains(last.bottomLeft())
            and field.verticalScrollBar().maximum() == 0
            and field.horizontalScrollBar().maximum() == 0
            and field.visibleRegion().boundingRect() == field.rect())


class Panels(unittest.TestCase):
    """One QGIS with the real panels of the plugin, floating."""

    @classmethod
    def setUpClass(cls):
        licence_file = WORK / "licence.json"
        now = time.time()
        licence_file.write_text(json.dumps({"version": 2, "instance_name": "QGIS t0000001", "licences": [{
            "key": "POWER-KEY-0000-1111", "instance_id": "i-1", "status": "active",
            "expires_at": now + 200 * 86400, "entitlements": ["power_lines"], "holder": "Test Holder",
            "validated_at": now, "activated_at": now, "asked_at": now}]}), encoding="utf-8")
        cls.environment = patch.dict(os.environ, {"ALC_LICENCE_STATE": str(licence_file),
                                                  "ALC_LICENCE_RELAY": "http://127.0.0.1:9"})   # never contacted
        cls.environment.start()
        cls.stack = contextlib.ExitStack()
        gpu = {"available": True, "backend": "cuda", "mem": 24.0, "name": "NVIDIA Test GPU"}
        cls.stack.enter_context(patch.object(base.panel_module, "QgsSettings", base.Settings))
        cls.stack.enter_context(patch.object(base.readiness, "litept_dependency_status", return_value=(True, "")))
        cls.stack.enter_context(patch.object(base.panel_module.ModelManager, "is_model_available",
                                             return_value=True))
        cls.stack.enter_context(patch.object(base.panel_module, "get_gpu_info", return_value=gpu))
        cls.stack.enter_context(patch.object(base.tasks, "ClassificationTask", base.FakeTask))
        cls.iface = base.Interface()
        cls.iface.window.resize(1500, 1000)
        cls.iface.window.show()
        cls.plugin = base.plugin_module.AerialLidarClassifierPlugin(cls.iface)
        cls.plugin.initGui()
        cls.plugin._deps_available = True
        cls.plugin.open_classifier("airborne")
        cls.dock = cls.plugin.dock
        cls.dock.setFloating(True)
        cls.width = narrowest(cls.dock, 900)

    @classmethod
    def tearDownClass(cls):
        cls.stack.close()
        cls.environment.stop()

    def setUp(self):
        # Letters have a width here: a check of text that fits is not empty.
        self.assertGreater(self.dock.fontMetrics().horizontalAdvance("A classification is running"), 100)
        self.dock.message_bar.clearWidgets()
        self.dock.set_classifier("airborne")
        self.assertEqual(narrowest(self.dock, 900), self.width)

    def start_run(self):
        dock = self.dock
        dock.gpu_check.setChecked(True)
        dock.files = [WORK / "tile.las"]
        dock.output_widget.setFilePath(str(WORK))
        dock._check_model()
        dock._update_run_button()
        with patch.object(base.panel_module.QgsApplication, "taskManager", return_value=base.FakeManager()):
            dock._run()
        settle()
        self.assertTrue(dock._running)
        self.addCleanup(self.end_run)

    def end_run(self):
        if self.dock._running:
            base.FakeTask.made[-1].taskTerminated.emit()
            settle()
        self.dock.message_bar.clearWidgets()
        settle()

    def assert_message_in_full(self, text, name):
        """The message on top of the panel's bar shows ``text`` in full."""
        dock, bar = self.dock, self.dock.message_bar
        settle()
        item = bar.currentItem()
        self.assertIsNotNone(item, name)
        self.assertEqual(item.text(), text)
        fields = text_fields(item)
        self.assertEqual(len(fields), 1, f"{name}: one text in view, not {len(fields)}")
        field = fields[0]
        self.assertEqual(" ".join(field.toPlainText().split()), " ".join(text.split()))
        picture(dock, name)
        self.assertTrue(
            whole_text_in_view(field),
            f"{name}: {math.ceil(field.document().size().height())} px of text in a field "
            f"{field.viewport().height()} px high at a panel width of {dock.width()} px")
        # The bar and its message lie inside the panel, which kept its width.
        self.assertEqual(dock.width(), self.width)
        self.assertEqual(bar.visibleRegion().boundingRect(), bar.rect())
        self.assertGreaterEqual(field.width(), 150)
        return item, field

    def test_0_the_check_sees_a_line_that_is_cut(self):
        """What the checks below look for, on a window made for it: a line
        too long for its label, a text too high for it, a label cut by its
        window, and a text field that would have to scroll."""
        window = QWidget()
        window.resize(200, 160)
        self.addCleanup(window.deleteLater)
        long_line = QLabel("One line of message that is much longer than its label", window)
        long_line.setGeometry(0, 0, 120, 20)
        low = QLabel("A message that wraps over several lines but is given the height of one", window)
        low.setWordWrap(True)
        low.setGeometry(0, 30, 200, 18)
        outside = QLabel("Half outside", window)
        outside.setGeometry(160, 60, 80, 20)
        scrolled = QTextEdit(window)
        scrolled.setObjectName("wrappedMessage")
        scrolled.setPlainText("A message that wraps over several lines in a field one line high")
        scrolled.setGeometry(0, 90, 200, 22)
        fits = QLabel("Fits", window)
        fits.setGeometry(0, 130, 100, 20)
        window.show()
        settle()
        problems, looked_at = cut_labels(window)
        self.assertEqual(looked_at, 5)
        self.assertEqual(len(problems), 4, problems)
        self.assertIn("on a line of 120 px", problems[0])
        self.assertIn("of height", problems[1])
        self.assertIn("cut by its panel (40 of 80 px in view)", problems[2])
        self.assertIn("of height", problems[3])

    def test_0b_the_check_sees_a_text_out_of_reach(self):
        """What unreachable_texts looks for: a text that runs out of its
        window, and a text a scroll area cannot bring into view; a text at
        the bottom of a scroll area that can be scrolled to is not one."""
        window = QWidget()
        window.resize(200, 200)
        self.addCleanup(window.deleteLater)
        below = QLabel("Half below the window", window)
        below.setGeometry(0, 190, 150, 20)
        reachable = QScrollArea(window)
        reachable.setGeometry(0, 0, 200, 80)
        content = QWidget()
        content.resize(180, 400)
        QLabel("At the bottom, reached by scrolling", content).setGeometry(0, 370, 180, 20)
        reachable.setWidget(content)
        stuck = QScrollArea(window)
        stuck.setGeometry(0, 90, 200, 80)
        short = QWidget()
        short.resize(180, 60)
        QLabel("Below the end of what scrolls", short).setGeometry(0, 50, 180, 30)
        stuck.setWidget(short)
        window.show()
        settle()
        problems = unreachable_texts(window)
        self.assertEqual(len(problems), 2, problems)
        self.assertIn("Below the end of what scrolls", problems[0] + problems[1])
        self.assertIn("Half below the window", problems[0] + problems[1])
        self.assertNotIn("At the bottom", " ".join(problems))

    # ---- the message bar of the classification panel ----------------------
    def test_1_the_warning_of_a_run_wraps_at_the_narrowest_width(self):
        dock = self.dock
        self.assertEqual(self.width, dock.minimumWidth())
        self.assertLessEqual(self.width, 380)
        self.start_run()
        height = dock.height()
        self.plugin.open_classifier("mobile_mapping")
        self.assertEqual(dock.classifier_id, "airborne")       # refused: the run goes on
        item, field = self.assert_message_in_full(RUN_WARNING, "run_warning")
        self.assertEqual(item.level(), Qgis.MessageLevel.Warning)
        self.assertEqual(item.duration(), 8)
        # Several lines, and the panel is no taller for them.
        self.assertGreater(field.height(), 2 * field.fontMetrics().lineSpacing())
        self.assertEqual(dock.height(), height)
        print(f"MEASURE run warning at {dock.width()} px: text {field.width()} x {field.height()} px, "
              f"{round(field.document().size().height() / field.fontMetrics().lineSpacing())} lines, "
              f"bar {dock.message_bar.height()} px", flush=True)

    def test_2_long_messages_of_every_level_are_shown_in_full_and_readable(self):
        dock, bar = self.dock, self.dock.message_bar
        texts = {
            "info": base.registry.get_classifier("railway").access_message(),
            "warning": ("The licence of the Railway classifier is no longer active on this computer. The run "
                        "in progress keeps going, and the panel locks when it ends."),
            "critical": (f"Output ready but auto-load failed for '{LONG_NAME}' (+2 more): cannot open "
                         f"{LONG_PATH}/{LONG_NAME}. You can drag the file into QGIS manually."),
            "success": "Loaded 12 classified layer(s) into the project.",
        }
        own = QgsMessageBar()               # QGIS's own bar, wide: what QGIS gives each level
        own.resize(1400, 40)
        own.show()
        self.addCleanup(own.deleteLater)
        for name, level in LEVELS:
            bar.clearWidgets()
            bar.pushMessage(texts[name], level, duration=0)
            item, field = self.assert_message_in_full(texts[name], f"message_{name}")
            self.assertEqual(item.level(), level)
            image = dock.grab().toImage()
            paper, ink, ratio = measure(image, QRect(field.mapTo(dock, field.rect().topLeft()), field.size()))
            own.clearWidgets()
            own.pushMessage(texts["success"], level, 0)
            settle()
            line = text_fields(own.currentItem())[0]
            reference = measure(own.grab().toImage(), QRect(line.mapTo(own, line.rect().topLeft()), line.size()))
            print(f"MEASURE message bar, {name}: {ink.name()} on {paper.name()}, contrast {ratio:.2f}; "
                  f"QGIS's own bar: {reference[1].name()} on {reference[0].name()}, {reference[2]:.2f}", flush=True)
            self.assertGreaterEqual(ratio, min(TEXT_MINIMUM, reference[2]) - TOLERANCE, name)
            self.assertEqual(paper.name(), reference[0].name(), name)      # the colour of the level

    def test_3_the_bar_gives_the_room_back_and_follows_the_width(self):
        dock, bar = self.dock, self.dock.message_bar
        below = dock._splitter
        before = below.geometry()
        self.assertFalse(bar.isVisible())
        bar.pushMessage(RUN_WARNING, Qgis.MessageLevel.Warning, duration=0)
        self.assert_message_in_full(RUN_WARNING, "run_warning_alone")
        narrow = bar.height()
        self.assertEqual(below.geometry().top(), before.top() + narrow)
        # A wider panel: fewer lines, a lower bar.
        dock.resize(900, 900)
        settle()
        field = text_fields(bar.currentItem())[0]
        self.assertTrue(whole_text_in_view(field))
        self.assertLess(bar.height(), narrow)
        self.assertEqual(narrowest(dock, 900), self.width)
        self.assertEqual(bar.height(), narrow)
        bar.clearWidgets()
        settle()
        self.assertFalse(bar.isVisible())
        self.assertEqual(below.geometry(), before)

    def test_4_the_message_is_still_a_message_of_qgis(self):
        """Its copy in the Messages tab of the log, the messages still to
        read, and the way the panel takes one away (createMessage,
        pushWidget, popWidget: the notice of a licence that ended during a
        run)."""
        bar = self.dock.message_bar
        logged = []

        def listen(message, tag, *more):
            logged.append((tag, message))
        signal = base.module("utils.logger").message_log_signal()
        signal.connect(listen)
        self.addCleanup(lambda: signal.disconnect(listen))
        first = bar.pushMessage(RUN_WARNING, Qgis.MessageLevel.Warning, duration=0)
        notice = bar.createMessage("The licence of the Railway classifier is no longer active on this "
                                   "computer. The run in progress keeps going, and the panel locks when it ends.")
        bar.pushWidget(notice, Qgis.MessageLevel.Warning, 0)
        settle()
        self.assertIn(RUN_WARNING, [message for _tag, message in logged])
        self.assertEqual([item.text() for item in bar.items()], [notice.text(), RUN_WARNING])
        self.assert_message_in_full(notice.text(), "notice_of_a_licence")
        bar.popWidget(notice)
        self.assert_message_in_full(RUN_WARNING, "run_warning_again")
        self.assertIs(bar.currentItem(), first)
        bar.popWidget(first)
        settle()
        self.assertEqual(bar.items(), [])
        self.assertFalse(bar.isVisible())

    # ---- every other line of text ------------------------------------------
    def assert_no_label_cut(self, surface, name, at_least):
        settle()
        picture(surface, name)
        problems, looked_at = cut_labels(surface)
        self.assertGreaterEqual(looked_at, at_least, name)
        self.assertEqual(problems, [], f"{name} at {surface.width()} px")
        return looked_at

    def test_5_lines_of_the_classification_panel(self):
        dock = self.dock
        counted = {}
        dock.files = []
        dock._check_model()
        dock._update_run_button()
        counted["idle"] = self.assert_no_label_cut(dock, "panel_idle", 8)
        # Advanced parameters open, with the note of forced units and a long reason.
        advanced = next(group for group in dock.findChildren(QgsCollapsibleGroupBox)
                        if group.title() == "Advanced parameters")
        advanced.setCollapsed(False)
        dock.units_combo.setCurrentIndex(max(1, dock.units_combo.count() - 1))
        dock.gpu_detail.setText(f"GPU probe failed: cannot load {WINDOWS_PATH}. See the plugin log for details.")
        dock.files = [WORK / LONG_NAME] * 3
        dock.output_widget.setFilePath(str(WORK))
        dock._update_stats()
        dock._update_run_button()
        self.assertTrue(dock.units_note.isVisibleTo(dock))
        counted["advanced"] = self.assert_no_label_cut(dock, "panel_advanced", 10)
        dock.units_combo.setCurrentIndex(0)
        advanced.setCollapsed(True)
        self.start_run()
        dock.current_file_label.setText(f"Classifying {LONG_NAME} (3 of 12): tile 14 of 96, streamed from disk")
        counted["running"] = self.assert_no_label_cut(dock, "panel_running", 8)
        # The status names the engine and the device, and nothing else of the model.
        running = QTextDocumentFragmentText(dock.model_label.text())
        self.assertIn("Running · NVIDIA GPU engine on GPU (CUDA)", running)
        self.assertNotRegex(running, r"[0-9] ?cm|engine \(")
        # The name of the file is longer than the line: the panel is no wider for it.
        self.assertGreater(dock.fontMetrics().horizontalAdvance(LONG_NAME), dock.current_file_label.width())
        self.assertEqual(dock.width(), self.width)
        self.end_run()
        dock.set_classifier("railway")
        self.assertTrue(dock.lock_overlay.isVisible())
        counted["lock screen"] = self.assert_no_label_cut(dock, "panel_lock_screen", 6)
        dock.set_classifier("airborne")
        print(f"MEASURE classification panel at {dock.width()} px, labels checked: {counted}", flush=True)

    def test_6_lines_of_the_tool_panels(self):
        counted = {}
        for key, title, *_rest in base.plugin_module.TOOLS:
            tool = self.plugin.tool_docks.get(key) or self.plugin._create_tool_dock(key)
            tool.setFloating(True)
            tool.show()
            width = narrowest(tool, 900)
            self.assertEqual(width, tool.minimumWidth(), title)
            for state, (text, colour) in {
                    "failed": (f"The run failed: {WINDOWS_PATH} cannot be written. {LONG_NAME} in the output "
                               "folder cannot be replaced: it is in use, most likely by its layers loaded in "
                               "QGIS.", "#c62828"),
                    "warnings": ("Finished in 3 min 12 s with 4 warning(s): read the log of the panel before "
                                 "using the result.", "#b26a00"),
                    "done": ("Finished in 3 min 12 s. Buildings: 1,242; flagged for review: 87.", "#2e7d32"),
                    "ready": ("Ready", None)}.items():
                tool._set_status(text, colour)
                counted[f"{key} {state}"] = self.assert_no_label_cut(tool, f"tool_{key}_{state}", 4)
                self.assertEqual(tool.width(), width)
            tool.hide()
        print(f"MEASURE tool panels at their narrowest width, labels checked: {counted}", flush=True)

    SETUP_FAILED = ("Installation failed: no internet connection, or the package index cannot be reached "
                    "from this network. Check the connection and the proxy of QGIS, then click Reinstall "
                    "Dependencies.")

    def setup_panel(self, gpu=None):
        """The real Setup panel, floating, with the GPU detection answering
        ``gpu`` (None: no NVIDIA GPU) instead of asking the computer."""
        dialogs = base.module("dialogs.deps_install_dialog")
        venv = base.module("utils.venv_manager")
        answer = (True, gpu) if gpu else (False, {})
        with patch.object(venv, "detect_nvidia_gpu", return_value=answer):
            setup = dialogs.DepsInstallDockWidget(self.iface.window)
            setup._gpu_probe.wait(10000)
        settle()
        self.iface.window.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, setup)
        setup.setFloating(True)
        setup.show()
        self.addCleanup(setup.deleteLater)
        self.addCleanup(setup.hide)
        settle()
        return dialogs, setup

    def assert_setup_readable(self, setup, name, width, height, at_least):
        """At ``width`` x ``height`` (or the narrowest the panel allows):
        every text has the height its lines need at the width it is given,
        none is cut on the side, and the whole of each can be brought into
        view by scrolling the panel."""
        # The narrowest width can move by a few pixels once the lines have
        # wrapped again at the new width: asked until it holds.
        low = narrowest(setup, height)
        for _ in range(4):
            again = narrowest(setup, height)
            if again == low:
                break
            low = again
        setup.resize(width, height)
        settle()
        self.assertEqual(setup.width(), max(width, low), name)
        self.assertEqual(setup.height(), height, name)
        looked_at = self.assert_no_label_cut(setup, name, at_least)
        problems = unreachable_texts(setup)
        self.assertEqual(problems, [], f"{name} at {setup.width()} x {setup.height()} px")
        return setup.width(), looked_at

    def test_7_lines_of_the_setup_panel(self):
        """The Setup panel in every state, at its narrowest width, at 201 and
        257 px (the widths of the review of 1.4.0, where the Welcome text was
        given 370 px of the 410 px it needed after a failed setup), and lower
        than its content."""
        dialogs, setup = self.setup_panel()
        widths = (1, 201, 257)
        sizes = [(width, 800) for width in widths] + [(257, 420)]
        counted = {}

        def check(state, at_least):
            for width, height in sizes:
                shown, looked_at = self.assert_setup_readable(
                    setup, f"setup_{state}_{width}x{height}", width, height, at_least)
                counted[f"{state} {shown}x{height}"] = looked_at

        setup.show_install_ui()
        check("install", 4)
        setup.show_progress_ui()
        setup.set_progress(40, "Downloading https://download.example.org/whl/cu126/torch-2.6.0%2Bcu126-"
                               "cp312-cp312-win_amd64.whl.metadata (27 kB)")
        check("installing", 4)
        setup.show_complete_ui(False, self.SETUP_FAILED)
        self.assertFalse(setup.reinstall_button.isHidden())
        check("failed", 5)
        setup.show_complete_ui(True, "Dependencies installed.")
        check("done", 5)
        # An environment of an older version: the longer text of a reinstall,
        # then a failure of that reinstall.
        with patch.object(dialogs, "setup_state", return_value="older"):
            setup.show_install_ui()
        self.assertEqual(setup.welcome_group.title(), "Install again")
        check("install_again", 4)
        setup.show_progress_ui()
        setup.show_complete_ui(False, self.SETUP_FAILED)
        check("install_again_failed", 5)
        print(f"MEASURE Setup panel (width x height px), labels checked: {counted}", flush=True)

    def test_7b_lines_of_the_setup_panel_with_a_gpu(self):
        """With an NVIDIA GPU the panel shows the CPU choice and, after a
        failed GPU setup, the CPU retry button: the panel grows as wide as
        they need, and every text stays readable."""
        _dialogs, setup = self.setup_panel({"name": "NVIDIA GeForce RTX 4090 Laptop GPU with a long name",
                                            "memory_mb": 16376, "driver_version": "580.88"})
        self.assertTrue(setup.cpu_only.isVisibleTo(setup))
        counted = {}
        for state in ("install", "failed"):
            if state == "failed":
                setup.show_progress_ui()
                setup.show_complete_ui(False, self.SETUP_FAILED)
                self.assertTrue(setup.cpu_retry_button.isVisibleTo(setup))
            for width, height in ((1, 800), (201, 800), (257, 800), (257, 420)):
                shown, looked_at = self.assert_setup_readable(
                    setup, f"setup_gpu_{state}_{width}x{height}", width, height, 4)
                counted[f"{state} {shown}x{height}"] = looked_at
                # The buttons and the CPU choice are not cut on the side either.
                for widget in (setup.cpu_only, setup.install_button, setup.reinstall_button,
                               setup.cpu_retry_button):
                    if widget.isVisibleTo(setup):
                        area = _scroll_area_of(widget, setup)
                        if area is not None:
                            area.ensureWidgetVisible(widget, 0, 0)
                            settle(2)
                        self.assertGreaterEqual(widget.width(), widget.minimumSizeHint().width(),
                                                widget.text())
                        self.assertEqual(widget.visibleRegion().boundingRect().width(), widget.width(),
                                         widget.text())
                for area in setup.findChildren(QScrollArea):
                    area.verticalScrollBar().setValue(0)
        print(f"MEASURE Setup panel with a GPU (width x height px), labels checked: {counted}", flush=True)

    def test_8_lines_of_the_licence_window(self):
        window = base.module("dialogs.licence_dialog").LicenceDialog(self.iface.window)
        self.addCleanup(window.deleteLater)
        window.show()
        settle()
        narrowest(window, window.height())
        self.assertEqual(window.width(), window.minimumWidth())
        counted = {}
        counted["a key"] = self.assert_no_label_cut(window, "licence_window", 5)
        window._say("This key is already active on 2 computers, the number its licence allows. Free a place "
                    "from one of them (Remove from this computer, in this window on that computer), or use "
                    "\"Free the places of my other computers\" below, then activate the key again here.")
        settle()
        narrowest(window, window.height())
        counted["a refusal"] = self.assert_no_label_cut(window, "licence_window_refusal", 6)
        self.assertTrue(window.message.isVisibleTo(window))
        # A damaged licence file: the window says so, with the path of the file.
        folder = WORK / "a_rather_long_folder_name_for_the_configuration_of_this_user" / "LiDAR AI Classifier"
        folder.mkdir(parents=True)
        (folder / "licence.json").write_text('{"version": 2, "licences": [{"key": "ABCD', encoding="utf-8")
        licence = base.module("utils.licence")
        with patch.dict(os.environ, {"ALC_LICENCE_STATE": str(folder / "licence.json")}):
            licence._LAST_READ.clear()
            damaged = base.module("dialogs.licence_dialog").LicenceDialog(self.iface.window)
            self.addCleanup(damaged.deleteLater)
            damaged.show()
            settle()
            narrowest(damaged, damaged.height())
            self.assertTrue(damaged.problem_label.isVisibleTo(damaged))
            self.assertIn(str(folder / "licence.json"), damaged.problem_label.text())
            counted["a damaged file"] = self.assert_no_label_cut(damaged, "licence_window_damaged_file", 4)
        licence._LAST_READ.clear()
        print(f"MEASURE licence window at {window.width()} px, labels checked: {counted}", flush=True)


if __name__ == "__main__":
    print(f"pictures of the panels: {SHOTS}", flush=True)
    outcome = unittest.main(verbosity=2, exit=False).result
    sys.stdout.flush()
    sys.stderr.flush()
    # Leave QGIS as QGIS itself does before ending the process: without
    # exitQgis(), QGIS 4 offscreen crashes in os._exit (also with 1.4.2),
    # and the crash would hide behind exit code 0.
    from qgis.core import QgsApplication as _Application
    if _Application.instance() is not None:
        _Application.exitQgis()
    os._exit(0 if outcome.wasSuccessful() else 1)
