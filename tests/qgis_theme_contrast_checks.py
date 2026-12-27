"""The plugin's windows are readable under every QGIS theme.

Run with QGIS's Python (python-qgis-ltr.bat on QGIS 3, python-qgis.bat on
QGIS 4).

Settings > Options > General > UI Theme offers "default", "Night Mapping"
and "Blend of Gray". The last two style QGIS with a style sheet and a
palette that do not say the same thing (the palette of Blend of Gray names
a dark window, its style sheet draws the panels in a middle grey with
near-black text). A plugin that takes one colour from the palette and
leaves the other to the theme gets dark text on a dark card.

Each check starts a QGIS of its own (another process of this Python, since
a theme is chosen at start) in one theme, builds the real windows of the
plugin, renders them, and measures every text against the background it is
drawn on, from the pixels: the classification panel (idle, with the lock
screen of a members' classifier, and with the warning of a run in
progress), the access notice, the Setup panel, the licence window, the
About window, a tool panel with its status line and log, the cohort card.
Then the theme is changed without a restart, as the Options window does,
and everything is measured again.

What is asked (contrast ratio of WCAG 2):

- the lock screen (card, title, line, button, link): at least 7, and its
  padlock at least 3 (a drawing, not text);
- every other text: at least 4.5, or what the theme gives its own text on
  that background when that is less. Blend of Gray draws its own text at
  4.0 on its panels, and both dark themes draw the text of their buttons
  below 4.5: the plugin's text is then asked to be as readable as the
  theme's, measured on a plain label and plain controls in the same window.

Widgets of QGIS itself placed in the plugin's windows (file fields, layer
lists) are QGIS's and are not measured. The message of the panel's bar is
the plugin's text on the colour QGIS gives a warning: at least 4.5.

The pictures of every window in every state are written to the folder
named by ALC_THEME_SHOTS (a temporary folder otherwise; its name is
printed).
"""
import json
import os
import sys
from pathlib import Path

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS))
TEXT_MINIMUM = 4.5
CARD_MINIMUM = 7.0
DRAWING_MINIMUM = 3.0
TOLERANCE = 0.25          # the edges of small letters are blended with the background
DARK = "dark-palette"     # the default theme on a system set to dark
LIGHT = "light-palette"


def child(arguments):
    """One QGIS: the first theme at start, the others without a restart.
    Prints one line "ROW {json}" per text measured."""
    # QGIS first: on QGIS 4 for Windows its libraries must be loaded before
    # Python's own ssl module (unittest.mock imports it through asyncio).
    import qgis_dock_state_checks as base       # starts QGIS (offscreen)
    import collections
    import contextlib
    import re
    import time
    from unittest.mock import patch

    themes = [name.replace("_", " ") for name in arguments]
    shots = Path(os.environ["ALC_THEME_SHOTS"])
    tag = os.environ.get("ALC_THEME_TAG", "")
    from qgis.core import QgsApplication
    from qgis.PyQt.QtCore import QRect, Qt
    from qgis.PyQt.QtGui import QColor, QFont, QFontDatabase, QPalette
    from qgis.PyQt.QtWidgets import (
        QAbstractButton, QApplication, QCheckBox, QDialog, QLabel, QPlainTextEdit, QPushButton,
        QStyleFactory, QTextEdit, QToolButton, QVBoxLayout,
    )
    from qgis.gui import QgsCollapsibleGroupBox, QgsMessageBar

    app = base.app
    # Qt's offscreen platform has no font of its own on Windows: without one
    # no letter is drawn and nothing could be measured.
    for name in ("segoeui.ttf", "segoeuib.ttf"):
        if Path("C:/Windows/Fonts", name).is_file():
            QFontDatabase.addApplicationFont(str(Path("C:/Windows/Fonts", name)))
            app.setFont(QFont("Segoe UI", 9))
    theme = base.module("gui.theme")
    light_palette = QPalette(app.palette())

    def dark_palette():
        palette = QPalette(light_palette)
        for role, colour in ((QPalette.ColorRole.Window, "#2b2b2b"), (QPalette.ColorRole.Base, "#1e1e1e"),
                             (QPalette.ColorRole.AlternateBase, "#2b2b2b"), (QPalette.ColorRole.Button, "#3c3c3c"),
                             (QPalette.ColorRole.WindowText, "#e6e6e6"), (QPalette.ColorRole.Text, "#e6e6e6"),
                             (QPalette.ColorRole.ButtonText, "#e6e6e6"), (QPalette.ColorRole.ToolTipBase, "#3c3c3c"),
                             (QPalette.ColorRole.ToolTipText, "#e6e6e6"), (QPalette.ColorRole.Link, "#6cb4ff"),
                             (QPalette.ColorRole.PlaceholderText, "#9a9a9a")):
            palette.setColor(role, QColor(colour))
        return palette

    def apply(name, at_start):
        if name in (DARK, LIGHT):
            # The default theme: the palette of the system, no style sheet.
            app.setPalette(dark_palette() if name == DARK else light_palette)
        else:
            if at_start and name != "default":
                # As QGIS does when it starts with a UI theme.
                QApplication.setStyle(QStyleFactory.create("fusion"))
            QgsApplication.setUITheme(name)
        for _ in range(8):
            app.processEvents()

    def measure(image, rect):
        """(background, ink, contrast) of what is drawn in ``rect``: the most
        frequent colour, and the colour that stands out most from it among
        those on at least two pixels."""
        counts = collections.Counter()
        rect = rect.intersected(image.rect())
        for y in range(rect.top(), rect.bottom() + 1):
            for x in range(rect.left(), rect.right() + 1):
                counts[image.pixel(x, y) & 0xFFFFFF] += 1
        if not counts:
            return None
        paper = QColor(counts.most_common(1)[0][0])
        solid = [QColor(value) for value, count in counts.items() if count >= 2] or [paper]
        ink = max(solid, key=lambda colour: theme.contrast(colour, paper))
        return paper, ink, theme.contrast(ink, paper)

    def of_qgis(widget, surface):
        """Inside a widget of QGIS itself (a file field, a layer list)?
        Not the group boxes of QGIS, which the plugin fills with its own."""
        parent = widget.parentWidget()
        while parent is not None and parent is not surface:
            name = parent.metaObject().className()
            if (name.startswith("Qgs") and type(parent).__module__.startswith("qgis")
                    and not name.startswith(("QgsCollapsibleGroupBox", "QgsScrollArea", "QgsDockWidget"))):
                return True
            parent = parent.parentWidget()
        return False

    rows = []
    cuts = []

    def in_a_qgis_group(widget):
        return any(parent.metaObject().className().startswith("QgsCollapsibleGroupBox")
                   for parent in ancestors(widget))

    def kind_of(control):
        """The kind of control the theme draws: its class, whether it is
        flat, and whether it lies in a collapsible group of QGIS (which
        styles what is in it)."""
        flat = (isinstance(control, QToolButton) and control.autoRaise()) or (
            isinstance(control, QPushButton) and control.isFlat())
        return (type(control).__name__ + (" (flat)" if flat else "")
                + (" in a QGIS group" if in_a_qgis_group(control) else ""))

    def place(widget, surface):
        """The part of ``widget`` that is in view (a scroll area may cut it),
        in the coordinates of ``surface``; None when nothing of it is."""
        seen = widget.visibleRegion().boundingRect()
        if seen.width() < 4 or seen.height() < 4:
            return None
        return QRect(widget.mapTo(surface, seen.topLeft()), seen.size())

    def survey(state, name, surface, references):
        for _ in range(6):
            app.processEvents()
        pixmap = surface.grab()
        pixmap.save(str(shots / f"{tag}{state}_{name}.png".replace(" ", "_")))
        image = pixmap.toImage()
        ink_of_theme = theme.surface()[0]
        # The labels, the buttons, and the lines that wrap inside long words
        # (widgets.panel_messages.WrappedText: status lines, the panel's messages).
        widgets = (surface.findChildren(QLabel) + surface.findChildren(QAbstractButton)
                   + surface.findChildren(QTextEdit, "wrappedMessage"))
        for widget in widgets:
            text = widget.toPlainText() if isinstance(widget, QTextEdit) else widget.text()
            if not text or not widget.isVisibleTo(surface) or not widget.isEnabled():
                continue
            if isinstance(widget, QAbstractButton) and not widget.icon().isNull():
                continue
            if isinstance(widget, QLabel) and widget.pixmap() is not None and not widget.pixmap().isNull():
                continue
            if of_qgis(widget, surface) or place(widget, surface) is None:
                continue
            got = measure(image, place(widget, surface))
            if got is None:
                continue
            paper, ink, ratio = got
            if isinstance(widget, QTextEdit):
                # A line that wraps is shown in full under the theme too (a
                # theme gives text fields a padding and a border of its own).
                high = int(widget.document().size().height() + 0.999)
                if high > widget.viewport().height() + 1 or widget.verticalScrollBar().maximum():
                    cuts.append({"state": state, "surface": name, "text": text[:46],
                                 "text height": high, "height in view": widget.viewport().height()})
            card = any(parent.objectName() == "lockNotice" for parent in ancestors(widget))
            # Coloured by the plugin: a style of its own, or of a container of
            # the plugin (the groups of QGIS have a style too, which is QGIS's).
            styled = bool(widget.styleSheet()) or any(
                parent.styleSheet() for parent in ancestors(widget)
                if parent is not surface.window()
                and not parent.metaObject().className().startswith("QgsCollapsibleGroupBox"))
            if not any(character.isalnum() for character in text):
                # A sign, not words ("x" to close, "..." to browse): a drawing
                # when the plugin styles it, the theme's own button otherwise.
                if not styled:
                    continue
                required, what = DRAWING_MINIMUM, "sign"
            elif card:
                required, what = CARD_MINIMUM, "lock screen"
            elif any(isinstance(parent, QgsMessageBar) for parent in ancestors(widget)):
                # On the colour QGIS gives the level of the message, not on the theme's.
                required, what = TEXT_MINIMUM, "message of the panel"
            elif styled or (isinstance(widget, (QLabel, QTextEdit)) and not in_a_qgis_group(widget)):
                # Text in the theme's own colour, or coloured by the plugin.
                required = min(TEXT_MINIMUM, theme.contrast(ink_of_theme, paper))
                what = "text"
            elif isinstance(widget, (QLabel, QTextEdit)):
                # Plain text in a collapsible group of QGIS: as readable as
                # the same label in a group that holds nothing of the plugin.
                required = min(TEXT_MINIMUM, references.get("QLabel in a QGIS group", TEXT_MINIMUM))
                what = "text in a group of QGIS"
            else:
                required = min(TEXT_MINIMUM, references.get(kind_of(widget), TEXT_MINIMUM))
                what = "control of the theme"
            rows.append({"state": state, "surface": name, "what": what,
                         "text": re.sub(r"<[^>]+>", "", text).strip().replace("\n", " ")[:46],
                         "paper": paper.name(), "ink": ink.name(), "contrast": round(ratio, 2),
                         "required": round(required, 2)})
        for padlock in surface.findChildren(base.module("widgets.lock_overlay")._Padlock):
            if padlock.isVisibleTo(surface) and place(padlock, surface) is not None:
                got = measure(image, place(padlock, surface))
                rows.append({"state": state, "surface": name, "what": "padlock", "text": "(padlock)",
                             "paper": got[0].name(), "ink": got[1].name(), "contrast": round(got[2], 2),
                             "required": DRAWING_MINIMUM})
        # The links of the rich-text labels, from the colour they are drawn in.
        for label in surface.findChildren(QLabel):
            if ("<a " in label.text() and label.isVisibleTo(surface) and not of_qgis(label, surface)
                    and place(label, surface) is not None):
                got = measure(image, place(label, surface))
                link = label.palette().color(QPalette.ColorRole.Link)
                rows.append({"state": state, "surface": name, "what": "link",
                             "text": re.sub(r"<[^>]+>", "", label.text()).strip()[:46],
                             "paper": got[0].name(), "ink": link.name(),
                             "contrast": round(theme.contrast(link, got[0]), 2),
                             "required": round(min(TEXT_MINIMUM, theme.contrast(ink_of_theme, got[0])), 2)})

    def ancestors(widget):
        parent = widget.parentWidget()
        while parent is not None:
            yield parent
            parent = parent.parentWidget()

    # ---- the plugin's windows, on a licence file of the test's own ------
    licence_file = shots / f"{tag}licence.json"
    now = time.time()
    licence_file.write_text(json.dumps({"version": 2, "instance_name": "QGIS t0000001", "licences": [{
        "key": "POWER-KEY-0000-1111", "instance_id": "i-1", "status": "active",
        "expires_at": now + 200 * 86400, "entitlements": ["power_lines"], "holder": "Test Holder",
        "validated_at": now, "activated_at": now, "asked_at": now}]}), encoding="utf-8")
    os.environ["ALC_LICENCE_STATE"] = str(licence_file)
    os.environ["ALC_LICENCE_RELAY"] = "http://127.0.0.1:9"      # never contacted

    apply(themes[0], at_start=True)
    stack = contextlib.ExitStack()
    gpu = {"available": True, "backend": "cuda", "mem": 24.0, "name": "NVIDIA Test GPU"}
    stack.enter_context(patch.object(base.panel_module, "QgsSettings", base.Settings))
    stack.enter_context(patch.object(base.readiness, "litept_dependency_status", return_value=(True, "")))
    stack.enter_context(patch.object(base.panel_module.ModelManager, "is_model_available", return_value=True))
    stack.enter_context(patch.object(base.panel_module, "get_gpu_info", return_value=gpu))
    stack.enter_context(patch.object(base.tasks, "ClassificationTask", base.FakeTask))
    iface = base.Interface()
    iface.window.resize(1500, 1000)
    iface.window.show()
    plugin = base.plugin_module.AerialLidarClassifierPlugin(iface)
    plugin.initGui()
    plugin._deps_available = True
    plugin.open_classifier("airborne")
    dock = plugin.dock
    dock.setFloating(True)
    dock.resize(430, 960)
    tool = plugin._create_tool_dock("footprints")
    tool.setFloating(True)
    tool.show()
    tool.resize(430, 900)
    setup = base.module("dialogs.deps_install_dialog").DepsInstallDockWidget(iface.window)
    iface.window.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, setup)
    setup.setFloating(True)
    setup.show()
    setup.resize(430, 760)
    licence_window = base.module("dialogs.licence_dialog").LicenceDialog(iface.window)
    licence_window._say("The key is activated on this computer.")
    licence_window.show()
    about = base.module("dialogs.about_dialog").AboutDialog(iface.window)
    about.resize(600, 1500)                     # tall enough to show every block
    about.show()
    # The access notice as the plugin shows it before the environment is installed.
    notice_window = QDialog(iface.window)
    notice_layout = QVBoxLayout(notice_window)
    notice = base.module("widgets.lock_overlay").LockNotice(parent=notice_window)
    notice.set_classifier(base.registry.get_classifier("railway"))
    notice_layout.addWidget(notice, 0, Qt.AlignmentFlag.AlignHCenter)
    notice_window.show()
    # What the theme gives its own controls: nothing of the plugin in this window.
    plain = QDialog(iface.window)
    plain_layout = QVBoxLayout(plain)
    flat_button, flat_tool = QPushButton("A flat button"), QToolButton()
    flat_button.setFlat(True)
    flat_tool.setAutoRaise(True)
    for control in (QLabel("A plain label"), QPushButton("A plain button"), QToolButton(), QCheckBox("A plain box"),
                    flat_button, flat_tool):
        if isinstance(control, QToolButton):
            control.setText("A tool button")
        plain_layout.addWidget(control)
    # The same controls in a collapsible group of QGIS. After a change of
    # the system colours while QGIS runs, what is in such a group keeps the
    # earlier colours until QGIS restarts, in every window of QGIS: the
    # plugin's plain text there is asked to be as readable as this.
    group = QgsCollapsibleGroupBox("A group of QGIS")
    group_layout = QVBoxLayout(group)
    flat_button, flat_tool = QPushButton("A flat button"), QToolButton()
    flat_button.setFlat(True)
    flat_tool.setAutoRaise(True)
    for control in (QLabel("A plain label"), QPushButton("A plain button"), QToolButton(), QCheckBox("A plain box"),
                    flat_button, flat_tool):
        if isinstance(control, QToolButton):
            control.setText("A tool button")
        group_layout.addWidget(control)
    plain_layout.addWidget(group)
    plain.show()

    def references():
        for _ in range(6):
            app.processEvents()
        image = plain.grab().toImage()
        found = {}
        for control in plain.findChildren(QLabel) + plain.findChildren(QAbstractButton):
            if not control.text() or control.objectName() == "qt_spinbox_lineedit":
                continue
            if type(control).__name__ not in ("QLabel", "QPushButton", "QToolButton", "QCheckBox"):
                continue                        # the collapse button of the group
            got = measure(image, QRect(control.mapTo(plain, control.rect().topLeft()), control.size()))
            found[kind_of(control)] = got[2]
        return found

    def look(state):
        own = references()
        ink, paper = theme.surface()
        print("STATE " + json.dumps({
            "state": state, "style sheet": bool(app.styleSheet()), "theme ink": ink.name(),
            "theme paper": paper.name(), "theme text contrast": round(theme.contrast(ink, paper), 2),
            "plain controls": {name: round(value, 2) for name, value in own.items()},
            "lock screen": [colour.name() for colour in theme.card_colours()]}), flush=True)
        if not dock.isVisible():
            dock.show()
        dock.set_classifier("airborne")
        dock.files = []
        dock._check_model()
        dock._update_run_button()
        survey(state, "panel", dock, own)
        dock.set_classifier("railway")
        survey(state, "panel_lock_screen", dock, own)
        dock.set_classifier("airborne")
        # A run in progress, and a click on another classifier: the warning of the panel.
        dock.gpu_check.setChecked(True)
        dock.files = [shots / "tile.las"]
        dock.output_widget.setFilePath(str(shots))
        dock._check_model()
        dock._update_run_button()
        with patch.object(base.panel_module.QgsApplication, "taskManager", return_value=base.FakeManager()):
            dock._run()
        plugin.open_classifier("mobile_mapping")
        survey(state, "panel_running", dock, own)
        base.FakeTask.made[-1].taskTerminated.emit()
        dock.message_bar.clearWidgets()
        for text, colour in (("The run failed: the output folder cannot be written.", "#c62828"),
                             ("Finished in 12 s with 1 warning(s): read the log.", "#b26a00"),
                             ("Finished in 12 s. Buildings: 42.", "#2e7d32"), ("Ready", None)):
            tool._set_status(text, colour)
            survey(state, "tool_" + (colour or "ready").lstrip("#"), tool, own)
        # The log of the tool: one line of each kind, each measured alone.
        tool.log_button.setChecked(True)
        for kind, text in (("error", "MMMM The output folder cannot be written MMMM"),
                           ("warning", "MMMM 3 buildings have no roof points MMMM"),
                           ("info", "MMMM 42 buildings written MMMM")):
            tool.log.clear()
            tool._append(kind, text)
            for _ in range(6):
                app.processEvents()
            image = tool.grab().toImage()
            log = tool.findChild(QPlainTextEdit)
            got = measure(image, QRect(log.mapTo(tool, log.rect().topLeft()), log.size()).adjusted(4, 4, -20, -4))
            rows.append({"state": state, "surface": "tool_log", "what": "text", "text": f"log line: {kind}",
                         "paper": got[0].name(), "ink": got[1].name(), "contrast": round(got[2], 2),
                         "required": round(min(TEXT_MINIMUM, theme.contrast(
                             log.palette().color(QPalette.ColorRole.Text), got[0])), 2)})
        tool.grab().save(str(shots / f"{tag}{state}_tool_log.png".replace(" ", "_")))
        tool.log_button.setChecked(False)
        setup.show_complete_ui(False, "Installation failed: no internet connection.")
        survey(state, "setup_failed", setup, own)
        setup.show_complete_ui(True, "Dependencies installed.")
        survey(state, "setup_done", setup, own)
        setup.show_install_ui()
        survey(state, "setup", setup, own)
        licence_window._show_state()
        survey(state, "licence_window", licence_window, own)
        survey(state, "about", about, own)
        survey(state, "access_notice", notice_window, own)

    look(themes[0] + ", at start")
    for later in themes[1:]:
        apply(later, at_start=False)
        look(f"{themes[0]}, then {later} without a restart")
    for row in rows:
        print("ROW " + json.dumps(row), flush=True)
    for cut in cuts:
        print("CUT " + json.dumps(cut), flush=True)
    print("DONE", flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "--child":
    child(sys.argv[2:])

import subprocess  # noqa: E402  # nosec B404 - a test tool, not shipped in the plugin ZIP
import tempfile  # noqa: E402
import unittest  # noqa: E402

SHOTS = Path(os.environ.get("ALC_THEME_SHOTS") or tempfile.mkdtemp(prefix="alc_theme_shots_"))
SURFACES = {"panel", "panel_lock_screen", "panel_running", "tool_c62828", "tool_b26a00", "tool_2e7d32",
            "tool_ready", "tool_log", "setup", "setup_failed", "setup_done", "licence_window", "about",
            "access_notice"}


class ReadableUnderEveryTheme(unittest.TestCase):
    """Each test is one QGIS: a theme at start, then theme changes without a restart."""

    def run_qgis(self, name, *themes):
        SHOTS.mkdir(parents=True, exist_ok=True)
        environment = dict(os.environ, ALC_THEME_SHOTS=str(SHOTS), ALC_THEME_TAG=name + "__",
                           QT_QPA_PLATFORM="offscreen", PYTHONDONTWRITEBYTECODE="1")
        done = subprocess.run(  # nosec B603 - this Python, this file
            [sys.executable, str(Path(__file__).resolve()), "--child",
             *(theme.replace(" ", "_") for theme in themes)],
            env=environment, stdin=subprocess.DEVNULL, capture_output=True, timeout=900)
        output = done.stdout.decode("utf-8", "replace")
        self.assertIn("DONE", output, output[-3000:] + done.stderr.decode("utf-8", "replace")[-3000:])
        states = [json.loads(line[6:]) for line in output.splitlines() if line.startswith("STATE ")]
        cuts = [json.loads(line[4:]) for line in output.splitlines() if line.startswith("CUT ")]
        self.assertEqual(cuts, [], "a line that wraps is not shown in full")
        rows = [json.loads(line[4:]) for line in output.splitlines() if line.startswith("ROW ")]
        self.assertEqual(len(states), len(themes))
        return states, rows

    def check(self, name, *themes):
        states, rows = self.run_qgis(name, *themes)
        for state in states:
            mine = [row for row in rows if row["state"] == state["state"]]
            # Everything was drawn and measured: every window, and letters on it.
            self.assertEqual({row["surface"] for row in mine}, SURFACES, state["state"])
            self.assertGreater(len(mine), 120, state["state"])
            self.assertGreater(sum(row["contrast"] > 1.5 for row in mine), 0.9 * len(mine), state["state"])
            card = [row for row in mine if row["what"] == "lock screen"]
            # Title, line, line about the GPU, button and link, in the panel and in the access notice.
            self.assertEqual(len(card), 10, card)
            self.assertEqual(len([row for row in mine if row["what"] == "padlock"]), 2)
            # The warning of a run in progress, in the bar of the panel.
            self.assertEqual(len([row for row in mine if row["what"] == "message of the panel"]), 1)
            low = [row for row in mine if row["contrast"] < row["required"] - TOLERANCE]
            worst = min(mine, key=lambda row: row["contrast"] - row["required"])
            print(f"RESULT {state['state']}: {len(mine)} texts measured in {len(SURFACES)} windows; the "
                  f"theme draws its own text at {state['theme text contrast']} "
                  f"({state['theme ink']} on {state['theme paper']}); lock screen "
                  f"{min(row['contrast'] for row in card)} to {max(row['contrast'] for row in card)} "
                  f"({' on '.join(state['lock screen'])}); padlock "
                  f"{min(row['contrast'] for row in mine if row['what'] == 'padlock')}; lowest other text "
                  f"{min(row['contrast'] for row in mine if row['what'] not in ('lock screen', 'padlock'))}; "
                  f"closest to its minimum: {worst['contrast']} for {worst['required']} "
                  f"({worst['surface']}: {worst['text']!r}); below their minimum: {len(low)}", flush=True)
            for row in low:
                print("LOW " + json.dumps(row), flush=True)
            self.assertEqual(low, [], f"{state['state']}: not readable")
        return states, rows

    def test_1_the_default_theme_then_night_mapping_then_blend_of_gray(self):
        self.check("default_first", "default", "Night Mapping", "Blend of Gray")

    def test_2_qgis_started_in_night_mapping(self):
        self.check("night_first", "Night Mapping", "Blend of Gray")

    def test_3_qgis_started_in_blend_of_gray(self):
        states, rows = self.check("blend_first", "Blend of Gray", "Night Mapping")
        # The theme whose palette and style sheet disagree: the panels are read
        # from the style sheet (a middle grey), not from the palette (dark).
        self.assertEqual(states[0]["theme paper"], "#727272")
        self.assertTrue(states[0]["style sheet"])

    def test_4_the_default_theme_on_a_dark_system_then_a_light_one(self):
        states, rows = self.check("dark_system_first", DARK, LIGHT, DARK)
        inks = [state["lock screen"][0] for state in states]
        self.assertEqual(inks[0], inks[2])
        self.assertNotEqual(inks[0], inks[1])        # the lock screen follows the system


if __name__ == "__main__":
    print(f"pictures of the windows: {SHOTS}", flush=True)
    # QGIS is closed before the process ends (qgis_exit.py: QGIS 4 crashes otherwise).
    import qgis_exit
    qgis_exit.leave(0 if unittest.main(verbosity=2, exit=False).result.wasSuccessful() else 1)
