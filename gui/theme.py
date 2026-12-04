"""Colours the plugin chooses itself, readable under every QGIS theme.

Most of the plugin's text is plain text in the colours of the QGIS theme
and needs nothing. This module is for the rest:

- the lock screen of a members' classifier (``card_colours``): its card,
  veil, text, padlock, button and link are all drawn from one pair of
  colours, the ink of the plugin's icons and its paper, so the contrast
  between them is the same in every theme;
- muted text (``set_muted``) and coloured status text (``set_tone``: the
  green, amber and red of the panels) placed on the theme's own
  background. A QGIS UI theme (Settings > Options > General) styles the
  panels with a style sheet, and the palette then no longer says what the
  background of a panel is: ``surface`` reads both the text colour and
  the background from that style sheet, and from the palette when there is
  none. A colour that would not be readable there is moved towards the
  text colour (lighter on a dark theme, darker on a light one) until it
  is; a theme whose own text has less contrast than ``MIN_CONTRAST`` gets
  its own text colour.

Widgets given a colour here are remembered, and coloured again when the
theme changes while QGIS runs (``refresh``; a hidden window receives the
palette and style events of the application).
"""
import logging
import re
import weakref

from qgis.PyQt.QtCore import QEvent, QThread, QTimer, Qt
from qgis.PyQt.QtGui import QColor, QPalette
from qgis.PyQt.QtWidgets import QApplication, QWidget

_LOG = logging.getLogger(__name__)

# The contrast asked of text against its background (WCAG 2, level AA).
MIN_CONTRAST = 4.5
# Paper of the lock screen under the dark ink (the light ink lies on the dark ink).
_WHITE = "#FFFFFF"
_MUTED_STRENGTH = 0.65


def luminance(colour) -> float:
    """Relative luminance of a colour (WCAG 2)."""
    colour = QColor(colour)

    def linear(value):
        value = value / 255.0
        return value / 12.92 if value <= 0.03928 else ((value + 0.055) / 1.055) ** 2.4
    return (0.2126 * linear(colour.red()) + 0.7152 * linear(colour.green())
            + 0.0722 * linear(colour.blue()))


def contrast(first, second) -> float:
    """Contrast ratio of two colours, from 1 (the same) to 21 (black on white)."""
    one, two = luminance(first), luminance(second)
    return (max(one, two) + 0.05) / (min(one, two) + 0.05)


def card_colours():
    """(ink, paper) of the lock screen: the ink of the plugin's icons for the
    theme, on white when that ink is the dark one and on the dark ink when
    it is the light one. Both come from gui.icons, so the lock screen and
    the icons always agree, and their contrast does not depend on what a
    theme does to the palette or to the style of the panels."""
    from . import icons
    ink = QColor(icons.ink())
    dark_ink = ink.lightness() < 128
    return ink, QColor(_WHITE if dark_ink else icons._INK)


# ---- what the theme gives plain text on a panel ---------------------------
_RULE = re.compile(r"([^{}]+)\{([^{}]*)\}")
_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
_parsed = {"sheet": None, "found": None}


def _colour_of(text):
    """The colour a style sheet value names; None for a gradient or anything else."""
    text = str(text or "").strip().rstrip(";").strip()
    match = re.fullmatch(r"rgba?\(([^)]*)\)", text, re.IGNORECASE)
    if match:
        parts = [part.strip() for part in match.group(1).split(",")]
        try:
            red, green, blue = (int(float(part)) for part in parts[:3])
        except ValueError:
            return None
        return QColor(red, green, blue)
    if not re.fullmatch(r"#[0-9a-fA-F]{3,8}|[a-zA-Z]+", text):
        return None
    colour = QColor(text)
    return colour if colour.isValid() and colour.alpha() == 255 else None


def _from_style_sheet(sheet):
    """(text colour, background) a style sheet gives the panels and windows:
    the last rule that names QDockWidget or QDialog with a plain background,
    and the last text colour given to QLabel. None when it gives none."""
    paper = ink = label = None
    for selectors, body in _RULE.findall(_COMMENT.sub("", sheet)):
        names = {name.strip() for name in selectors.split(",")}
        declared = {}
        for declaration in body.split(";"):
            name, _colon, value = declaration.partition(":")
            if _colon:
                declared[name.strip().lower()] = value.strip()
        if names & {"QDockWidget", "QDialog"}:
            found = _colour_of(declared.get("background-color") or declared.get("background"))
            if found is not None:
                paper = found
                ink = _colour_of(declared.get("color")) or ink
        if "QLabel" in names:
            label = _colour_of(declared.get("color")) or label
    if paper is None:
        return None
    return (label or ink), paper


def surface():
    """(ink, paper): the colour of plain text on a panel or a window of the
    plugin, and the background behind it, as the theme draws them now."""
    app = QApplication.instance()
    palette = app.palette() if app is not None else QPalette()
    ink = palette.color(QPalette.ColorRole.WindowText)
    paper = palette.color(QPalette.ColorRole.Window)
    sheet = app.styleSheet() if app is not None else ""
    if sheet:
        if _parsed["sheet"] != sheet:
            try:
                found = _from_style_sheet(sheet)
            except Exception:
                _LOG.debug("The style sheet of the theme was not understood", exc_info=True)
                found = None
            _parsed.update(sheet=sheet, found=found)
        if _parsed["found"] is not None:
            styled_ink, paper = _parsed["found"]
            ink = styled_ink or ink
    return QColor(ink), QColor(paper)


def _target(ink, paper, minimum):
    """The contrast to reach: ``minimum``, or what the theme gives its own
    text when that is less (nothing can be asked beyond the text colour)."""
    return min(float(minimum), contrast(ink, paper))


def _mixed(ink, paper, strength):
    return QColor(*(int(round(over * strength + under * (1.0 - strength)))
                    for over, under in ((ink.red(), paper.red()), (ink.green(), paper.green()),
                                        (ink.blue(), paper.blue()))))


def muted(ink=None, paper=None, minimum=MIN_CONTRAST) -> QColor:
    """Secondary text: the text colour let through at 65 % over the
    background, or as much more as it takes to stay readable."""
    if ink is None or paper is None:
        ink, paper = surface()
    ink, paper = QColor(ink), QColor(paper)
    target = _target(ink, paper, minimum)
    strength = _MUTED_STRENGTH
    while strength < 1.0 and contrast(_mixed(ink, paper, strength), paper) < target:
        strength = min(1.0, strength + 0.05)
    return _mixed(ink, paper, strength)


def tone(colour, ink=None, paper=None, minimum=MIN_CONTRAST) -> QColor:
    """``colour`` (a status colour, a link colour) as it can be read on the
    background: itself when its contrast is enough, else the same hue made
    lighter or darker, towards the text colour, until it is. The text
    colour itself when no shade of it is enough."""
    if ink is None or paper is None:
        ink, paper = surface()
    colour, ink, paper = QColor(colour), QColor(ink), QColor(paper)
    target = _target(ink, paper, minimum) - 0.005
    if contrast(colour, paper) >= target:
        return colour
    hue, saturation, lightness, _alpha = colour.getHslF()
    end = 1.0 if luminance(ink) > luminance(paper) else 0.0
    best = None
    for step in range(1, 41):
        shade = QColor.fromHslF(max(0.0, hue), saturation,
                                lightness + (end - lightness) * step / 40.0)
        if contrast(shade, paper) >= target:
            best = shade
            break
    return best if best is not None else ink


def readable(colour) -> str:
    """``tone(colour)`` on a panel, as "#rrggbb" (for rich text)."""
    return tone(colour).name()


# ---- widgets coloured here follow the theme --------------------------------
_styled = weakref.WeakKeyDictionary()      # widget -> (kind, colour, extra style)
_listeners = []                            # weak references to bound methods
_watcher = None


def _apply(widget, kind, colour, extra):
    if kind == "muted":
        shade = muted()
    elif kind == "tone":
        shade = tone(colour)
    else:                                   # "links": the links of a rich-text label
        palette = QPalette(widget.palette())
        base = QApplication.instance().palette().color(QPalette.ColorRole.Link)
        shade = tone(base)
        for role in (QPalette.ColorRole.Link, QPalette.ColorRole.LinkVisited):
            palette.setColor(role, shade)
        widget.setPalette(palette)
        return
    sheet = f"color: {shade.name()};{extra}"
    if widget.styleSheet() != sheet:
        widget.setStyleSheet(sheet)


def _remember(widget, kind, colour=None, extra=""):
    _styled[widget] = (kind, colour, extra)
    _watch()
    _apply(widget, kind, colour, extra)


def set_muted(widget, extra: str = "") -> None:
    """Give ``widget`` the muted text colour, now and after every theme change."""
    _remember(widget, "muted", None, extra)


def set_tone(widget, colour, extra: str = "") -> None:
    """Give ``widget`` the status colour ``colour`` ("#rrggbb"), made readable
    on the theme, now and after every theme change. ``extra``: more style
    ("font-weight: bold;")."""
    _remember(widget, "tone", colour, extra)


def set_links(widget) -> None:
    """Give the links of the rich-text label ``widget`` a readable colour."""
    _remember(widget, "links")


def clear(widget) -> None:
    """Back to the plain text colour of the theme."""
    _styled.pop(widget, None)
    if widget.styleSheet():
        widget.setStyleSheet("")


def on_change(method) -> None:
    """Call the bound method ``method()`` after every theme change, for as
    long as its object lives."""
    _listeners.append(weakref.WeakMethod(method))
    _watch()


def refresh() -> None:
    """The theme changed: colour again every widget coloured here, then tell
    the listeners."""
    for widget, (kind, colour, extra) in list(_styled.items()):
        try:
            _apply(widget, kind, colour, extra)
        except RuntimeError:                # deleted on the Qt side
            _styled.pop(widget, None)
    for reference in list(_listeners):
        method = reference()
        if method is None:
            _listeners.remove(reference)
            continue
        try:
            method()
        except RuntimeError:
            _listeners.remove(reference)
        except Exception:
            _LOG.debug("A theme listener failed", exc_info=True)


_THEME_EVENTS = tuple(
    getattr(QEvent.Type, name) for name in
    ("PaletteChange", "ApplicationPaletteChange", "StyleChange", "ThemeChange")
    if hasattr(QEvent.Type, name)
)


class _Watcher(QWidget):
    """A window that is never shown: Qt sends it the palette and style events
    of the application. A theme change sends several; they are answered
    once, when Qt is back in its event loop."""

    def __init__(self):
        super().__init__()
        self.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
        self.hide()
        self._pending = False

    def event(self, event):
        if event.type() in _THEME_EVENTS and not self._pending:
            self._pending = True
            QTimer.singleShot(0, self._answer)
        return super().event(event)

    def _answer(self):
        self._pending = False
        refresh()


def _watch():
    global _watcher
    application = QApplication.instance()
    if _watcher is not None or application is None:
        return
    # A window may only be made in the thread of the application: from any
    # other thread (a task), no watcher is made; the next call from the
    # interface makes it.
    if QThread.currentThread() != application.thread():
        _LOG.debug("Theme colours asked outside the interface thread; no watcher made")
        return
    _watcher = _Watcher()


def shutdown() -> None:
    """The plugin is unloaded: the hidden window that watches the theme goes
    (a new one is made when something is coloured again). What was
    remembered is held weakly and goes with its widgets."""
    global _watcher
    watcher, _watcher = _watcher, None
    if watcher is not None:
        try:
            watcher.deleteLater()
        except RuntimeError:
            _LOG.debug("The theme watcher no longer exists", exc_info=True)
