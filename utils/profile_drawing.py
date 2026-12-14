"""The 2D drawing of profiles and cross-sections, as lines and texts.

No QGIS and no file format here: ``layout`` turns the results of the
profile engine into a list of lines and texts in drawing coordinates,
which utils/profile_outputs.py writes as DXF. A change of scale needs the
results only, never the point cloud.

How a profile is drawn. One drawing unit is one unit of the survey (a
metre, a foot) along the profile, so lengths can be measured in the
drawing. Heights are multiplied by the ratio of the two scales (lengths
1:1000 and heights 1:100 give heights drawn ten times larger). Plotted at
the scale of the lengths, the sheet has both scales:

    x = x0 + distance
    y = y0 + (height - reference level) * scale of lengths / scale of heights

The reference level is a round height under the lowest point of the
profile; it is written at the left of the reference line and returned
with x0 and y0 for every profile, so that any height can be read back
from the drawing.

Text sizes are given in millimetres on the plotted sheet and converted to
drawing units with the scale of the lengths.
"""
import math

# Layers of the drawing.
TERRAIN, AXIS, FRAME, TICKS, LABELS, TITLES, GAPS = (
    "TERRAIN", "AXIS", "FRAME", "DROP_LINES", "LABELS", "TITLES", "NO_GROUND")
LAYERS = (TERRAIN, AXIS, FRAME, TICKS, LABELS, TITLES, GAPS)

# Sizes on the plotted sheet, in millimetres.
TEXT_MM = 2.5
TITLE_MM = 3.5
BAND_MM = 16.0            # height of one band of figures under a profile
LEFT_MM = 24.0            # room for the names of the bands
RIGHT_MM = 8.0
ABOVE_MM = 14.0           # room for the title above the highest point
BETWEEN_MM = 10.0         # between two profiles of the sheet
LABEL_SPACING = 1.5       # least distance between two figures, in text heights

# Anchors of a text: where its insertion point lies on it.
LEFT, CENTRE, RIGHT = "left", "centre", "right"


class Sheet:
    """Lines and texts of a drawing, in drawing coordinates."""

    def __init__(self):
        self.lines = []      # (layer, [(x, y), ...])
        self.texts = []      # (layer, x, y, text, height, angle in degrees, anchor)

    def line(self, layer, points):
        points = [(float(x), float(y)) for x, y in points]
        if len(points) >= 2:
            self.lines.append((layer, points))

    def text(self, layer, x, y, text, height, angle=0.0, anchor=LEFT):
        self.texts.append((layer, float(x), float(y), str(text), float(height), float(angle),
                           anchor))

    def bounds(self):
        xs = [x for _layer, points in self.lines for x, _y in points]
        ys = [y for _layer, points in self.lines for _x, y in points]
        xs += [item[1] for item in self.texts]
        ys += [item[2] for item in self.texts]
        if not xs:
            return (0.0, 0.0, 0.0, 0.0)
        return (min(xs), min(ys), max(xs), max(ys))


def nice_step(value):
    """The smallest of 1, 2, 5 times a power of ten that is not less than ``value``."""
    if not (value > 0 and math.isfinite(value)):
        return 1.0
    power = 10.0 ** math.floor(math.log10(value))
    for factor in (1.0, 2.0, 5.0, 10.0):
        if factor * power >= value * (1 - 1e-12):
            return factor * power
    return 10.0 * power


class Scales:
    """The two scales of a drawing and the units of the survey.

    ``lengths`` and ``heights``: the denominators (1000 for 1:1000).
    ``unit_m``: metres per unit of the lengths. ``height_factor``: units of
    the lengths per unit of the heights (1 when both are the same; negative
    when the heights of the survey are depths, which are drawn downwards)."""

    def __init__(self, lengths, heights, unit_m=1.0, height_factor=1.0):
        self.lengths = float(lengths)
        self.heights = float(heights)
        if not (self.lengths > 0 and self.heights > 0):
            raise ValueError("a scale must be more than zero")
        self.unit_m = float(unit_m)
        self.height_factor = float(height_factor)
        # Drawing units per millimetre on the sheet plotted at 1:lengths.
        self.mm = self.lengths / 1000.0 / self.unit_m
        # Drawing units per unit of height.
        self.rise = self.lengths / self.heights * self.height_factor

    def reference(self, heights):
        """A round level from which every height of ``heights`` is drawn
        upwards, a little above the reference line."""
        step = nice_step(10.0 * self.mm / abs(self.rise))
        if self.rise > 0:
            return math.floor((min(heights) - 0.25 * step) / step) * step
        return math.ceil((max(heights) + 0.25 * step) / step) * step


def _figure(value, decimals):
    text = f"{value:.{decimals}f}"
    return "0" + text[2:] if text.startswith("-0") and float(text) == 0 else text


def _pick_labels(places, required, spacing):
    """Indices of the places that get a figure: the required ones, then,
    from the left, every other place far enough from those already taken."""
    taken = sorted(set(required))
    chosen = set(taken)
    for index, place in enumerate(places):
        if index in chosen:
            continue
        if all(abs(place - places[other]) >= spacing for other in chosen):
            chosen.add(index)
    return sorted(chosen)


def draw_profile(sheet, x0, y0, result, scales, decimals=2, words=None):
    """Draw one profile with its left end at x0 and its reference line at
    y0. Returns what places it on the sheet: {"id", "x0", "y0",
    "reference_level", "left", "right", "bottom", "top"}."""
    words = words or {}
    mm = scales.mm
    text = TEXT_MM * mm
    band = BAND_MM * mm
    kind = result["kind"]
    length = float(result["length"])
    origin = float(result.get("origin") or 0.0) if kind == "cross" else 0.0
    base = result.get("base")
    parts = result.get("parts") or []
    heights = [z for part in parts for z in part["z"]]
    level = scales.reference(heights) if heights else 0.0

    def y_of(height):
        return y0 + (height - level) * scales.rise

    top = max([y_of(height) for height in heights], default=y0 + 20.0 * mm)
    left, right = x0, x0 + length
    # The frame: the reference line and two bands of figures under it.
    sheet.line(FRAME, [(left, y0), (right, y0)])
    sheet.line(FRAME, [(left, y0 - band), (right, y0 - band)])
    sheet.line(FRAME, [(left, y0 - 2 * band), (right, y0 - 2 * band)])
    sheet.line(FRAME, [(left, y0), (left, y0 - 2 * band)])
    sheet.line(FRAME, [(right, y0), (right, y0 - 2 * band)])
    if kind == "cross":
        second = words.get("offset", "Offset")
    elif kind == "long" and base is not None:
        second = words.get("station", "Station")
    else:
        second = words.get("distance", "Distance")
    sheet.text(TITLES, left - 2 * mm, y0 - 0.5 * band, words.get("height", "Height"), text,
               anchor=RIGHT)
    sheet.text(TITLES, left - 2 * mm, y0 - 1.5 * band, second, text, anchor=RIGHT)
    if heights:
        sheet.text(TITLES, left - 2 * mm, y0 + 1.0 * text,
                   f"{words.get('reference', 'Ref.')} {_figure(level, decimals)}", text,
                   anchor=RIGHT)
    title = str(result["id"])
    if result["status"] == "partial":
        title += "  (" + words.get("partial", "ground missing on part of it") + ")"
    elif result["status"] == "empty":
        title += "  (" + words.get("empty", "no ground") + ")"
    sheet.text(TITLES, left, top + (ABOVE_MM - TITLE_MM - 2.0) * mm, title, TITLE_MM * mm)
    if kind == "cross" and 0.0 <= origin <= length:
        sheet.line(AXIS, [(x0 + origin, y0), (x0 + origin, top + 5.0 * mm)])

    # The terrain, and its figures.
    for part in parts:
        sheet.line(TERRAIN, [(x0 + d, y_of(z)) for d, z in zip(part["d"], part["z"])])
    places, values, required = [], [], []
    for part in parts:
        for index, (d, z, role) in enumerate(zip(part["d"], part["z"], part["role"])):
            if kind == "long" and role == "break" and 0 < index < len(part["d"]) - 1:
                # A long profile is figured at its stations and at the
                # edges of its gaps; its other vertices are in the table.
                continue
            if role != "break" or index in (0, len(part["d"]) - 1):
                required.append(len(places))
            places.append(d)
            values.append(z)
    for index in _pick_labels(places, required, LABEL_SPACING * text):
        d, z = places[index], values[index]
        x = x0 + d
        sheet.line(TICKS, [(x, y_of(z)), (x, y0)])
        sheet.line(FRAME, [(x, y0), (x, y0 - 2 * band)])
        sheet.text(LABELS, x, y0 - 0.5 * band, _figure(z, decimals), text,
                   angle=90.0, anchor=CENTRE)
        along = d - origin if kind == "cross" else (d + float(base) if kind == "long"
                                                    and base is not None else d)
        sheet.text(LABELS, x, y0 - 1.5 * band, _figure(along, decimals), text,
                   angle=90.0, anchor=CENTRE)
    for start, end in result.get("gaps") or []:
        sheet.line(GAPS, [(x0 + start, y0), (x0 + end, y0)])
        if end - start >= 8.0 * text:
            sheet.text(GAPS, x0 + 0.5 * (start + end), y0 + 1.2 * text,
                       words.get("empty", "no ground"), text, anchor=CENTRE)
    return {"id": result["id"], "x0": x0, "y0": y0, "reference_level": level,
            "left": left - LEFT_MM * mm, "right": right + RIGHT_MM * mm,
            "bottom": y0 - 2 * band, "top": top + ABOVE_MM * mm}


def _block_size(result, scales):
    """(width, height above the reference line, height below it) of a profile."""
    heights = [z for part in result.get("parts") or [] for z in part["z"]]
    if heights:
        level = scales.reference(heights)
        rise = max((height - level) * scales.rise for height in heights)
    else:
        rise = 20.0 * scales.mm
    width = float(result["length"]) + (LEFT_MM + RIGHT_MM) * scales.mm
    return width, rise + ABOVE_MM * scales.mm, 2 * BAND_MM * scales.mm


def layout(results, cross_scales, long_scales, decimals=2, words=None, note=""):
    """The whole drawing: the long profiles (and the lines used as drawn)
    one under the other, then the cross-sections in rows, in the order
    given, left to right. Returns (Sheet, [placement of every profile])."""
    sheet = Sheet()
    placements = []
    cursor = 0.0                       # top of the next block; the drawing grows downwards
    singles = [result for result in results if result["kind"] != "cross"]
    crosses = [result for result in results if result["kind"] == "cross"]
    widest = 0.0
    for result in singles:
        _width, above, below = _block_size(result, long_scales)
        y0 = cursor - above
        placed = draw_profile(sheet, LEFT_MM * long_scales.mm, y0, result, long_scales,
                              decimals, words)
        placed.update(scale_lengths=long_scales.lengths, scale_heights=long_scales.heights)
        placements.append(placed)
        widest = max(widest, placed["right"])
        cursor = y0 - below - BETWEEN_MM * long_scales.mm
    if crosses:
        mm = cross_scales.mm
        sizes = [_block_size(result, cross_scales) for result in crosses]
        cell_w = max(size[0] for size in sizes) + BETWEEN_MM * mm
        above = max(size[1] for size in sizes)
        below = max(size[2] for size in sizes)
        cell_h = above + below + BETWEEN_MM * mm
        columns = max(1, int(round(math.sqrt(1.5 * len(crosses) * cell_h / cell_w))))
        if widest > 0:
            # Not wider than the long profile above when that leaves a row of some length.
            columns = min(columns, max(3, int(widest // cell_w)))
        columns = min(columns, len(crosses))
        for index, result in enumerate(crosses):
            row, column = divmod(index, columns)
            x0 = column * cell_w + LEFT_MM * mm
            y0 = cursor - row * cell_h - above
            placed = draw_profile(sheet, x0, y0, result, cross_scales, decimals, words)
            placed.update(scale_lengths=cross_scales.lengths,
                          scale_heights=cross_scales.heights)
            placements.append(placed)
    if note:
        _left, _bottom, _right, top = sheet.bounds()
        scales = long_scales if singles else cross_scales
        sheet.text(TITLES, 0.0, max(top, 0.0) + 8.0 * scales.mm, note, TEXT_MM * scales.mm)
    return sheet, placements
