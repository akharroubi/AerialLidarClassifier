"""Tests of the station arithmetic and of the drawing of the profile tool
(utils/profile_plan.py, utils/profile_drawing.py and the parts of
utils/profile_outputs.py that need no GDAL).

Run with any Python:
    python -m pytest tests/test_profile_plan.py
"""
import math

import pytest

from _load import load_plugin_module

plan = load_plugin_module("utils.profile_plan")
drawing = load_plugin_module("utils.profile_drawing")
outputs = load_plugin_module("utils.profile_outputs")


# ---------------------------------------------------------------------------
# Stations
# ---------------------------------------------------------------------------

def test_stations_of_a_25_m_axis_every_10_m():
    assert plan.stations_along(25.0, 10.0) == [0.0, 10.0, 20.0, 25.0]


def test_road_of_1250_m_has_126_cross_sections():
    places = plan.stations_along(1250.0, 10.0)
    assert len(places) == 126
    assert places[0] == 0.0 and places[-1] == 1250.0
    assert places[57] == 570.0                      # from its index, not by adding up


def test_the_end_of_the_axis_is_one_station_not_two():
    assert plan.stations_along(20.0, 10.0) == [0.0, 10.0, 20.0]
    assert plan.stations_along(20.0000004, 10.0) == [0.0, 10.0, 20.0000004]
    assert plan.stations_along(20.001, 10.0) == [0.0, 10.0, 20.0, 20.001]
    assert plan.stations_along(3.0, 10.0) == [0.0, 3.0]
    places = plan.stations_along(1.0, 0.1)
    assert len(places) == 11 and places[-1] == 1.0


@pytest.mark.parametrize("length, interval", [(0.0, 10.0), (-5.0, 10.0), (10.0, 0.0),
                                              (10.0, -1.0), (float("nan"), 1.0),
                                              (10.0, float("inf"))])
def test_stations_need_a_length_and_an_interval(length, interval):
    with pytest.raises(ValueError):
        plan.stations_along(length, interval)


def test_station_labels_in_metres_and_in_feet():
    assert [plan.station_label(1000.0 + place) for place in (0.0, 10.0, 20.0, 25.0)] == [
        "1+000", "1+010", "1+020", "1+025"]
    assert plan.station_label(0.0) == "0+000"
    assert plan.station_label(12345.0) == "12+345"
    assert plan.station_label(1050.0, feet=True) == "10+50"
    assert plan.station_label(50.0, feet=True) == "0+50"
    assert plan.station_label(12.345, decimals=2) == "0+012.35" or \
        plan.station_label(12.345, decimals=2) == "0+012.34"
    assert plan.station_label(999.9996, decimals=3) == "1+000.000"
    assert plan.station_label(-25.0) == "-0+025"
    assert plan.station_label(-0.0001) == "0+000"


def test_label_decimals_are_the_fewest_that_keep_the_stations():
    assert plan.label_decimals([0.0, 10.0, 25.0]) == 0
    assert plan.label_decimals([0.0, 10.0, 25.5]) == 1
    assert plan.label_decimals([0.0, 12.125]) == 3
    assert plan.label_decimals([0.0, 1036.4712]) == 3
    stations = plan.stations_along(1036.47, 10.0)
    decimals = plan.label_decimals(stations)
    labels = [plan.station_label(place, decimals=decimals) for place in stations]
    assert len(set(labels)) == len(labels) and labels[-1] == "1+036.47"


def test_ground_classes_are_read_as_written():
    assert plan.parse_classes("2") == [2]
    assert plan.parse_classes("2, 9") == [2, 9]
    assert plan.parse_classes("8-10 2") == [2, 8, 9, 10]
    for wrong in ("", "  ", "two", "2-", "5-3", "300"):
        with pytest.raises(ValueError):
            plan.parse_classes(wrong)


# ---------------------------------------------------------------------------
# The drawing
# ---------------------------------------------------------------------------

def profile(identifier="P", kind="cross", parts=None, length=10.0, origin=4.0, gaps=(),
            status="complete", base=None):
    parts = parts if parts is not None else [{
        "part": 1, "d": [0.0, 4.0, 10.0], "z": [100.0, 100.4, 101.0],
        "role": ["left_end", "axis", "right_end"]}]
    return {"id": identifier, "kind": kind, "length": length, "origin": origin, "base": base,
            "parts": parts, "gaps": [list(gap) for gap in gaps], "status": status}


def lines_of(sheet, layer):
    return [points for name, points in sheet.lines if name == layer]


def test_two_scales_on_one_sheet():
    """Lengths 1:250, heights 1:25: 10 m along and 1 m up both measure
    40 mm on the plotted sheet; along the profile the drawing keeps 10 m."""
    scales = drawing.Scales(250.0, 25.0)
    sheet = drawing.Sheet()
    result = profile(parts=[{"part": 1, "d": [0.0, 10.0], "z": [100.0, 101.0],
                             "role": ["left_end", "right_end"]}], origin=0.0)
    placed = drawing.draw_profile(sheet, 0.0, 0.0, result, scales)
    (start, end), = lines_of(sheet, drawing.TERRAIN)
    assert end[0] - start[0] == pytest.approx(10.0)             # one unit per metre
    assert end[1] - start[1] == pytest.approx(10.0)             # 1 m drawn ten times larger
    millimetre = scales.mm                                      # drawing units per sheet mm
    assert (end[0] - start[0]) / millimetre == pytest.approx(40.0)
    assert (end[1] - start[1]) / millimetre == pytest.approx(40.0)
    # Any height can be read back from the drawing with the placement.
    height = placed["reference_level"] + (end[1] - placed["y0"]) * 25.0 / 250.0
    assert height == pytest.approx(101.0)


def test_reference_level_is_round_and_under_the_profile():
    scales = drawing.Scales(100.0, 100.0)
    assert scales.reference([100.4, 101.0, 100.0]) == 99.0
    assert scales.reference([100.3]) == 100.0
    assert scales.reference([100.2]) == 99.0                    # 2.5 mm clear at least
    long = drawing.Scales(1000.0, 100.0)
    assert long.reference([47.3, 52.0]) == 47.0
    coarse = drawing.Scales(5000.0, 5000.0)
    assert coarse.reference([123.0]) == 100.0                   # steps of 50 at this scale
    assert coarse.reference([160.0]) == 100.0 and coarse.reference([163.0]) == 150.0


def test_drawing_in_feet_uses_feet_for_the_sheet_sizes():
    metres = drawing.Scales(100.0, 100.0)
    feet = drawing.Scales(100.0, 100.0, unit_m=0.3048)
    assert metres.mm == pytest.approx(0.1)
    assert feet.mm == pytest.approx(0.1 / 0.3048)               # one sheet mm, in feet


def test_heights_in_another_unit_than_the_lengths_keep_true_slopes():
    """Lengths in US survey feet, heights in metres: 1 m up is drawn as
    3.2808 ft, so the slope on the sheet is the slope on the ground."""
    foot = 1200.0 / 3937.0
    scales = drawing.Scales(100.0, 100.0, unit_m=foot, height_factor=1.0 / foot)
    sheet = drawing.Sheet()
    result = profile(parts=[{"part": 1, "d": [0.0, 10.0], "z": [20.0, 21.0],
                             "role": ["left_end", "right_end"]}], origin=0.0)
    drawing.draw_profile(sheet, 0.0, 0.0, result, scales)
    (start, end), = lines_of(sheet, drawing.TERRAIN)
    assert end[1] - start[1] == pytest.approx(1.0 / foot)


def test_depths_are_drawn_downwards():
    scales = drawing.Scales(100.0, 100.0, height_factor=-1.0)
    sheet = drawing.Sheet()
    result = profile(parts=[{"part": 1, "d": [0.0, 10.0], "z": [5.0, 8.0],
                             "role": ["left_end", "right_end"]}], origin=0.0)
    placed = drawing.draw_profile(sheet, 0.0, 0.0, result, scales)
    (start, end), = lines_of(sheet, drawing.TERRAIN)
    assert end[1] < start[1]                                    # deeper is lower
    assert min(start[1], end[1]) > placed["y0"]                 # and above the reference line
    assert placed["reference_level"] >= 8.0


def test_a_gap_is_not_drawn_across():
    parts = [{"part": 1, "d": [0.0, 3.0], "z": [100.0, 100.3], "role": ["start", "gap_edge"]},
             {"part": 2, "d": [7.0, 10.0], "z": [100.7, 101.0], "role": ["gap_edge", "end"]}]
    result = profile(kind="line", parts=parts, gaps=[(3.0, 7.0)], status="partial", origin=0.0)
    sheet = drawing.Sheet()
    drawing.draw_profile(sheet, 0.0, 0.0, result, drawing.Scales(100.0, 100.0))
    terrain = lines_of(sheet, drawing.TERRAIN)
    assert len(terrain) == 2
    for points in terrain:
        xs = [x for x, _y in points]
        assert max(xs) <= 3.0 or min(xs) >= 7.0
    (gap,) = lines_of(sheet, drawing.GAPS)
    assert [x for x, _y in gap] == [3.0, 7.0]
    texts = [item[3] for item in sheet.texts]
    assert any("ground missing" in text for text in texts)      # in the title
    assert "no ground" in texts                                 # in the gap
    # The four ends are figured: heights and distances.
    figures = [item[3] for item in sheet.texts if item[0] == drawing.LABELS]
    for expected in ("100.00", "100.30", "100.70", "101.00", "0.00", "3.00", "7.00", "10.00"):
        assert expected in figures


def test_profile_without_ground_keeps_its_place_and_says_so():
    result = profile(parts=[], gaps=[(0.0, 10.0)], status="empty")
    sheet = drawing.Sheet()
    placed = drawing.draw_profile(sheet, 5.0, -3.0, result, drawing.Scales(100.0, 100.0))
    assert lines_of(sheet, drawing.TERRAIN) == []
    assert any("no ground" in item[3] for item in sheet.texts)
    assert placed["top"] > placed["bottom"]


def test_cross_section_is_figured_with_signed_offsets_and_its_axis():
    sheet = drawing.Sheet()
    drawing.draw_profile(sheet, 0.0, 0.0, profile(), drawing.Scales(100.0, 100.0))
    figures = [item[3] for item in sheet.texts if item[0] == drawing.LABELS]
    assert {"-4.00", "0.00", "6.00"} <= set(figures)
    assert {"100.00", "100.40", "101.00"} <= set(figures)
    (axis,) = lines_of(sheet, drawing.AXIS)
    assert [x for x, _y in axis] == [4.0, 4.0]
    names = [item[3] for item in sheet.texts if item[0] == drawing.TITLES]
    assert "Offset" in names and "Height" in names and "Ref. 99.00" in names


def test_long_profile_is_figured_at_its_stations():
    d = [0.0, 3.3, 10.0, 14.2, 20.0]
    parts = [{"part": 1, "d": d, "z": [10.0, 10.2, 10.5, 10.1, 10.4],
              "role": ["station", "break", "station", "break", "station"]}]
    result = profile("A1 long profile", "long", parts, length=20.0, origin=0.0, base=1000.0)
    sheet = drawing.Sheet()
    drawing.draw_profile(sheet, 0.0, 0.0, result, drawing.Scales(1000.0, 100.0))
    figures = [item[3] for item in sheet.texts if item[0] == drawing.LABELS]
    assert {"1000.00", "1010.00", "1020.00"} <= set(figures)
    assert "1003.30" not in figures                              # a break, not a station
    (terrain,) = lines_of(sheet, drawing.TERRAIN)
    assert len(terrain) == 5                                     # the line keeps its breaks
    assert "Station" in [item[3] for item in sheet.texts if item[0] == drawing.TITLES]


def test_figures_too_close_to_each_other_are_left_out_but_never_the_ends():
    d = [0.0, 0.01, 0.02, 0.03, 5.0, 10.0]
    parts = [{"part": 1, "d": d, "z": [1.0, 1.1, 1.2, 1.3, 1.4, 1.5],
              "role": ["left_end", "break", "break", "break", "axis", "right_end"]}]
    result = profile(parts=parts, origin=5.0)
    sheet = drawing.Sheet()
    scales = drawing.Scales(100.0, 100.0)
    drawing.draw_profile(sheet, 0.0, 0.0, result, scales)
    heights = [item for item in sheet.texts if item[0] == drawing.LABELS
               and item[2] == pytest.approx(-0.5 * drawing.BAND_MM * scales.mm)]
    assert [item[3] for item in heights] == ["1.00", "1.40", "1.50"]
    xs = sorted(item[1] for item in heights)
    assert min(b - a for a, b in zip(xs, xs[1:])) >= drawing.LABEL_SPACING * 2.5 * scales.mm


def test_layout_places_every_profile_without_overlap():
    results = [profile("A1 long profile", "long", [{
        "part": 1, "d": [0.0, 100.0], "z": [50.0, 53.0], "role": ["station", "station"]}],
        length=100.0, origin=0.0, base=0.0)]
    for number in range(11):
        results.append(profile(f"A1 0+{number * 10:03d}"))
    results.append(profile("A1 0+110", parts=[], gaps=[(0.0, 10.0)], status="empty"))
    sheet, placements = drawing.layout(results, drawing.Scales(100.0, 100.0),
                                       drawing.Scales(1000.0, 100.0), note="test")
    assert [placed["id"] for placed in placements] == [result["id"] for result in results]
    boxes = [(p["left"], p["bottom"], p["right"], p["top"]) for p in placements]
    for index, first in enumerate(boxes):
        assert first[2] > first[0] and first[3] > first[1]
        for second in boxes[index + 1:]:
            apart = (first[2] <= second[0] + 1e-9 or second[2] <= first[0] + 1e-9
                     or first[3] <= second[1] + 1e-9 or second[3] <= first[1] + 1e-9)
            assert apart, (first, second)
    assert placements[0]["scale_lengths"] == 1000.0 and placements[1]["scale_lengths"] == 100.0
    assert len(lines_of(sheet, drawing.TERRAIN)) == 12           # the empty one has none
    assert all(math.isfinite(value) for value in sheet.bounds())
    assert any(item[3] == "test" for item in sheet.texts)


def test_layout_of_lines_as_drawn_only():
    results = [profile(f"S{number}", "line", origin=0.0) for number in range(1, 4)]
    _sheet, placements = drawing.layout(results, drawing.Scales(100.0, 100.0),
                                        drawing.Scales(200.0, 100.0))
    tops = [placed["top"] for placed in placements]
    assert tops == sorted(tops, reverse=True)                    # one under the other
    assert all(placed["scale_lengths"] == 200.0 for placed in placements)


def test_nice_steps():
    assert [drawing.nice_step(value) for value in (0.3, 1.0, 1.2, 2.0, 3.0, 7.0, 10.0, 49.0)] == [
        0.5, 1.0, 2.0, 2.0, 5.0, 10.0, 10.0, 50.0]


# ---------------------------------------------------------------------------
# Parts of the output writers that need no GDAL
# ---------------------------------------------------------------------------

def test_part_of_a_path_between_two_distances():
    path = [[0.0, 0.0], [3.0, 0.0], [3.0, 4.0]]
    assert outputs.sub_path(path, 1.0, 2.0) == [(1.0, 0.0), (2.0, 0.0)]
    assert outputs.sub_path(path, 2.0, 5.0) == [(2.0, 0.0), (3.0, 0.0), (3.0, 2.0)]
    assert outputs.sub_path(path, 0.0, 7.0) == [(0.0, 0.0), (3.0, 0.0), (3.0, 4.0)]
    assert outputs.sub_path(path, 3.0, 7.0) == [(3.0, 0.0), (3.0, 4.0)]


def test_distances_are_shown_as_the_tables_show_them():
    cross = {"kind": "cross", "origin": 15.0, "base": None}
    long = {"kind": "long", "origin": 0.0, "base": 1000.0}
    drawn = {"kind": "line", "origin": 0.0, "base": None}
    assert outputs.abscissa(cross, 21.2) == pytest.approx(6.2)
    assert outputs.abscissa(cross, 0.0) == pytest.approx(-15.0)
    assert outputs.abscissa(long, 320.0) == pytest.approx(1320.0)
    assert outputs.abscissa(drawn, 7.5) == 7.5


def test_note_of_a_profile():
    assert outputs.profile_note({"notes": [], "over_limit": False}) == ""
    assert outputs.profile_note({"notes": ["crosses the next section"], "over_limit": True,
                                 "vertices": 38}, 25) == (
        "crosses the next section; needs 38 points (limit 25)")


def test_text_of_a_label_is_escaped_for_the_drawing():
    style = outputs._label_style('RD"01\\a', 0.25, 90.0, drawing.CENTRE)
    assert style == 'LABEL(f:"Arial",t:"RD\\"01\\\\a",s:0.25g,p:5,a:90)'
    assert outputs._label_style("x", 1.0, 0.0, drawing.LEFT) == 'LABEL(f:"Arial",t:"x",s:1g,p:1)'
