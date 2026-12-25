"""The report of the "Power line clearance" tool: one HTML page.

A summary, the table of the spans, and the drawn profile of every span
where something is close or that needs a look: ground, vegetation and
buildings as their outline along the span, the conductors, the supports and
the closest places. The page stands alone (drawings are SVG inside it), can
be printed, and loads nothing from the internet.
"""
import html
import math
from datetime import datetime
from pathlib import Path

import numpy as np

from .powerline_outputs import Places, place_rows, position_text, span_rows


def nice_step(span, pixels, apart=70):
    """A round distance between grid lines about ``apart`` pixels from each other."""
    raw = span * apart / max(pixels, 1)
    if raw <= 0 or not math.isfinite(raw):
        return 1.0
    base = 10.0 ** math.floor(math.log10(raw))
    return next(base * factor for factor in (1, 2, 5, 10) if base * factor >= raw * 0.999)


WIDTH, HEIGHT, LEFT, RIGHT, TOP, BOTTOM = 960, 300, 52, 16, 18, 34
MOST_LISTED = 8                 # places of a span, besides those closer than the closest distance
MOST_DRAWN = 150                # spans with a drawing; the rest is in the table and the layers
STYLE = """
body{font:14px/1.45 "Segoe UI",Arial,sans-serif;color:#1f2937;max-width:1040px;margin:24px auto;padding:0 16px}
h1{font-size:22px;margin:0 0 4px} h2{font-size:16px;margin:28px 0 6px} .muted{color:#5b616e}
.note{border-left:4px solid #c81e1e;padding:6px 12px;background:#faf5f5;margin:14px 0}
table{border-collapse:collapse;width:100%;font-size:13px} th,td{border-bottom:1px solid #d8dbe0;padding:4px 8px;text-align:right}
th{background:#f3f4f6} th:first-child,td:first-child,.text{text-align:left}
.near{color:#c81e1e;font-weight:600} svg{width:100%;height:auto;display:block} svg text{font:12px "Segoe UI",Arial,sans-serif}
.sheet{page-break-inside:avoid} @media print{body{margin:0;max-width:none}}
"""


def _text(value):
    return html.escape(str(value), quote=True)


def _number(value, digits=1):
    return "" if value is None else f"{value:,.{digits}f}"


def _outline(u, z, length, pick, step):
    """(u, z) of the lowest, highest or middle point of every ``step`` metres."""
    if len(u) == 0:
        return []
    column = np.floor(u / step).astype(np.int64)
    out = []
    order = np.argsort(column, kind="stable")
    names, first = np.unique(column[order], return_index=True)
    for name, part in zip(names, np.split(order, first[1:])):
        at = (name + 0.5) * step
        if 0 <= at <= length:
            out.append((at, float(pick(z[part]))))
    return out


def _runs(points, gap):
    """Pieces of an outline without a hole longer than ``gap``."""
    out = []
    for point in points:
        if out and point[0] - out[-1][-1][0] <= gap:
            out[-1].append(point)
        else:
            out.append([point])
    return [run for run in out if len(run) > 1]


def profile_svg(review, span, places) -> str:
    """The profile of a span as SVG."""
    frame = review.frame(span)
    state = review.state
    classes = state["settings"]["classes"]
    points, codes = review.points_near(frame, beyond=0.0)
    paths = {k: review.path(k, frame) for k in review.members(span) if state["conductors"][k]["measured"]}
    wide = max([3.0] + [float(np.abs(p[:, 1]).max()) for p, _seen in paths.values()]) + state["settings"]["far"]
    inside = np.abs(points[:, 1]) <= wide
    points, codes = points[inside], codes[inside]
    step = max(1.0, frame.length / 400.0)

    def of(kind):
        own = np.isin(codes, classes.get(kind) or [])
        return points[own, 0], points[own, 2]

    cables = max([1.0] + [float(np.abs(p[:, 1]).max()) + 1.0 for p, _seen in paths.values()])

    def under(kind):
        own = np.isin(codes, classes.get(kind) or []) & (np.abs(points[:, 1]) <= cables)
        return points[own, 0], points[own, 2]

    ground = _outline(*of("ground"), frame.length, np.median, step)
    # Pale: up to the second distance beside the line. Full: right under it.
    shapes = [(_outline(*source(kind), frame.length, np.max, step), colour, strength)
              for kind, colour in (("vegetation", "#46965a"), ("building", "#b03c3c"))
              for source, strength in ((of, 0.16), (under, 0.5))]
    heights = [z for _u, z in ground] + [float(v) for p, _s in paths.values() for v in (p[:, 2].min(), p[:, 2].max())]
    for s in state["spans"][span]["supports"]:
        if s >= 0:
            heights.append(state["supports"][s]["top"])
    if not heights:
        return ""
    low, high = min(heights) - 1.0, max(heights) + 2.0
    f, base = places.factor, places.base

    def x(u):
        return LEFT + u / max(frame.length, 1e-6) * (WIDTH - LEFT - RIGHT)

    def y(z):
        return TOP + (high - z) / (high - low) * (HEIGHT - TOP - BOTTOM)

    def line(pairs):
        return " ".join(f"{x(u):.1f},{min(max(y(z), TOP), HEIGHT - BOTTOM):.1f}" for u, z in pairs)

    out = [f'<svg viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-label="Profile of span '
           f'{_text(state["spans"][span]["name"])}">',
           f'<rect x="{LEFT}" y="{TOP}" width="{WIDTH - LEFT - RIGHT}" height="{HEIGHT - TOP - BOTTOM}" '
           'fill="none" stroke="#c3c7ce"/>']
    for start, end, pixels, flat in ((0.0, frame.length * f, WIDTH - LEFT - RIGHT, True),
                                     ((low + base) * f, (high + base) * f, HEIGHT - TOP - BOTTOM, False)):
        size = nice_step(end - start, pixels, 90 if flat else 45)
        value = math.ceil(start / size) * size
        while value <= end + 1e-9:
            if flat:
                out.append(f'<text x="{x(value / f):.1f}" y="{HEIGHT - BOTTOM + 16}" text-anchor="middle" '
                           f'fill="#5b616e">{value:g}</text>')
            else:
                at = y(value / f - base)
                out.append(f'<line x1="{LEFT}" x2="{WIDTH - RIGHT}" y1="{at:.1f}" y2="{at:.1f}" '
                           f'stroke="#eceef1"/><text x="{LEFT - 6}" y="{at + 4:.1f}" text-anchor="end" '
                           f'fill="#5b616e">{value:g}</text>')
            value += size
    bu, bz = np.array(ground or [(0.0, low), (frame.length, low)]).T
    for tops, colour, strength in shapes:
        for run in _runs(tops, 3.0 * step):
            foot = [(u, float(np.interp(u, bu, bz))) for u, _z in reversed(run)]
            out.append(f'<polygon points="{line(run + foot)}" fill="{colour}" fill-opacity="{strength}"/>')
    for run in _runs(ground, 5.0 * step):
        out.append(f'<polyline points="{line(run)}" fill="none" stroke="#7d6a55" stroke-width="2"/>')
    for s in state["spans"][span]["supports"]:
        if s < 0:
            continue
        q = state["supports"][s]
        u = float(frame.local(np.array([q["x"], q["y"], 0.0]))[0])
        foot = q["base"] if q["base"] is not None else float(np.interp(u, bu, bz))
        out.append(f'<line x1="{x(u):.1f}" x2="{x(u):.1f}" y1="{y(q["top"]):.1f}" y2="{y(foot):.1f}" stroke="#5b616e" '
                   f'stroke-width="3"/><text x="{x(u) + (6 if u < frame.length / 2 else -6):.1f}" '
                   f'y="{y(q["top"]) - 5:.1f}" text-anchor="{"start" if u < frame.length / 2 else "end"}">'
                   f'{_text(q["name"])}</text>')
    for k, (path, seen) in paths.items():
        colour = "#c81e1e" if state["conductors"][k]["status"] == "to check" else "#1f2937"
        edges = np.flatnonzero(np.diff(seen.astype(int))) + 1
        for part in np.split(np.arange(len(seen)), edges):
            index = np.arange(max(part[0] - 1, 0), part[-1] + 1)
            dash = "" if seen[part[0]] else ' stroke-dasharray="5 4"'
            out.append(f'<polyline points="{line(path[index][:, [0, 2]])}" fill="none" stroke="{colour}" '
                       f'stroke-width="1.6"{dash}/>')
    for place in listed(review.places_of(span), lambda p: p["distance"], lambda p: p["level"])[0]:
        a, b = frame.local(np.array(place["point"])), frame.local(np.array(place["place"]))
        colour = {1: "#c81e1e", 2: "#8a7200"}.get(place["level"], "#7d6a55")
        out.append(f'<line x1="{x(a[0]):.1f}" y1="{y(a[2]):.1f}" x2="{x(b[0]):.1f}" y2="{y(b[2]):.1f}" '
                   f'stroke="{colour}" stroke-width="2.5"/><text x="{x(a[0]) + 5:.1f}" y="{y(a[2]) + 12:.1f}" '
                   f'fill="{colour}">{_number(place["distance"] * f)}</text>')
    out.append("</svg>")
    return "".join(out)


def listed(places, distance, level):
    """(the places shown for a span, how many are left out): every one closer
    than the closest distance, and the closest of the others."""
    places = sorted(places, key=distance)
    first = [p for p in places if level(p) == 1]
    others = [p for p in places if level(p) != 1]
    shown = first + others[:max(MOST_LISTED - len(first), 0)]
    return sorted(shown, key=distance), len(places) - len(shown)


def write_report(path, review, unit, title, meaning, facts, note="", cancelled=None) -> int:
    """Write the page; returns the number of drawn spans. ``facts``: (name,
    value) pairs shown under the title."""
    cancelled = cancelled or (lambda: False)
    state = review.state
    places = Places(state, unit)
    rows = list(span_rows(state, places))
    close = {}
    for _i, row in place_rows(state, places):
        close.setdefault(row["span"], []).append(row)
    others = bool(state["settings"]["classes"].get("other"))
    trees = bool(state["settings"].get("trees", True))
    near = f"{places.length(state['settings']['near']):g} {unit}"
    far = f"{places.length(state['settings']['far']):g} {unit}"
    out = ["<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"utf-8\"><title>", _text(title),
           "</title><style>", STYLE, "</style></head><body><h1>", _text(title), "</h1><p class=\"muted\">",
           _text(datetime.now().strftime("%d %B %Y, %H:%M")), "</p>",
           "<div class=\"note\">", _text(meaning), "</div>"]
    if note:
        out.append(f"<p><b>Survey:</b> {_text(note)}</p>")
    out.append("<table>" + "".join(f"<tr><td class=\"text\">{_text(name)}</td><td class=\"text\">{_text(value)}</td></tr>"
                                   for name, value in facts) + "</table>")
    searched = f"{places.length(state['settings']['search']):g} {unit}"
    out.append(f"<h2>Spans</h2><p class=\"muted\">Conductors {_text(position_text(state, unit))}. "
               f"Lengths and distances in {_text('feet' if unit == 'ft' else 'metres')}. An empty distance means "
               f"that no point of that class lies within {_text(searched)}, except for a span that is not assessed: too "
               "little was seen there, and an empty cell says nothing. Points of a class that is in none of the lists are "
               f"told up to {_text(far)} only. Of a span that is partly measured, the remark below the table says what is "
               "missing. In the "
               "drawings, dark green stands under the conductors and pale green beside them.</p><table><tr>"
               "<th>Span</th><th>Status</th><th>Length</th><th>Conductors</th><th>Lowest height</th><th>Vegetation</th>"
               f"<th>Building</th>{'<th>Other</th>' if others else ''}"
               f"<th>Places closer than {_text(near)}</th><th>closer than {_text(far)}</th>"
               + ("<th>Low ground</th>" if state["settings"]["ground_limit"] else "") +
               ("<th>Treetops that reach</th></tr>" if trees else "</tr>"))
    for _i, row in rows:
        out.append(f"<tr><td>{_text(row['span'])}</td><td class=\"{'near' if row['status'] != 'measured' else ''}\">"
                   f"{_text(row['status'])}</td><td>{_number(row['length'], 0)}</td><td>{row['conductors']}</td>"
                   f"<td>{_number(row['lowest_height'])}</td><td>{_number(row['closest_vegetation'])}</td>"
                   f"<td>{_number(row['closest_building'])}</td>"
                   + (f"<td>{_number(row['closest_other'])}</td>" if others else "") +
                   f"<td class=\"{'near' if row['places_nearer'] else ''}\">{row['places_nearer']}</td>"
                   f"<td>{row['places']}</td>"
                   + (f"<td class=\"{'near' if row['low_ground'] else ''}\">{row['low_ground']}</td>"
                      if state["settings"]["ground_limit"] else "")
                   + (f"<td>{row['treetops']}</td></tr>" if trees else "</tr>"))
    out.append("</table>")
    apart = [k for k, c in enumerate(state["conductors"]) if c["span"] < 0 and c["measured"]]
    if apart:
        out.append("<h2>Conductors in no span</h2><p class=\"muted\">Approved in the review, and measured.</p><table><tr>"
                   f"<th class=\"text\">Conductor</th><th>Length</th><th>Closest place</th><th>Places closer than {_text(near)}"
                   f"</th><th>closer than {_text(far)}</th>{'<th>Low ground</th>' if state['settings']['ground_limit'] else ''}"
                   "<th class=\"text\">Places</th></tr>")
        for k in apart:
            own = sorted((p for p in state["places"] if p["conductor"] == k), key=lambda p: p["distance"])
            first = sum(p["level"] == 1 for p in own)
            said = "; ".join(f"{p['kind']} {_number(places.length(p['distance']), 2)} ({p['where']})" for p in own[:MOST_LISTED])
            out.append(f"<tr><td class=\"text\">{_text(state['conductors'][k]['name'])}</td>"
                       f"<td>{_number(places.length(state['conductors'][k]['length']), 0)}</td>"
                       f"<td>{_number(places.length(own[0]['distance']) if own else None, 2)}</td>"
                       f"<td class=\"{'near' if first else ''}\">{first}</td><td>{sum(p['level'] < 3 for p in own)}</td>"
                       + (f"<td>{sum(bool(p['low']) for p in own)}</td>" if state["settings"]["ground_limit"] else "") +
                       f"<td class=\"text\">{_text(said)}</td></tr>")
        out.append("</table>")
    remarks = [(row["span"], row["note"]) for _i, row in rows if row["note"]]
    if remarks:
        out.append("<h2>Remarks</h2><table>" + "".join(
            f"<tr><td class=\"text\">{_text(name)}</td><td class=\"text\">{_text(note)}</td></tr>"
            for name, note in remarks) + "</table>")
    wanted = [i for i, row in rows if row["places"] or row["low_ground"] or row["status"] != "measured"]
    closest = {i: min((p["distance"] for p in review.places_of(i)), default=1e9) for i in wanted}
    drawn = sorted(sorted(wanted, key=lambda i: closest[i])[:MOST_DRAWN])
    if len(wanted) > len(drawn):
        out.append(f"<p>{len(wanted)} spans have something close or need a look; the {len(drawn)} with the closest places "
                   "are drawn below. The others are in the table above and in the layers.</p>")
    for i in drawn:
        if cancelled():
            break
        row = rows[i][1]
        found, more = listed(close.get(row["span"], []), lambda r: r["distance"], lambda r: r["level"])
        out.append(f"<div class=\"sheet\"><h2>{_text(row['span'])}</h2>")
        if row["note"]:
            out.append(f"<p class=\"near\">{_text(row['note'])}</p>")
        out.append(profile_svg(review, i, places))
        if more:
            out.append(f"<p class=\"near\">The {len(found)} closest of {len(found) + more} places; all of them are in "
                       "close_places.csv and in the layers.</p>")
        if found:
            out.append("<table><tr><th>Object</th><th>Distance</th><th>Horizontal</th><th>Vertical</th><th class=\"text\">"
                       "Position</th><th>Along the span</th><th class=\"text\">Conductor</th></tr>")
            for r in found:
                out.append(f"<tr><td>{_text(r['object'])}</td><td class=\"{'near' if r['level'] == 1 else ''}\">"
                           f"{_number(r['distance'], 2)}</td><td>{_number(r['horizontal'], 2)}</td>"
                           f"<td>{_number(r['vertical'], 2)}</td><td class=\"text\">{_text(r['position'])}</td>"
                           f"<td>{_number(r['station'], 0)}</td><td class=\"text\">{_text(r['conductor'])}"
                           f"{'' if r['conductor_seen'] == 'yes' else ' (no points here)'}</td></tr>")
            out.append("</table>")
        out.append("</div>")
    out.append("</body></html>")
    Path(path).write_text("".join(out), encoding="utf-8")
    return len(drawn)
