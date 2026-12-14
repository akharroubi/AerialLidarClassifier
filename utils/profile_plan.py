"""Stations, labels and identifiers of profiles and cross-sections.

The arithmetic of the "Profiles and cross-sections" tool that needs
neither QGIS nor numpy: where the cross-sections fall along an axis, how
a station is written, how a list of classes is read. The geometry itself
(points and directions along a line, curves included) is QGIS's, in
processing/profiles_algorithm.py.

Conventions. A station is a distance along the axis in plan, counted from
its first vertex, plus the station given to that vertex. Looking in the
direction of increasing stations, offsets are negative on the left and
positive on the right. A cross-section is drawn and listed from its left
end to its right end.
"""
import math

# Two stations closer than this are one (in the units of the axis).
STATION_TOLERANCE = 1e-6


def stations_along(length, interval, tolerance=STATION_TOLERANCE):
    """Distances from the start of an axis where cross-sections are cut:
    0, every ``interval`` and the end of the axis, each once. A grid
    station that falls on the end (within ``tolerance``) is the end."""
    length = float(length)
    interval = float(interval)
    if not (length > 0 and math.isfinite(length)):
        raise ValueError("the axis has no length")
    if not (interval > 0 and math.isfinite(interval)):
        raise ValueError("the interval must be more than zero")
    count = int(math.floor((length - tolerance) / interval))
    # Each from its index, never by adding the interval again and again.
    places = [index * interval for index in range(count + 1)]
    places = [place for place in places if place < length - tolerance]
    places.append(length)
    return places


def label_decimals(values, most=3):
    """Fewest decimals (0 to ``most``) that write every value of ``values`` exactly
    enough to tell them apart from their neighbours on the grid of 10^-most."""
    for decimals in range(most + 1):
        if all(abs(value - round(value, decimals)) < 0.5 * 10 ** -most for value in values):
            return decimals
    return most


def station_label(value, feet=False, decimals=0):
    """A station as surveyors write it: 1+010 for 1,010 m (thousands, then
    three digits), 10+50 for 1,050 ft (hundreds, then two digits)."""
    base, digits = (100, 2) if feet else (1000, 3)
    scale = 10 ** decimals
    whole = int(round(abs(float(value)) * scale))
    sign = "-" if float(value) < 0 and whole else ""
    major, minor = divmod(whole, base * scale)
    text = f"{minor // scale:0{digits}d}"
    if decimals:
        text += f".{minor % scale:0{decimals}d}"
    return f"{sign}{major}+{text}"


def unique_identifiers(names):
    """``names`` with a number added to those given more than once
    ("RD01", "RD01 (2)"), and "" replaced by its place in the list."""
    seen = {}
    result = []
    for position, name in enumerate(names, start=1):
        name = str(name).strip() if name is not None else ""
        if not name:
            name = str(position)
        seen[name] = seen.get(name, 0) + 1
        result.append(name if seen[name] == 1 else f"{name} ({seen[name]})")
    taken = set()
    for index, name in enumerate(result):
        while name in taken:
            name += "'"
        taken.add(name)
        result[index] = name
    return result


def parse_classes(text):
    """[int] from "2", "2, 8" or "2 8-10". Raises ValueError with what is
    wrong; an empty text is wrong too (the ground needs a class)."""
    text = (text or "").strip()
    if not text:
        raise ValueError("no class is given")
    classes = set()
    for token in text.replace(";", ",").replace(" ", ",").split(","):
        token = token.strip()
        if not token:
            continue
        if "-" in token:
            first, _, last = token.partition("-")
            if not (first.strip().isdigit() and last.strip().isdigit()):
                raise ValueError(f"'{token}' is not a class or a range of classes")
            low, high = int(first), int(last)
            if low > high:
                raise ValueError(f"'{token}': the range goes down")
            classes.update(range(low, high + 1))
        elif token.isdigit():
            classes.add(int(token))
        else:
            raise ValueError(f"'{token}' is not a class number")
    bad = [value for value in classes if not 0 <= value <= 255]
    if bad:
        raise ValueError(f"class {bad[0]} is outside 0 to 255")
    return sorted(classes)
