"""Tests of the corrections made in "Check conductors" (no QGIS needed)."""
import importlib
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")
pytest.importorskip("shapely", reason="the tools environment has it")
pytest.importorskip("laspy")
ROOT = Path(__file__).resolve().parent.parent
for entry in (str(ROOT / "tools"), str(Path(__file__).resolve().parent)):
    if entry not in sys.path:
        sys.path.insert(0, entry)
import powerline_scene as scenes_module  # noqa: E402
import powerline_worker as worker  # noqa: E402
from test_powerline import job_of, results, survey  # noqa: E402

# The plugin as a package without its __init__, which needs QGIS.
package = types.ModuleType("alc_plugin")
package.__path__ = [str(ROOT)]
sys.modules.setdefault("alc_plugin", package)
review_module = importlib.import_module("alc_plugin.utils.powerline_review")
Review, ReviewError = review_module.Review, review_module.ReviewError


@pytest.fixture(scope="module")
def measured(tmp_path_factory):
    folder = tmp_path_factory.mktemp("review")
    scene, paths = survey(folder)
    job, work = job_of(folder, paths, near_points=False)
    worker.run(job)
    return scene, paths, work, folder


@pytest.fixture
def review(measured, tmp_path):
    import shutil
    _scene, _paths, work, _folder = measured
    copy = tmp_path / "result"
    shutil.copytree(work, copy)
    return Review(copy)


def error_of(review, k, truth):
    """Largest distance of the drawn conductor to a true cable (state metres)."""
    path, _ = review.path(k, review.frame(review.conductors[k]["span"]))
    path = review.frame(review.conductors[k]["span"]).world(path)
    d = np.linalg.norm(path[:, None] - truth[None], axis=2).min(1)
    return float(d.max())


def truth_of(measured, review, k):
    """The true cable a conductor belongs to, in the metres of the state."""
    scene = measured[0]
    origin = np.array(review.state["origin"]) - [500000.0, 4000000.0, 100.0]
    line = review.line(k).world(np.linspace(*review.conductors[k]["drawn"], 9))
    best = None
    for _a, _b, t in scene.cables:
        dense = np.column_stack([np.interp(np.linspace(0, 1, 4000), np.linspace(0, 1, len(t)), t[:, i])
                                 for i in range(3)]) - origin
        d = np.linalg.norm(line[:, None] - dense[None], axis=2).min(1).max()
        if best is None or d < best[0]:
            best = (d, dense)
    return best[1]


def test_a_save_keeps_what_the_next_measure_needs(tmp_path):
    """Three cables above the measured ones have the building class. The
    warning about them must still be there after a correction was saved, and
    so must everything else the file of the points holds."""
    from test_powerline import plain
    scene = plain((0, 180, 350))
    upper = scenes_module.line_scene([(-3, 6.5), (0, 6), (3, 6.5)], [0, 180, 350], [16] * 3, 600.0, seed=5)
    scene.add(6, np.vstack(upper.parts[14]))
    paths = scenes_module.write(scene, tmp_path, "scene")
    job, folder = job_of(tmp_path, paths, near_points=False)
    before = worker.run(job)
    assert before["air"]["rows"] >= 1 and len(before["spans_air"]) == 2
    with np.load(folder / worker.POINTS) as file:
        stored = dict(file)
    looked = Review(folder)
    looked.set_status(0, "approved")
    looked.save()
    with np.load(folder / worker.POINTS) as file:
        after = dict(file)
    assert sorted(after) == sorted(stored) and len(after["air"]) > 100
    for name, value in stored.items():
        assert after[name].dtype == value.dtype and np.array_equal(after[name], value), name
    job, work = job_of(tmp_path, paths, near_points=False, review=str(folder))
    again = worker.run(job)
    assert again["air"] == pytest.approx(before["air"]) and again["spans_air"] == before["spans_air"]
    assert [span["status"] for span in results(work)["spans"]] == ["partly measured"] * 2


def test_frame_goes_there_and_back(review):
    frame = review.frame(0)
    assert frame.length == pytest.approx(180.0, abs=2.5) or frame.length == pytest.approx(170.0, abs=2.5)
    p = np.array([[10.0, -3.0, 5.0], [100.0, 2.0, 7.0]])
    assert np.allclose(frame.local(frame.world(p)), p)


def test_points_of_a_span(review):
    frame = review.frame(0)
    points, codes = review.points_near(frame)
    assert len(points) == len(codes) > 1000 and set(np.unique(codes)) <= {2, 5, 14, 15}
    assert points[:, 0].min() >= -5 and points[:, 0].max() <= frame.length + 5
    index, wire, owner = review.wire_near(frame)
    assert set(np.unique(owner)) >= set(review.members(0))


def test_status_undo_and_redo(review):
    k = review.members(0)[0]
    before = review.conductors[k]["status"]
    review.set_status(k, "rejected")
    assert review.conductors[k]["status"] == "rejected" and review.changed
    assert review.undo() == "Reject" and review.conductors[k]["status"] == before
    assert review.redo() == "Reject" and review.conductors[k]["status"] == "rejected"
    assert review.redo() is None


def test_a_refit_keeps_the_measured_length(measured, review):
    """Fitted on a part of its points, a conductor is still the whole cable."""
    k = review.members(0)[1]
    truth = truth_of(measured, review, k)
    before = review.conductors[k]["drawn"][1] - review.conductors[k]["drawn"][0]
    own = np.flatnonzero(review.owner == k)
    u = review.line(k).local(review.wire[own])[0]
    review.fit_again(k, only=own[(u > np.percentile(u, 20)) & (u < np.percentile(u, 60))])
    drawn = review.conductors[k]["drawn"]
    assert drawn[1] - drawn[0] == pytest.approx(before, abs=0.5)
    # The points beside the box that lie on the curve are its points too.
    path, seen = review.path(k, review.frame(0))
    assert seen.mean() > 0.9 and review.conductors[k]["seen"] > 0.9
    assert review.least_sure(k) > 0.02 and error_of(review, k, truth) < 1.0


def test_a_gap_is_drawn_as_a_gap(review):
    k = review.members(0)[0]
    own = np.flatnonzero(review.owner == k)
    u = review.line(k).local(review.wire[own])[0]
    middle = 0.5 * (u.min() + u.max())
    review._give(own[np.abs(u - middle) < 15], -1)
    _path, seen = review.path(k, review.frame(0))
    assert seen[0] and seen[-1] and not seen[80] and 0.8 < seen.mean() < 0.9


def test_unsaved_corrections_come_back(review):
    k = review.members(0)[0]
    assert review.aside() is None
    review.set_status(k, "rejected")
    review.spans[1]["accepted"] = [{"kind": "wire", "percent": 14}]
    review.put_aside()
    again = Review(review.folder)
    assert again.conductors[k]["status"] == "ok" and again.aside() is not None
    again.take_aside()
    assert again.conductors[k]["status"] == "rejected" and again.spans[1]["accepted"] and again.changed
    assert again.aside() is not None                        # not lost before they are saved
    again.undo()
    assert again.conductors[k]["status"] == "ok"
    again.redo()
    again.save()
    assert again.aside() is None and Review(review.folder).conductors[k]["status"] == "rejected"


def test_an_answer_is_forgotten_with_its_question(review):
    """Reject one, accept '2 of 3', approve it again, reject another: the
    question is about another cable now, and is asked again."""
    a, b, _c = review.members(0)
    review.set_status(a, "rejected")
    review.approve_span(0)
    assert review.span_status(0) == "measured"
    review.set_status(a, "approved")
    assert not review.questions(0) and not review.spans[0]["accepted"]
    review.set_status(b, "rejected")
    assert [q["kind"] for q in review.questions(0)] == ["missing"]


def test_a_correction_is_marked_until_it_is_measured(measured, review):
    """Saved and opened again: its close place does not look valid."""
    _scene, paths, _work, folder = measured
    place = min(review.state["places"], key=lambda p: p["distance"])
    k = place["conductor"]
    review.move_end(k, 0, review._ends(k)[0] - [0, 0, 1.0])
    review.save()
    again = Review(review.folder)
    assert not again.holds(place) and sum(again.holds(p) for p in again.state["places"]) == 1
    job, work = job_of(folder, paths, near_points=False, review=str(review.folder))
    worker.run(job)
    new = Review(work)
    assert all(new.holds(p) for p in new.state["places"]) and not any(c.get("corrected") for c in new.conductors)


def test_a_join_put_aside_comes_back_whole(review):
    place = min(review.state["places"], key=lambda p: p["distance"])
    new = review.divide(place["conductor"], review.frame(0).world(np.array([80.0, 0, 0])))
    review.join(new, place["conductor"])
    review.put_aside()
    again = Review(review.folder)
    again.take_aside()
    assert all(not again.conductors[p["conductor"]].get("deleted") for p in again.state["places"])
    again.save()
    assert len(again.state["places"]) == 2


def test_two_parts_in_two_open_spans(tmp_path):
    """A gap of 60 m makes two open spans of one: joined, there is one span
    again, before and after the next measure."""
    from test_powerline import measure, plain
    scene = plain((0, 150, 330, 480), offsets=((0, 0),))
    wire = scene.points(14)
    scene.parts[14] = [wire[~((wire[:, 0] > 205) & (wire[:, 0] < 265))]]
    _, state, _, paths, work = measure(tmp_path, scene, search=10.0)
    review = Review(work)
    opened = [i for i, s in enumerate(review.spans) if min(s["supports"]) < 0]
    if not opened:                                          # the tracing joined them by itself
        k = next(k for k, c in enumerate(review.conductors) if "S2-S3" in c["name"])
        assert review.conductors[k]["gap"] > 55
        return
    a, b = (review.members(i)[0] for i in opened)
    count = len(review.order())
    assert review.may_continue(a) == [b] and review.may_continue(b) == [a]
    assert review.may_continue(next(k for k in range(3) if review.conductors[k]["span"] not in opened)) == []
    review.join(a, b)
    span = review.conductors[a]["span"]
    assert not review.conductors[a]["goes_on"] and review.span_status(span) != "partly measured", review.reasons(span)
    assert min(review.spans[span]["supports"]) >= 0 and len(review.order()) == count - 1
    review.undo()
    assert len(review.order()) == count
    review.redo()
    review.save()
    job, second = job_of(tmp_path, paths, near_points=False, review=str(work))
    worker.run(job)
    after = results(second)
    assert len(after["spans"]) == count - 1 and all(s["conductors"] == 1 for s in after["spans"])
    assert "without points" in "; ".join(r for c in after["conductors"] for r in c["reasons"])


def test_an_open_span_whose_cables_were_all_rejected(tmp_path):
    from test_powerline import measure, plain
    scene = plain((0, 150, 350))
    wire = scene.points(14)
    scene.parts[14] = [wire[wire[:, 0] < 250]]
    _, state, _, paths, work = measure(tmp_path, scene)
    review = Review(work)
    span = next(i for i, s in enumerate(review.spans) if min(s["supports"]) < 0)
    for k in review.members(span):
        review.set_status(k, "rejected")
    review.save()
    job, second = job_of(tmp_path, paths, near_points=False, review=str(work))
    result = worker.run(job)
    after = results(second)
    # The row stays: something was there, and it was not measured.
    assert len(after["spans"]) == 2 and [c["status"] for c in after["conductors"]].count("rejected") == 3
    assert after["spans"][span]["status"] == "not assessed"
    assert "every conductor was rejected" in after["spans"][span]["reasons"][0]
    assert (result["loose"], result["spans_empty"], result["spans_rejected"], result["rejected"]) == (0, 0, 1, 3)
    assert result["wire_used"] < 0.7 * result["wire_points"]                 # theirs are on no measured conductor
    # Until the reviewer says that no line is there.
    review = Review(second)
    assert review.is_empty(span) and review.spans_to_check() == [span]
    review.approve_span(span)                               # a line hangs there: the row stays
    assert not review.spans_to_check() and review.reasons(span)[0].endswith("nothing is measured (accepted in the review)")
    review.undo()
    review.approve_span(span, gone=True)
    assert not review.spans_to_check() and "there is no line here" in review.reasons(span)[0]
    review.save()
    job, second = job_of(tmp_path, paths, near_points=False, review=str(second))
    assert worker.run(job)["spans"] == 1
    # Of a span between two supports, the row stays as well.
    review = Review(second)
    for k in review.members(0):
        review.set_status(k, "rejected")
    review.save()
    job, third = job_of(tmp_path, paths, near_points=False, review=str(second))
    result = worker.run(job)
    assert (result["spans"], result["spans_rejected"], result["spans_empty"]) == (1, 1, 0)


def test_the_cut_end_of_a_cable_in_an_open_span(tmp_path):
    """At the edge of the cloud: cut, and the outer part rejected. The cable
    goes on beyond the cut, before and after the next measure."""
    from test_powerline import measure, plain
    scene = plain((0, 150, 300))
    for code in scene.parts:
        scene.parts[code] = [p[p[:, 0] < 260] for p in scene.parts[code]]
    _, state, _, paths, work = measure(tmp_path, scene)
    review = Review(work)
    span = next(i for i, s in enumerate(review.spans) if min(s["supports"]) < 0)
    assert review.span_status(span) == "measured"
    k = review.members(span)[1]
    outer = review.divide(k, review.frame(span).world(np.array([60.0, 0, 0])))
    if review.frame(span).local(review._ends(k))[:, 0].max() > review.frame(span).local(review._ends(outer))[:, 0].max():
        k, outer = outer, k
    assert review.span_status(span) == "measured"           # both halves are there
    review.set_status(outer, "rejected")
    review.set_status(k, "approved")
    assert review.span_status(span) == "partly measured"
    review.save()
    said = Review(work).span_status(span)
    job, second = job_of(tmp_path, paths, near_points=False, review=str(work))
    worker.run(job)
    assert results(second)["spans"][span]["status"] == said == "partly measured"


@pytest.mark.parametrize("first", ["inner", "outer"])
def test_the_inner_half_of_a_cable_in_an_open_span_rejected(tmp_path, first):
    """What was not drawn between the support and the outer half is said,
    approved or not, by the panel and by the next measure."""
    from test_powerline import ball, measure, plain
    scene = plain((0, 150, 300))
    ball(scene, scene.cables[4][2][60] + [0, 0, -1.9])
    for code in scene.parts:
        scene.parts[code] = [p[p[:, 0] < 260] for p in scene.parts[code]]
    _, state, _, paths, work = measure(tmp_path, scene)
    assert len(state["places"]) == 1
    review = Review(work)
    span = next(i for i, s in enumerate(review.spans) if min(s["supports"]) < 0)
    k = state["places"][0]["conductor"]
    other = review.divide(k, review.frame(span).world(np.array([55.0, 0, 0])))
    outer, inner = sorted((k, other), key=lambda n: -review.frame(span).local(review._ends(n))[:, 0].max())
    steps = [lambda: review.set_status(outer, "approved"), lambda: review.set_status(inner, "rejected")]
    for step in steps if first == "outer" else steps[::-1]:
        step()
    assert review.span_status(span) == "partly measured"
    assert any("a cable is not drawn over 5" in r for r in review.reasons(span)), review.reasons(span)
    assert any(r.startswith("stops 5") for r in review.conductors[outer]["reasons"])
    assert review.conductors[outer]["status"] == "approved"
    said = review.reasons(span)
    review.save()
    job, second = job_of(tmp_path, paths, near_points=False, review=str(work))
    worker.run(job)
    after = results(second)
    assert after["spans"][span]["status"] == "partly measured"
    assert all(p["distance"] > 2.0 for p in after["places"])        # (from the cable beside it)
    assert [r for r in after["spans"][span]["reasons"] if "not drawn" in r] == [r for r in said if "not drawn" in r]


def test_corrections_that_waited_are_not_lost(review):
    """Kept for later, then others are saved, or put aside as well: they go
    into a folder of their own with the state they belong to."""
    review.set_status(0, "rejected")
    review.set_status(3, "rejected")
    review.put_aside()
    later = Review(review.folder)                           # "decide later"
    later.set_status(1, "approved")
    later.save()
    kept = later.set_apart
    assert kept.parent == review.folder and later.aside() is None
    again = Review(kept)
    again.take_aside()
    assert [again.conductors[k]["status"] for k in (0, 1, 3)] == ["rejected", "ok", "rejected"]
    later.set_status(4, "rejected")
    later.save()
    assert later.set_apart is None
    # QGIS closes twice with unsaved ones.
    later.set_status(2, "rejected")
    later.put_aside()
    last = Review(review.folder)
    last.set_status(5, "rejected")
    last.put_aside()
    assert len(last.waiting()) == 2 and last.aside() is not None and kept in last.waiting()


def test_a_fit_on_a_short_box_and_the_next_measure(measured, review):
    """The points that lost their cable are counted before and after a save,
    as the next measure counts them."""
    _scene, paths, _work, folder = measured
    k = review.members(0)[1]
    frame = review.frame(0)
    own = review.points_of(k)
    at = frame.local(review.wire[own])[:, 0]
    # A cable bent away on purpose: its own points are then beside it.
    review.fit_again(k, only=own[(at > 5) & (at < 14)])
    review.set_status(k, "approved")
    said = review.span_status(0)
    left = review._wire_counts()[0]
    review.save()
    again = Review(review.folder)
    assert again._wire_counts()[0] == left and again.span_status(0) == said
    job, second = job_of(folder, paths, near_points=False, review=str(review.folder))
    worker.run(job)
    after = results(second)["spans"][0]
    assert after["status"] == said, (left, after["wire_left"], after["wire_on"], after["reasons"])
    assert abs(after["wire_left"] - left[0]) <= 0.05 * (left[0] + left[1])


def test_joined_beside_another_line(tmp_path):
    """The far half ends 6 m short of its pole, and the poles of another line
    stand 8 m aside: the cable hangs in the span of its own line."""
    from test_powerline import measure, plain, scenes_module
    xs = (0, 150, 320, 470)
    scene = plain(xs, offsets=((-3, 0.5), (0, 0), (3, 0.5)))
    other = scenes_module.line_scene([(0, 0.0)], list(xs), [16] * 4, 600.0, seed=5, bends=[8.0] * 4)
    wire = scene.points(14)
    scene.parts[14] = [wire[~(((wire[:, 0] > 210) & (wire[:, 0] < 268)) | ((wire[:, 0] > 314) & (wire[:, 0] < 319.7)))]]
    for code in (14, 15):
        scene.parts[code] = scene.parts[code] + other.parts[code]
    _, state, _, paths, work = measure(tmp_path, scene)
    review = Review(work)
    done = 0
    for k in range(len(review.conductors)):
        if review.conductors[k].get("deleted") or not review.may_continue(k):
            continue
        review.join(k, review.may_continue(k)[0])
        span = review.conductors[k]["span"]
        ends = review._ends(k)
        size = float(np.hypot(*(ends[1] - ends[0])[:2]))
        assert review.frame(span).length > 0.8 * size, review.spans[span]
        held = [state["supports"][s] for s in review.spans[span]["supports"] if s >= 0]
        line = review.line(k)
        assert held and all(abs(float(line.local(np.array([q["x"], q["y"], 0.0]))[1])) < 4.0 for q in held)
        done += 1
    assert done == 3


def test_joined_from_a_loose_piece(tmp_path):
    """The cable stays a conductor that is measured, whichever part the join
    was started from."""
    from test_powerline import measure, plain
    scene = plain((0, 150, 350))
    for code in scene.parts:
        scene.parts[code] = [p[p[:, 0] < 320] for p in scene.parts[code]]
    wire = scene.points(14)
    scene.parts[14] = [wire[(wire[:, 0] < 225) | ((wire[:, 0] > 302) & (wire[:, 0] < 308.5) & (np.abs(wire[:, 1]) < 1))]]
    _, state, _, paths, work = measure(tmp_path, scene)
    review = Review(work)
    k = next(k for k, c in enumerate(review.conductors) if c["kind"] == "short")
    assert k not in review.measured()
    review.join(k, review.may_continue(k)[0])
    span = review.conductors[k]["span"]
    assert span >= 0 and review.conductors[k]["kind"] == "conductor" and k in review.measured()
    assert review.judged()[span]["cables"] == 3
    review.save()
    job, second = job_of(tmp_path, paths, near_points=False, review=str(work))
    worker.run(job)
    assert results(second)["spans"][span]["conductors"] == 3


def test_points_left_out_stay_answered_after_a_save(measured, review):
    """Opened again, a small correction beside them brings no question up."""
    _scene, paths, _work, folder = measured
    k, other = review.members(1)[:2]
    own = review.points_of(k)
    review.fit_again(k, leave_out=own[::3])
    review.save()
    again = Review(review.folder)
    before = again._wire_counts()
    again.move_end(other, 0, again._ends(other)[0] + [0, 0, 0.05])
    assert again.span_status(1) == "measured", again.reasons(1)
    assert abs(again._wire_counts()[1][0] - before[1][0]) < 10


@pytest.mark.parametrize("apart", [0.4, 0.8])
def test_a_wrong_conductor_between_two_cables_rejected(tmp_path, apart):
    """It ran from one cable to the other. Rejected, the span does not read
    measured: both cables are on no conductor."""
    from test_powerline import measure, plain
    scene = plain((0, 70, 140), offsets=((-3, 0), (0, 0), (apart, 0)), top=12, constant=700.0)
    _, state, _, paths, work = measure(tmp_path, scene)
    review = Review(work)
    first, second = sorted(review.members(0), key=lambda k: abs(review.frame(0).local(review._ends(k))[:, 1].mean()))[:2]
    index = [review.points_of(k) for k in (first, second)]
    line = review.line(first)
    u = [line.local(review.wire[i])[0] for i in index]
    middle = 0.5 * sum(review.conductors[first]["drawn"])
    mixed = np.concatenate([index[0][u[0] < middle], index[1][u[1] >= middle]])
    wrong = review_module.fit_conductor(review.wire[mixed])
    record = review._edit(first)
    record.update({"curve": wrong.record(), "drawn": [wrong.curve.start, wrong.curve.end]})
    review._edit(second).update({"deleted": True, "status": "rejected"})
    review._give(np.concatenate(index), -1)
    review._forget()
    review.set_status(first, "rejected")
    assert review.span_status(0) == "to check", review.reasons(0)
    review.save()
    job, again = job_of(tmp_path, paths, near_points=False, review=str(work))
    result = worker.run(job)
    span = results(again)["spans"][0]
    assert span["status"] == "to check", span
    # (Closer together, most points of both lie on the wrong curve: the span beside it has more cables.)
    assert any(("on no conductor" if apart > 0.5 else "one may be missing") in r for r in span["reasons"]), span
    assert result["wire_apart"] < 10                        # they lie along the span


def test_the_noise_of_a_rejected_conductor(tmp_path):
    """It lies along the span, and asks nothing."""
    from test_powerline import measure, plain
    scene = plain((0, 80, 160), top=14, constant=700.0, per_m=25)
    wire = scene.points(14)
    some = scene.rng.random(len(wire)) < 0.04
    wire[some, 2] += scene.rng.uniform(0.2, 0.7, int(some.sum())) * scene.rng.choice([-1, 1], int(some.sum()))
    scene.parts[14] = [wire]
    _, state, _, paths, work = measure(tmp_path, scene)
    review = Review(work)
    review.set_status(review.members(0)[1], "rejected")
    assert [q["kind"] for q in review.questions(0)] == ["missing"], review.reasons(0)
    review.save()
    job, again = job_of(tmp_path, paths, near_points=False, review=str(work))
    result = worker.run(job)
    assert [q["kind"] for q in results(again)["spans"][0]["questions"]] == ["missing"] and result["wire_apart"] < 50


def test_a_false_conductor_with_scattered_points_rejected(tmp_path):
    """Three sound cables and a false one below them, with points around it:
    once it is rejected nothing is asked."""
    from test_powerline import measure, plain
    scene = plain((0, 80, 160), top=14, constant=700.0, per_m=25)
    truth = scene.cables[1][2] - [0, 0, 2.0]
    core = np.repeat(truth, 5, axis=0) + scene.rng.normal(0, 0.02, (5 * len(truth), 3))
    halo = truth[scene.rng.integers(0, len(truth), 230)] + scene.rng.uniform(-0.6, 0.6, (230, 3)) * [0, 1, 1]
    scene.add(14, np.vstack([core, halo]))
    _, state, _, paths, work = measure(tmp_path, scene)
    review = Review(work)
    low = min(review.members(0), key=lambda k: review._ends(k)[:, 2].mean())
    review.set_status(low, "rejected")
    said = [q["kind"] for q in review.questions(0)]
    review.save()
    job, second = job_of(tmp_path, paths, near_points=False, review=str(work))
    worker.run(job)
    assert [q["kind"] for q in results(second)["spans"][0]["questions"]] == said == [], results(second)["spans"][0]


@pytest.mark.parametrize("how", ["add", "join"])
def test_a_cable_drawn_over_short_pieces_has_their_points(tmp_path, how):
    """The middle cable was seen in pieces of 7 m, which are in no span. Drawn
    with three clicks, or joined from the pieces, it is fitted on their points,
    the pieces are gone, and the next measure says what the panel says."""
    from test_powerline import measure, plain, scenes_module
    scene = plain((0, 90, 180), offsets=((-4, 0), (4, 0)), top=14, constant=700.0)
    truth = scenes_module.catenary(np.array([0, 0, 14.0]), np.array([90, 0, 14.0]), 700.0)
    some = truth[((truth[:, 0] - 14) % 18 < 7) & (np.abs(truth[:, 0] - 45) < 32)]
    some = np.repeat(some, 3, axis=0)
    scene.add(14, some + scene.rng.normal(0, 0.02, some.shape))
    _, state, _, paths, work = measure(tmp_path, scene)
    review = Review(work)
    pieces = [k for k, c in enumerate(review.conductors) if c["span"] < 0]
    assert len(pieces) >= 3, [(c["name"], c["span"], c["kind"]) for c in review.conductors]
    span = next(i for i in range(len(review.spans)) if any(q["kind"] == "wire" for q in review.questions(i)))
    if how == "add":
        origin = np.array(review.state["origin"]) - [500000.0, 4000000.0, 100.0]
        k = review.add(span, [truth[i] - origin for i in (20, 200, 380)])
        assert review.conductors[k]["fit"] == "drawn and fitted"
    else:
        order = sorted(pieces, key=lambda k: review._ends(k)[:, 0].mean())
        k = review.join(order[0], order[-1])
    # (Beyond its last piece a joined cable is not drawn.)
    of_it = np.count_nonzero(np.abs(review.wire[:, 1] + review.state["origin"][1] - 4000000.0) < 1.0)
    held = len(review.points_of(k))
    assert held > 0.95 * of_it > 200, (held, of_it, [(c["name"], c["drawn"], c.get("deleted")) for c in review.conductors])
    alive = [c["name"] for c in review.conductors if c["span"] < 0 and not c.get("deleted")]
    assert alive == ([] if how == "add" else [review.conductors[k]["name"]]), alive
    said = [review.span_status(i) for i in range(len(review.spans))]
    counts = review._wire_counts()
    review.save()
    job, second = job_of(tmp_path, paths, near_points=False, review=str(work))
    worker.run(job)
    after = results(second)
    assert [s["status"] for s in after["spans"]] == said, (said, [(s["status"], s["reasons"]) for s in after["spans"]])
    assert all(abs(s["wire_left"] - c[0]) <= 5 for s, c in zip(after["spans"], counts))
    assert not [c for c in after["conductors"] if c["span"] < 0 and c["points"] < 6]


def pieces_scene():
    """Two sound cables; the third one was seen in pieces of 7 m."""
    from test_powerline import plain, scenes_module
    scene = plain((0, 90, 180), offsets=((-4, 0), (4, 0)), top=14, constant=700.0)
    truth = scenes_module.catenary(np.array([0, 0, 14.0]), np.array([90, 0, 14.0]), 700.0)
    some = np.repeat(truth[((truth[:, 0] - 14) % 18 < 7) & (np.abs(truth[:, 0] - 45) < 32)], 3, axis=0)
    scene.add(14, some + scene.rng.normal(0, 0.02, some.shape))
    return scene, truth


@pytest.mark.parametrize("measured_first", [False, True])
def test_a_drawn_conductor_that_is_rejected_is_taken_back(tmp_path, measured_first):
    """Drawn over the pieces and then rejected, instead of undone: the span
    asks again, in the panel and at the next measure."""
    from test_powerline import measure
    scene, truth = pieces_scene()
    _, state, _, paths, work = measure(tmp_path, scene)
    review = Review(work)

    def asks(spans, questions):
        return [spans[i]["name"] for i in range(len(spans)) if any(q["kind"] == "wire" for q in questions(i))]

    asked = asks(review.spans, review.questions)
    assert len(asked) == 1, [review.reasons(i) for i in range(len(review.spans))]
    span = next(i for i, s in enumerate(review.spans) if s["name"] == asked[0])
    origin = np.array(review.state["origin"]) - [500000.0, 4000000.0, 100.0]
    k = review.add(span, [truth[i] - origin for i in (20, 200, 380)])
    assert not asks(review.spans, review.questions)
    if measured_first:
        review.save()
        job, work = job_of(tmp_path, paths, near_points=False, review=str(work))
        worker.run(job)
        review = Review(work)
        k = next(k for k, c in enumerate(review.conductors) if c.get("by_hand"))
        assert not asks(review.spans, review.questions)
    review.set_status(k, "rejected")
    assert asks(review.spans, review.questions) == asked and review.span_status(span) == "to check", review.reasons(span)
    review.save()
    job, second = job_of(tmp_path, paths, near_points=False, review=str(work))
    worker.run(job)
    after = results(second)["spans"]
    assert asks(after, lambda i: after[i]["questions"]) == asked and after[span]["status"] == "to check", after[span]["reasons"]


def test_a_box_leaves_a_piece_that_only_lies_in_it(tmp_path):
    """The box around a cable in the profile holds a short piece of another
    one, a metre above it: the piece stays, with its points."""
    from test_powerline import measure, plain
    scene = plain((0, 150, 300), top=16, constant=600.0)
    cable = scene.cables[4][2]
    some = np.repeat(cable[(cable[:, 0] > 210) & (cable[:, 0] < 219)], 3, axis=0) + [0, 0, 1.0]
    scene.add(14, some + scene.rng.normal(0, 0.02, some.shape))
    _, state, _, paths, work = measure(tmp_path, scene)
    review = Review(work)
    piece = next(k for k, c in enumerate(review.conductors) if c["span"] < 0)
    has = set(review.points_of(piece).tolist())
    assert len(has) > 50
    span = max(range(len(review.spans)), key=lambda i: len(set(review.points_of(piece)) and [
        1 for k in review.members(i) if abs(review._ends(k)[:, 0].mean() - review._ends(piece)[:, 0].mean()) < 60]))
    k = min(review.members(span), key=lambda k: abs(review._ends(k)[:, 1].mean() - review._ends(piece)[:, 1].mean()))
    before = len(review.points_of(k))
    review.fit_again(k, only=np.concatenate([review.points_of(k), review.points_of(piece)]))
    assert set(review.points_of(piece).tolist()) == has and not review.conductors[piece].get("deleted")
    assert abs(len(review.points_of(k)) - before) < 0.02 * before
    review.save()
    job, second = job_of(tmp_path, paths, near_points=False, review=str(work))
    assert worker.run(job)["loose"] == 1


def test_a_piece_on_a_cable_takes_none_of_its_points(tmp_path):
    """A short curve on the points of a cable that is drawn: the points are
    the cable's, before and after the piece was approved."""
    from test_powerline import measure, plain
    scene = plain((0, 80, 160), top=14, constant=700.0)
    _, state, _, paths, work = measure(tmp_path, scene)
    k = next(k for k, c in enumerate(state["conductors"]) if c["span"] == 0)
    low, high = state["conductors"][k]["drawn"]
    piece = dict(state["conductors"][k], name="loose 1", span=-1, kind="short", status="to check", drawn=[low + 20, low + 28],
                 reasons=["short piece of wire away from any line"])
    (work / worker.STATE).write_text(json.dumps(dict(state, conductors=state["conductors"] + [piece])), encoding="utf-8")
    job, second = job_of(tmp_path, paths, near_points=False, review=str(work))
    worker.run(job)
    after = results(second)
    assert after["spans"][0]["wire_left"] == 0 and after["spans"][0]["status"] == "measured"
    review = Review(second)
    for status in ("approved", "to check", "rejected"):
        review.set_status(len(review.conductors) - 1, status)
        assert review.span_status(0) == "measured", (status, review.reasons(0))


def test_a_piece_away_from_every_span(tmp_path):
    """Approved, rejected and set back: the spans stay as they are."""
    from test_powerline import measure, plain
    scene = plain((0, 150, 300))
    x = np.linspace(100, 107, 90)
    scene.add(14, np.column_stack([x, np.full(90, 60.0), np.full(90, 9.0)]) + scene.rng.normal(0, .02, (90, 3)))
    _, state, _, _, work = measure(tmp_path, scene)
    review = Review(work)
    k = next(k for k, c in enumerate(review.conductors) if c["span"] < 0)
    for status in ("approved", "rejected", "to check"):
        review.set_status(k, status)
        assert [review.span_status(i) for i in range(2)] == ["measured"] * 2


def test_an_answer_about_an_empty_span_can_be_changed(tmp_path):
    from test_powerline import measure, plain
    scene = plain((0, 150, 300, 450))
    wire = scene.points(14)
    scene.parts[14] = [wire[~((wire[:, 0] > 150.3) & (wire[:, 0] < 299.7))]]
    _, state, _, paths, work = measure(tmp_path, scene)
    review = Review(work)
    span = next(i for i, s in enumerate(state["spans"]) if s["conductors"] == 0)
    review.approve_span(span)
    review.save()
    job, second = job_of(tmp_path, paths, near_points=False, review=str(work))
    assert worker.run(job)["spans"] == 3
    review = Review(second)
    assert not review.is_empty(span) and review.can_go(span)
    review.approve_span(span, gone=True)
    assert not review.can_go(span) and review.spans[span]["accepted"] == [{"kind": "empty", "gone": True}]
    review.save()
    job, third = job_of(tmp_path, paths, near_points=False, review=str(second))
    assert worker.run(job)["spans"] == 2


def test_a_points_file_that_was_cut_can_be_replaced(review):
    """Nothing keeps it open after it could not be read."""
    path = review.folder / review_module.POINTS
    content = path.read_bytes()
    path.write_bytes(content[:int(0.9 * len(content))])
    try:
        Review(review.folder)
    except ReviewError:
        review.set_status(0, "rejected")
        review.save()
    assert Review(review.folder).conductors[0]["status"] == "rejected"


def test_an_open_span_that_was_joined_away(tmp_path):
    """It asks nothing and is not counted: its cables are in another span."""
    from test_powerline import measure, plain
    scene = plain((0, 150, 330, 480))
    wire = scene.points(14)
    scene.parts[14] = [wire[~((wire[:, 0] > 205) & (wire[:, 0] < 265))]]
    _, state, _, paths, work = measure(tmp_path, scene)
    review = Review(work)
    opened = [i for i, s in enumerate(review.spans) if min(s["supports"]) < 0]
    assert len(opened) == 2
    for k in review.members(opened[0]):
        review.join(k, review.may_continue(k)[0])
        review.set_status(k, "approved")
    gone = [i for i in opened if review.is_gone(i)]
    assert gone and not set(gone) & set(review.order()) and not review.spans_to_check()
    assert not review.judged()[gone[0]]["questions"]


def test_the_points_of_a_rejected_conductor_ask_nothing(tmp_path):
    """Points scattered by 0.18 m: rejected, they do not come back as wire
    points without a conductor. The panel says what the next measure says."""
    from test_powerline import measure, plain
    scene = plain((0, 150, 300))
    x = scene.rng.uniform(0, 150, 1800)
    truth = scene.cables[1][2]
    scene.add(14, np.column_stack([x, np.full(len(x), 1.5) + scene.rng.normal(0, .18, len(x)),
                                   np.interp(x, truth[:, 0], truth[:, 2]) + scene.rng.normal(0, .18, len(x))]))
    _, state, _, paths, work = measure(tmp_path, scene)
    review = Review(work)
    k = max(range(len(review.conductors)), key=lambda k: review.conductors[k].get("scatter_z") or 0.0)
    review.set_status(k, "rejected")
    said, counts = [review.span_status(i) for i in range(len(review.spans))], review._wire_counts()
    review.save()
    job, second = job_of(tmp_path, paths, near_points=False, review=str(work))
    worker.run(job)
    after = results(second)["spans"]
    assert [s["status"] for s in after] == said
    # (A point on two curves goes to the nearest one.)
    assert all(abs(s[name] - c[i]) <= 25 for s, c in zip(after, counts) for i, name in enumerate(("wire_left", "wire_on")))
    assert after[review.conductors[k]["span"]]["wire_left"] < 40


def test_a_divided_cable_in_an_open_span_is_one(tmp_path):
    from test_powerline import measure, plain
    scene = plain((0, 150, 300, 450))
    for code in scene.parts:
        scene.parts[code] = [p[p[:, 0] < 410] for p in scene.parts[code]]
    _, state, _, paths, work = measure(tmp_path, scene)
    review = Review(work)
    span = next(i for i, s in enumerate(review.spans) if min(s["supports"]) < 0)
    review.divide(review.members(span)[1], review.frame(span).world(np.array([50.0, 0, 0])))
    for k in range(len(review.conductors)):
        review.set_status(k, "approved")
    assert [review.span_status(i) for i in range(3)] == ["measured"] * 3 and review.judged()[span]["cables"] == 3
    review.save()
    job, second = job_of(tmp_path, paths, near_points=False, review=str(work))
    worker.run(job)
    assert {s["status"] for s in results(second)["spans"]} == {"measured"}


def test_measured_again_without_a_change(tmp_path):
    """The stored points are single precision: nothing may change."""
    from test_powerline import measure, plain
    _, state, _, paths, work = measure(tmp_path, plain((0, 150, 300), per_m=1.2))
    job, second = job_of(tmp_path, paths, near_points=False, review=str(work))
    worker.run(job)
    after = results(second)
    for a, b in zip(state["conductors"], after["conductors"]):
        assert (a["seen"], a["status"], a["reasons"]) == (b["seen"], b["status"], b["reasons"])
        assert a["beyond"] == pytest.approx(b["beyond"], abs=0.02)
    assert [s["status"] for s in state["spans"]] == [s["status"] for s in after["spans"]]


def test_unsaved_corrections_of_another_result(measured, review):
    """The tool measured again since: they are refused, and stay in their file."""
    review.set_status(0, "rejected")
    review.put_aside()
    state = json.loads((review.folder / review_module.STATE).read_text(encoding="utf-8"))
    state["origin"][0] += 1.0
    (review.folder / review_module.STATE).write_text(json.dumps(state), encoding="utf-8")
    again = Review(review.folder)
    with pytest.raises(ReviewError, match="earlier result"):
        again.take_aside()
    again.set_status(1, "approved")
    again.save()                                            # with the state of now, in a folder of their own
    assert again.aside() is None and (again.set_apart / review_module.ASIDE).is_file()
    again.set_status(2, "approved")
    again.put_aside()
    (review.folder / review_module.ASIDE).write_bytes(b"nothing")
    with pytest.raises(ReviewError, match="could not be read"):
        again.take_aside()


def test_a_result_replaced_while_it_was_open(review):
    """Corrections are never written over a newer result."""
    review.set_status(0, "rejected")
    path = review.folder / review_module.STATE
    newer = json.loads(path.read_text(encoding="utf-8"))
    newer["seconds"] = 1
    path.write_text(json.dumps(newer), encoding="utf-8")
    text = path.read_text(encoding="utf-8")
    home = review.folder
    with pytest.raises(ReviewError, match="replaced"):
        review.save()
    kept, number = review.save_apart()
    assert number[1] == 1
    assert path.read_text(encoding="utf-8") == text and kept.parent == home
    assert Review(kept).conductors[0]["status"] == "rejected" and not review.changed


def test_numbers_after_a_join_are_told(review):
    a, b = review.members(0)[0], review.members(1)[-1]
    name = review.conductors[b]["name"]
    new = review.divide(a, review.frame(0).world(np.array([80.0, 0, 0])))
    review.join(new, a)                                     # the first one disappears
    number = review.save()
    assert a not in number and review.conductors[number[b]]["name"] == name and number[b] == b - 1


def test_elevations(review):
    assert review.base == pytest.approx(review.state["origin"][2])
    top = max(s["top"] for s in review.state["supports"]) + review.base
    assert top == pytest.approx(116.0, abs=0.5)


def test_the_answers_about_a_span(review):
    review.spans[0]["wire_left"] = 400
    review._forget()
    assert review.spans_to_check() == [0] and review.span_status(0) == "to check"
    review.approve_span(0)
    assert review.spans_to_check() == [] and review.span_status(0) == "measured" and review.changed
    assert review.undo() == "Approve the span" and review.spans_to_check() == [0]
    review.redo()
    # A later question is asked all the same: one cable is rejected now.
    k = review.members(0)[0]
    review.set_status(k, "rejected")
    assert [q["kind"] for q in review.questions(0)] == ["missing"] and review.span_status(0) == "to check"
    review.approve_span(0)
    assert review.span_status(0) == "measured"
    review.set_status(review.members(0)[1], "rejected")
    assert review.questions(0)[0]["have"] == 1
    review.set_status(review.members(0)[2], "rejected")
    assert review.span_status(0) == "not assessed" and "was rejected" in review.reasons(0)[0]
    review.save()
    assert Review(review.folder).span_status(0) == "not assessed"
    review._edit(review.members(1)[0])["goes_on"] = True
    review._forget()
    assert review.span_status(1) == "partly measured"


def test_the_status_is_the_one_of_the_next_measure(measured, review):
    """After corrections of every kind, the panel and the engine agree."""
    _scene, paths, _work, folder = measured
    a, b, c = review.members(0)
    d, e, f = review.members(1)
    own = np.flatnonzero(review.owner == a)
    u = review.line(a).local(review.wire[own])[0]
    review.fit_again(a, only=own[u < u.min() + 25.0])       # seen on 25 m of 180
    assert review.conductors[a]["status"] == "to check" and review.span_status(0) == "to check"
    new = review.divide(d, review.frame(1).world(np.array([70.0, 0, 0])))
    assert review.span_status(1) == "measured" and review.judged()[1]["cables"] == 3
    review.set_status(new, "rejected")
    assert review.span_status(1) == "to check" and "before the support" in "; ".join(review.conductors[d]["reasons"])
    review.set_status(d, "approved")
    assert review.span_status(1) == "partly measured"
    review.set_status(e, "approved")
    review.save()
    said = [(review.span_status(i), review.judged()[i]["cables"]) for i in (0, 1)]
    job, work = job_of(folder, paths, near_points=False, review=str(review.folder))
    worker.run(job)
    state = results(work)
    assert [(s["status"], s["cables"]) for s in state["spans"]] == said
    names = {c["name"]: c["status"] for c in review.conductors}
    assert {c["name"]: c["status"] for c in state["conductors"]} == names


def test_leaving_points_out(measured, review):
    """Points of another object that took part in the fit are left out."""
    k = review.members(0)[1]
    truth = truth_of(measured, review, k)
    own = np.flatnonzero(review.owner == k)
    u = review.line(k).local(review.wire[own])[0]
    wrong = own[(u > np.percentile(u, 60)) & (u < np.percentile(u, 95))]
    review.wire[wrong, 2] -= np.linspace(0, 1.2, len(wrong))            # a branch taken for the cable
    review.fit_again(k)
    spoiled = error_of(review, k, truth)
    review.fit_again(k, leave_out=wrong)
    assert error_of(review, k, truth) < 0.06
    assert spoiled > error_of(review, k, truth)
    # A third of the cable has no points now: the user looks at it once more.
    assert review.conductors[k]["status"] == "to check" and "without points" in review.conductors[k]["reasons"][0]
    assert not (review.owner[wrong] == k).any()


def test_moving_an_attachment(review):
    k = review.members(0)[0]
    ends = review._ends(k)
    place = ends[0] + [0, 0, 0.8]
    review.move_end(k, 0, place)
    after = review._ends(k)
    near = min((after[0], after[1]), key=lambda e: np.linalg.norm(e[:2] - place[:2]))
    assert near[2] == pytest.approx(place[2], abs=0.1)
    far = max((after[0], after[1]), key=lambda e: np.linalg.norm(e[:2] - place[:2]))
    assert np.linalg.norm(far - ends[1]) < 0.15


def test_adding_a_missing_conductor(measured, review):
    k = review.members(0)[1]
    truth = truth_of(measured, review, k)
    review._remember("remove")
    review._edit(k).update({"deleted": True, "status": "rejected"})
    review._give(review.points_of(k), -1)
    review._forget()
    places = [truth[150] + [0, 0, .05], truth[2000], truth[3800] - [0, 0, .05]]
    new = review.add(0, places)
    assert error_of(review, new, truth) < 0.06
    assert review.conductors[new]["fit"] == "drawn and fitted"
    assert (review.owner == new).sum() > 100
    # Without points around, the three places alone make it.
    high = [p + [0, 0, 9.0] for p in places]
    drawn = review.add(0, high)
    assert review.conductors[drawn]["fit"] == "drawn"
    line = review.line(drawn)
    for place in high:
        u = float(line.local(place)[0])
        assert float(line.curve.z(u)) == pytest.approx(place[2], abs=0.02)
    # It is drawn on to the supports, and an unseen cable is not called seen.
    ends = np.sort(review.frame(0).local(review._ends(drawn))[:, 0])
    assert ends[0] == pytest.approx(0.0, abs=0.5) and ends[1] == pytest.approx(review.frame(0).length, abs=0.5)
    assert review.conductors[drawn]["seen"] == 0.0 and review.conductors[drawn]["status"] == "approved"
    with pytest.raises(ReviewError, match="Three places"):
        review.add(0, places[:2])


def test_a_rejected_conductor_gives_its_points(measured, review):
    """Rejected and drawn again: the new curve is fitted to the points."""
    k = review.members(0)[1]
    truth = truth_of(measured, review, k)
    review.set_status(k, "rejected")
    new = review.add(0, [truth[150], truth[2000], truth[3800]])
    assert review.conductors[new]["fit"] == "drawn and fitted" and len(review.points_of(new)) > 1000
    assert len(review.points_of(k)) < 50 and error_of(review, new, truth) < 0.06
    # Undone, everything is as it was.
    review.undo()
    assert len(review.points_of(k)) > 1000 and len(review.members(0)) == 3


def test_drawn_beyond_the_points(measured, review):
    """Clicked from end to end of a cable that was seen in its middle only:
    the whole of it is measured, not the part with points."""
    k = review.members(0)[1]
    truth = truth_of(measured, review, k)
    u = review.line(k).local(review.wire[review.points_of(k)])[0]
    review._remember("remove")
    keep = review.points_of(k)[(u > np.percentile(u, 30)) & (u < np.percentile(u, 70))]
    review._give(review.points_of(k), -1)
    gone = np.setdiff1d(np.flatnonzero(review.owner == -1), keep)
    review.wire[gone] += [0, 0, 500.0]
    review._edit(k).update({"deleted": True, "status": "rejected"})
    review._forget()
    new = review.add(0, [truth[60], truth[2000], truth[3940]])
    ends = np.sort(review.frame(0).local(review._ends(new))[:, 0])
    assert ends[0] == pytest.approx(0.0, abs=0.6) and ends[1] == pytest.approx(review.frame(0).length, abs=0.6)
    assert 0.3 < review.conductors[new]["seen"] < 0.5 and "without points" in "; ".join(review.conductors[new]["reasons"])
    assert "approved with a remark" in "; ".join(review.reasons(0))


def test_places_no_cable_passes_through(review):
    """The middle place above the line between the ends: refused, and an
    attachment that is moved is met exactly."""
    frame = review.frame(0)
    places = [frame.world(np.array([u, 9.0, z])) for u, z in ((5, 30.0), (90, 30.5), (170, 30.0))]
    with pytest.raises(ReviewError, match="hangs below"):
        review.add(0, places)
    assert not review.changed
    for k in review.members(0) + review.members(1):
        for side in (0, 1):
            for lower in (0.3, 1.0, 2.5):
                ends = review._ends(k)
                place = ends[side] - [0, 0, lower]
                review.move_end(k, side, place)
                after = review._ends(k)
                assert min(np.linalg.norm(after - place, axis=1)) < 0.12
                assert min(np.linalg.norm(after - ends[1 - side], axis=1)) < 0.12
                review.undo()


def test_steps_copy_nothing_they_do_not_change(review):
    owner, first = review.owner, review.conductors[0]
    review.set_status(1, "approved")
    review.approve_span(0)
    assert review.owner is owner and review.conductors[0] is first
    assert review.undo_stack[0][3] is owner and review.owner.dtype == np.int32
    before = json.dumps(review_module._plain(review.conductors)), review.owner.tolist()
    steps = [lambda: review.divide(0, review.frame(0).world(np.array([80.0, 0, 0]))),
             lambda: review.join(0, len(review.conductors) - 1), lambda: review.fit_again(2),
             lambda: review.set_status(3, "rejected"),
             lambda: review.move_end(1, 0, review._ends(1)[0] - [0, 0, 0.4])]
    for step in steps:
        step()
    after = json.dumps(review_module._plain(review.conductors)), review.owner.tolist()
    for _ in steps:
        review.undo()
    assert (json.dumps(review_module._plain(review.conductors)), review.owner.tolist()) == before
    for _ in steps:
        review.redo()
    assert (json.dumps(review_module._plain(review.conductors)), review.owner.tolist()) == after


def test_a_join_takes_the_close_places_along(review):
    place = min(review.state["places"], key=lambda p: p["distance"])
    k = place["conductor"]
    assert review.holds(place)
    new = review.divide(k, review.frame(0).world(np.array([80.0, 0, 0])))
    assert not review.holds(place)
    review.join(new, k)                                     # the one with the place disappears
    assert all(not review.conductors[p["conductor"]].get("deleted") for p in review.state["places"])
    count = len(review.state["places"])
    review.save()
    assert len(review.state["places"]) == count
    review.set_status(0, "approved")
    assert review.holds(max(review.state["places"], key=lambda p: p["distance"]))


def test_a_save_that_fails_leaves_both_files(review, monkeypatch):
    before = {n: (review.folder / n).read_bytes() for n in (review_module.STATE, review_module.POINTS)}
    real = review_module.os.replace

    def held(a, b):
        if str(b).endswith(review_module.STATE):
            raise PermissionError("in use")
        return real(a, b)

    review.set_status(0, "rejected")
    review.divide(1, review.frame(0).world(np.array([80.0, 0, 0])))
    monkeypatch.setattr(review_module.os, "replace", held)
    with pytest.raises(ReviewError, match="could not be saved"):
        review.save()
    monkeypatch.undo()
    assert {n: (review.folder / n).read_bytes() for n in before} == before and review.changed
    assert sorted(p.name for p in review.folder.iterdir() if "partial" in p.name or "before" in p.name) == []
    review.save()
    assert Review(review.folder).conductors[0]["status"] == "rejected"


@pytest.mark.parametrize("name, content, text", [
    ("state", b"", "could not be opened"), ("state", b"[1]", "could not be opened"), ("state", b'{"version": 1}', "could not"),
    ("points", b"", "could not be opened"), ("points", None, "could not be opened")])
def test_damaged_files_are_said(review, name, content, text):
    path = review.folder / {"state": review_module.STATE, "points": review_module.POINTS}[name]
    path.write_bytes(path.read_bytes()[:-3000] if content is None else content)
    with pytest.raises(ReviewError, match=text):
        Review(review.folder)


def test_a_result_of_a_newer_version(review):
    path = review.folder / review_module.STATE
    state = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps(dict(state, version=2)), encoding="utf-8")
    with pytest.raises(ReviewError, match="newer version"):
        Review(review.folder)


def test_sentences_in_feet():
    rules = importlib.import_module("alc_plugin.core.powerline_rules")
    said = rules.in_unit("points scattered in height (0.15 m); 40 m without points; seen under 12 % of 3 cables", "ft")
    assert said == "points scattered in height (0.49 ft); 131 ft without points; seen under 12 % of 3 cables"
    assert rules.in_unit("40 m without points", "m") == "40 m without points"


def test_many_spans_stay_quick(review):
    """A click must not take longer the more spans the survey has: 2,000
    spans with 6,000 conductors."""
    import time
    state, records = review.state, [c for c in review.conductors if c["span"] == 0]
    supports, spans, conductors = [], [], []
    a, b = (state["supports"][s] for s in state["spans"][0]["supports"])
    for i in range(2000):
        n = len(supports)
        supports += [dict(a, x=a["x"] + 1000.0 * i), dict(b, x=b["x"] + 1000.0 * i)]
        spans.append(dict(state["spans"][0], supports=[n, n + 1], name=f"L{i} S1-S2", line=f"L{i}"))
        for c in records:
            curve = dict(c["curve"], origin=[c["curve"]["origin"][0] + 1000.0 * i, c["curve"]["origin"][1]])
            conductors.append(dict(c, span=i, curve=curve))
    state.update(supports=supports, spans=spans, conductors=conductors, places=[], trees=[])
    review._first = list(conductors)
    review._forget()
    assert review.order() and review.span_status(1999) == "measured"
    start = time.process_time()                 # (not the clock: other programs may be busy)
    for k in (5, 700, 5000):
        review.set_status(k, "rejected")
        review.order(), review.left_to_check(), review.spans_to_check()
        assert review.span_status(k // 3) == "measured"
    review.undo()
    assert time.process_time() - start < 3.0


def test_divide_then_join(measured, review):
    k = review.members(0)[1]
    truth = truth_of(measured, review, k)
    frame = review.frame(0)
    count = len(review.members(0))
    new = review.divide(k, frame.world(np.array([80.0, 0, 0])))
    assert len(review.members(0)) == count + 1
    a, b = (np.sort(frame.local(review._ends(n))[:, 0]) for n in (k, new))
    assert max(min(a[1], b[1]) - 80.0, 80.0 - max(a[0], b[0])) < 0.5
    drawn = np.sort(frame.local(np.vstack([review._ends(n) for n in (k, new)]))[:, 0])
    assert drawn[0] == pytest.approx(0.0, abs=0.5) and drawn[-1] == pytest.approx(frame.length, abs=0.5)
    review.join(k, new)
    assert len(review.members(0)) == count and error_of(review, k, truth) < 0.06
    drawn = review.conductors[k]["drawn"]
    assert drawn[1] - drawn[0] == pytest.approx(frame.length, abs=1.0)


def test_two_cables_are_not_joined(review):
    a, b = review.members(0)[:2]
    before = json.dumps(review_module._plain(review.conductors))
    with pytest.raises(ReviewError):
        review.join(a, b)
    assert json.dumps(review_module._plain(review.conductors)) == before and not review.changed


def test_too_few_points_change_nothing(review):
    k = review.members(0)[0]
    with pytest.raises(ReviewError, match="at least"):
        review.fit_again(k, only=np.flatnonzero(review.owner == k)[:3])
    assert not review.changed and not review.undo_stack


def test_saved_corrections_are_measured(measured, review):
    """Save, then measure again: the layers follow the review."""
    _scene, paths, _work, folder = measured
    first = min(review.state["places"], key=lambda p: p["distance"])
    k = first["conductor"]
    review.set_status(k, "rejected")
    divided = next(m for m in review.members(1))
    frame = review.frame(1)
    new = review.divide(divided, frame.world(np.array([70.0, 0, 0])))
    review.join(divided, new)                                # leaves a deleted conductor behind
    count = sum(not c.get("deleted") for c in review.conductors)
    review.save()
    assert not review.changed and len(review.conductors) == count
    assert review.state["review_pending"] is True
    assert all(p["conductor"] < count for p in review.state["places"])
    again = Review(review.folder)
    assert (again.owner == review.owner).all()
    job, work = job_of(folder, paths, near_points=False, review=str(review.folder))
    summary = worker.run(job)
    state = results(work)
    assert summary["conductors"] == 5 and not state.get("review_pending")
    assert all(p["conductor"] != k for p in state["places"])
    assert [c["status"] for c in state["conductors"]].count("rejected") == 1


def test_folder_without_result(tmp_path):
    with pytest.raises(ReviewError, match="could not be opened"):
        Review(tmp_path)
