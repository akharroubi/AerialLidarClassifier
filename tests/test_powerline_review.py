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
    path, seen = review.path(k, review.frame(0))
    assert 0.3 < seen.mean() < 0.55                         # the rest is drawn dashed
    assert review.least_sure(k) > 0.02 and error_of(review, k, truth) < 1.0


def test_a_gap_is_drawn_as_a_gap(review):
    k = review.members(0)[0]
    own = np.flatnonzero(review.owner == k)
    u = review.line(k).local(review.wire[own])[0]
    middle = 0.5 * (u.min() + u.max())
    review.owner[own[np.abs(u - middle) < 15]] = -1
    _path, seen = review.path(k, review.frame(0))
    assert seen[0] and seen[-1] and not seen[80] and 0.8 < seen.mean() < 0.9


def test_unsaved_corrections_come_back(review):
    k = review.members(0)[0]
    assert review.aside() is None
    review.set_status(k, "rejected")
    review.spans[1]["accepted"] = [{"kind": "ground", "percent": 14}]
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
    again.save()
    assert again.aside() is not None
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
    kept = review.save_apart()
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
    review.spans[0]["ground_seen"] = 0.8
    review._judged = None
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
    assert review.span_status(0) == "not assessed" and "no conductor" in review.reasons(0)[0]
    review.save()
    assert Review(review.folder).span_status(0) == "not assessed"
    review.conductors[review.members(1)[0]]["goes_on"] = True
    review._judged = None
    assert review.span_status(1) == "partly measured"


def test_the_status_is_the_one_of_the_next_measure(measured, review):
    """After corrections of every kind, the panel and the engine agree."""
    _scene, paths, _work, folder = measured
    a, b, c = review.members(0)
    d, e, f = review.members(1)
    own = np.flatnonzero(review.owner == a)
    u = review.line(a).local(review.wire[own])[0]
    review.fit_again(a, only=own[u < u.min() + 25.0])       # seen on 25 m of 180
    assert review.conductors[a]["status"] == "to check" and review.span_status(0) == "not assessed"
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
    review.conductors[k].update({"deleted": True, "status": "rejected"})
    review.owner[review.owner == k] = -1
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
