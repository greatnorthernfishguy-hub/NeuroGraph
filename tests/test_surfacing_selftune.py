# ---- Changelog ----
# [2026-12-22 21:45] DudeMan CC (Claude Fable 5.2, laptop; quest SQ11, #1308; FOURTH outside review; law review 20626) -- the named status read
# What: markers are keyed on NodeStore.sf_arrival_status (the tuple getters are gone); _why reads the keys plainly.
#       New: a response read by two cause marks is void and said by its cause; a wheel without the status read gives
#       {"wheel_too_old"} and one WARNING, never an exception; a refusal the queue cannot explain is counted as
#       "not_taken_unknown", not as "said again"; status adds up (said = settled + void + open) in one read.
# Why:  review findings 1, 4, 5; design page section 20.
# How:  needs the wheel with sf_arrival_status (ng-tract-rs branch cc-laptop-tuner-arrival-20261222, fourth-review commit).
# [2026-12-22 20:50] DudeMan CC (Claude Fable 5.2, laptop; quest SQ11, #1308; law review 20618) -- the watch keeps no coverage of its own
# What: "watches_closed_unlived" is read only where a wheel still has it (_why adds it to "met no arrival"); the
#       trace-out-in-one-step test is turned round (a watch that met an arrival read whole is scored; with no
#       arrival it is counted as having met none); the third-review marker tells the five-number wheel from the
#       old one by the settle-once function (it would have skipped its tests in silence). New: open arrivals with
#       the queue's step not running are said at the next sync.
# Why:  law review 20618 findings 1 and 8; design page section 19.
# How:  needs the wheel from ng-tract-rs d56ed79.
# [2026-12-22 20:25] DudeMan CC (Claude Fable 5.2, laptop; quest SQ11, #1308; third outside review) -- coverage is on the arrival alone
# What: twelve tests that read "watches_closed_unread" (removed with the watch's own coverage) now read WHY nothing
#       was scored (_why: the arrival void for want of a report, by a gap, by a report that was not whole; the watch
#       unlived; the watch met no arrival), each measured on the new wheel before its expectation was written. The
#       two stall tests are turned round: a stall of the queue's own step no longer closes a watch, because an
#       arrival's parts and the reports' spans wait and the arrival is settled whole when the step runs again.
#       The mark-taken-away test now has an arrival for the missing mark to void. New: a void arrival is said out
#       loud once by sync_tuning.
# Why:  third outside review findings 2, 3, 6; design page section 19.
# How:  needs the wheel with NodeStore.sf_arrival_refusals (ng-tract-rs b044bde).
# [2026-12-22 19:28] DudeMan CC (Claude Fable 5.2, laptop; quest SQ11, #1308) -- tests moved to settlement, two added
# What: helpers and three tests step past a response's end before reading a score or a node's own count (an
#       arrival is settled once, then); an arrival said before the queue's first step is void, so setups take one
#       step first; the hole test expects the arrival void by cause. New: an untaken arrival is counted by why
#       (at the cap, refused, said again); the queue is switched only under the step lock.
# Why:  second outside review findings 7, 8, 9; design page sections 16, 17.
# How:  both new tests fail on the parent engine commit 24d5ec7 and pass here (wheel from ng-tract-rs 9dc555d).
# [2026-12-22 17:34] DudeMan CC (Claude Fable 5.2, laptop; quest SQ11, #1308) -- the settle-once form of the arrival outcome
# What: the cue test reads the arrival's settlement (parts_own_cue, cues_told, settled, void) in place of the
#       removed take-back counters; the arrival slots include at_cap and refused.
# Why:  design docs superpowers/specs/2026-12-21-self-tuner-outcome-design.md sections 16, 17.
# How:  needs the wheel with NodeStore.sf_arrival_ends.
# [2026-12-22 16:00] DudeMan CC (Claude Fable 5.2, laptop; SQ11, #1308; law review #20575 of the arrival outcome) -- tests moved to
#   the repaired rule. What: only first contact says an arrival (a kept deposit, the mind's own reply among them,
#   says none: new test); the queue-off and busy-lock cases each have their own counter (new test); a watch that
#   met an arrival it took no part in is scored when that response is over, so such tests step past its life (69);
#   the arrival a node is shown FOR is off its own count, so (b) equals (a) exactly again; the main test reads the
#   host's showings only (a node that fired is also watched by the queue, apart); two inert firing_rate_ema lines
#   removed (the rule no longer reads it).
# [2026-12-22 02:30] DudeMan CC (Claude Fable 5.2, laptop; SQ11, #1308; FIFTH outside review) -- five tests (a link not yet
#   landed is not the driver; drive the previous firing used up; an input's earlier firing that is the one landing;
#   a cue past the limit is still a cue; a showing before the mind's first step and an unread step).
# [2026-12-22 01:53] DudeMan CC (Claude Fable 5.2, laptop; SQ11, #1308; FOURTH outside review) -- three tests (a link whose delivery
#   has not arrived does not answer for a seed's firing; cues do not pile up along overlapping watches; a step missed
#   right after the showing is a hole).
# [2026-12-22 01:30] DudeMan CC (Claude Fable 5.2, laptop; SQ11, #1308; THIRD outside review) -- its findings on a real mind
#   What: eight tests (a firing re-read by a mark put in the first one's place a step later; cue order between the
#     host's watch and the queue's; a step with neither queue step nor report; a watched node the mark cannot read;
#     a learning showing after one without inputs; lived time running a trace out inside one step; a report older
#     than the one waiting; a recent seed driven by a cue's link). The list of which fail on the reviewed wheel
#     (74f74da) is in the dev log.
# [2026-12-22 01:02] DudeMan CC (Claude Fable 5.2, laptop; SQ11, #1308; SECOND outside review) -- the remaining findings on a real mind
#   What: seven tests (what fired just before the host's showing; a cause laid before it; a hole of one step;
#     ordinary stepping scores every watch; a mark put in the first one's place; a marked node firing by itself;
#     a stall and the watch opened after it). Two older tests follow the wheel: the host's showing of a queued node
#     is a second watch. Six of them fail on the first-round wheel (13d1b2c); the one-step hole and ordinary
#     stepping pass on both (regression guards).
# [2026-11-24] DudeMan CC (Claude Fable 5.2, laptop; SQ11, punch #1251 step 2) -- the self-tuning surfacing queue
#   (graph.config['surfacing_selftune']; ng_tract NodeStore.sf_configure / sf_queue / sf_stats).
# What: on REAL graph steps: (1) a node that grows warm enters the queue and a cooler one does not; a node that
#       fires this step is not a candidate; (2) engagement is graded: a surfaced node is watched 30 steps and scored
#       by its fires above its own running rate (+ whether a recall sweep reached it); the ratio moves by that
#       amount when the window closes; what the host showed can be watched too; (3) the queue holds six; (4) the key off is
#       the existing path and the queue does nothing; (5) a node with nothing showable is passed over at the read;
#       (6) persist_tuning writes the learned ratio into graph.config and a new monitor hands it back to the queue;
#       (7) switching the key off empties the queue and keeps the ratio; (8) a graph without a native node store
#       logs once and stays on the existing path.
# Why:  NeuroGraph tunes its own surfacing threshold (Josh 2026-11-23); port of the original CES Module 3 monitor
#       (docs/archive/surfacing.pdf). The queue's rules themselves are unit-tested in ng-tract-rs surfacing_tune.rs.
# How:  a quiet native graph of unconnected nodes, so every voltage is the test's own.
# [2026-12-21] DudeMan CC (SQ11, punch #1308; design superpowers/specs/2026-12-21-self-tuner-outcome-design.md) --
#   the outcome is no longer "fired again after it was shown".
# What: the tests that score a watch now run on a mind WITH its cause mark (`_marked`), because the outcome is the
#       firings a cause laid AFTER the showing brought, against the node's own usual rate, each weighted by a trace
#       that falls from 1 to 0 over the watch. Pinned: a later cause counts; the cue's own cause, an older cause and
#       an unmarked firing count nothing; a quiet node with a usual rate scores below zero; a mind with no mark
#       scores nothing at all and says so (`outcome.watches_closed_unread`). The old "the cue reached it" bonus is
#       gone with its test. The design's four cases are the last test in the file.
# Why:  Josh 2026-12-21: fix the tuner's signal now (off or wrong it taints every run).
# How:  `_marked` switches the native step on (the mark is stepped there) and gives the stores an EvokedMark;
#       `_bring` lays a cause on a node and lifts it over its firing point.
# -------------------
import logging
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import neuro_foundation as NF  # noqa: E402
from ces_config import CESConfig  # noqa: E402
from surfacing import SurfacingMonitor  # noqa: E402
from tests import test_stability_s as S            # noqa: E402

pytestmark = pytest.mark.skipif(not hasattr(getattr(NF.ng_tract, "NodeStore", None), "sf_configure"),
                                reason="installed ng_tract has no self-tuning surfacing queue")

KEY = "surfacing_selftune"
ENGAGE = -0.012 * 0.04
EXPIRE = 0.008 * 0.04


class _Vdb:
    def __init__(self, bare=()):
        self.bare = set(bare)

    def get(self, nid):
        return None if nid in self.bare else {"content": "what the node " + nid + " holds, in plain words", "metadata": {}}


def _graph(n=12, kind="native"):
    g = S.graph_of(NF, kind)
    # these test nodes have no synapses: without this the orphan sweep removes them after 25 steps, mid-window
    # (a node removed mid-window is dropped unscored, which test_a_node_removed_mid_window... pins)
    g.config["orphan_node_grace_period"] = 10 ** 9
    for i in range(n):
        g.create_node("n%02d" % i)
    return g


def _warm(g, nid, frac):
    node = g.nodes[nid]
    node.voltage = frac * node.threshold


def _mon(g, on=True, bare=()):
    if on:
        g.config[KEY] = True
    return SurfacingMonitor(g, _Vdb(bare), CESConfig())


def _marked(g, old_wheel_skips=True):
    """The mind's cause mark, as the live mind has it (the native step is where the mark is stepped)."""
    if old_wheel_skips and not hasattr(NF.ng_tract.EvokedMark, "driven"):
        pytest.skip("installed ng_tract's cause mark does not say what drove a firing")
    g.config["native_propagation_enabled"] = True
    mark = NF.ng_tract.EvokedMark()
    g.synapses.set_cause_mark(mark)
    return mark


# [2026-12-22 second review] this wheel keeps the queue's watch and the host's showing of one node apart
def _two_watches():
    # [2026-12-22 21:40] keyed on a function's presence (the tuple this read the length of is gone)
    return hasattr(S.graph_of(NF, "native").nodes, "sf_arrival_status")


_TWO_WATCHES = hasattr(getattr(NF.ng_tract, "NodeStore", None), "sf_configure") and _two_watches()
needs_second_review = pytest.mark.skipif(not _TWO_WATCHES, reason="installed ng_tract is older than the second review's fixes")


def _third_review():
    return hasattr(S.graph_of(NF, "native").nodes, "sf_arrival_status")


_THIRD = _TWO_WATCHES and _third_review()
needs_third_review = pytest.mark.skipif(not _THIRD, reason="installed ng_tract is older than the third review's fixes")


def _arrive(g, cause):
    """[2026-12-22] The door says an experience arrived under this cause now (a wheel from before the arrival
    outcome has no such function: nothing is said). True when the queue took it as a new arrival."""
    fn = getattr(g.nodes, "sf_arrival", None)
    return bool(fn(cause, g.timestep)) if fn is not None else False


def _bring(g, mark, nid, cause):
    """An experience arrives under this cause now, reaches the node, and it will fire at the next step."""
    _arrive(g, cause)
    mark.seed(g.nodes, [nid], g.timestep, cause)
    _warm(g, nid, 1.60)


def _usual(g, mark, nid, times=3):
    """[2026-12-22] Before any showing: `times` experiences arrive and the node takes part in each, so its usual
    rate of taking part in an arrival is high (its own count on its own columns)."""
    g.step()                                            # an arrival said before the queue's first step is void
    for i in range(times):
        _bring(g, mark, nid, 500 + 10 * int(nid[-2:], 36) + i)
        _steps(g, 3)                                    # it fires, and is past its refractory steps for the next
    _steps(g, 75)                                       # [2026-12-22] their responses are over: each is settled, and
                                                        # only a settled arrival is on the node's own count


def _trace_sum(scores_from, closes_at, expiry=30.0):
    """The sum of a watch's trace over its steps (1 at the showing, 0 at `expiry` steps)."""
    return sum(max(0.0, 1.0 - k / expiry) for k in range(scores_from, closes_at + 1))


def _ids(mon):
    return [r["node_id"] for r in mon.get_surfaced(100)]


def test_a_warm_node_enters_the_queue_a_cool_one_and_a_firing_one_do_not():
    g = _graph()
    mon = _mon(g)
    _warm(g, "n00", 0.90)       # warm, under its threshold
    _warm(g, "n01", 0.50)       # cool
    _warm(g, "n02", 1.60)       # fires this step
    res = g.step()
    assert "n02" in res.fired_node_ids and "n00" not in res.fired_node_ids
    rows = mon.get_surfaced(100)
    assert [r["node_id"] for r in rows] == ["n00"]
    assert 0.72 <= rows[0]["score"] < 1.0 and "n00" in rows[0]["content"]
    st = mon.tuning_stats()
    assert (st["on"], st["threshold_ratio"], st["total_surfaced"], st["queue_size"]) == (True, 0.72, 1, 1)


def _why(out):
    """[2026-12-22 20:10] Why nothing was scored, as the queue counts it: (arrivals void for want of a report, void
    because a report left a gap, void because a report did not read the response whole, watches that met no
    arrival they could be scored over)."""
    a = out["arrivals"]
    return (a["void_no_report_in_a_queue_step"], a["void_mark_left_a_gap"], a["void_report_not_whole"],
            out["watches_met_no_arrival"])



def _steps(g, n):
    res = None
    for _ in range(n):
        res = g.step()
    return res



def test_engagement_is_graded_against_the_nodes_own_rate():
    g = _graph()
    mark = _marked(g)
    mon = _mon(g)
    _usual(g, mark, "n01")                              # a node that takes part in most arrivals
    _warm(g, "n00", 0.90)
    _warm(g, "n01", 0.90)
    g.step()
    assert sorted(_ids(mon)) == ["n00", "n01"]
    _warm(g, "n01", 0.05)                               # n01 goes quiet
    g.step()                                            # the showing is now behind us
    _bring(g, mark, "n00", 9)                           # an experience arrives; n00 (which rarely takes part) does
    res = g.step()
    assert "n00" in res.fired_node_ids
    st = mon.tuning_stats()
    assert (st["total_scored"], st["threshold_ratio"], st["watching"]) == (0, 0.72, 2)   # nothing moves yet
    _steps(g, 110)                                       # their watches close
    by = {s["node_id"]: s for s in mon.engagement_scores()}
    assert by["n00"]["fires"] == 1 and 0.8 < by["n00"]["excess"] < 1.0      # one firing, weighted by the trace
    assert by["n00"]["engagement"] == pytest.approx(by["n00"]["excess"] / 2.0)
    assert by["n01"]["fires"] == 0 and -0.8 < by["n01"]["excess"] < -0.6    # its own usual rate x the trace, unmet
    assert 0.7 < by["n01"]["usual_rate_per_arrival"] < 0.8 and by["n00"]["usual_rate_per_arrival"] < 0.05
    assert by["n01"]["engagement"] == pytest.approx(by["n01"]["excess"] / 2.0)
    assert by["n00"]["source"] == "queue"
    st = mon.tuning_stats()
    assert (st["total_scored"], st["total_engaged"], st["total_unused"], st["watching"]) == (2, 1, 1, 0)
    assert st["threshold_ratio"] == pytest.approx(
        0.72 + by["n00"]["engagement"] * ENGAGE - by["n01"]["engagement"] * EXPIRE, abs=1e-12)
    out = st["outcome"]
    assert (out["counted_later"], out["cues_own_cause"], out["no_cause"]) == (1, 0, 0)
    assert mon.engagement_scores(drain=True) and mon.engagement_scores() == []


def test_a_node_over_its_own_threshold_but_held_down_is_not_a_candidate():
    g = _graph()
    mon = _mon(g)
    node = g.nodes["n00"]
    node.voltage = 1.5 * node.threshold
    node.refractory_remaining = 3                       # over threshold and cannot fire
    _warm(g, "n01", 0.90)
    res = g.step()
    assert "n00" not in res.fired_node_ids and _ids(mon) == ["n01"]



def test_the_host_can_have_what_it_showed_watched_and_scored():
    g = _graph()
    mark = _marked(g)
    mon = _mon(g)
    g.step()
    assert mon.note_shown(["n05", "n06", "no-such-node", ""]) == 2
    assert mon.note_shown(["n05"]) == 0                 # already being watched
    g.step()
    _bring(g, mark, "n05", 9)                           # a later cause brings n05 up
    _steps(g, 110)
    by = {s["node_id"]: s for s in mon.engagement_scores()}
    assert by["n05"]["source"] == "shown" and by["n05"]["engagement"] == pytest.approx(by["n05"]["excess"] / 2.0)
    assert 0.4 < by["n05"]["engagement"] < 0.5
    assert by["n06"]["engagement"] == 0.0
    assert mon.tuning_stats()["threshold_ratio"] == 0.72    # what the host showed does not move the queue's ratio


def test_on_a_mind_with_no_cause_mark_nothing_is_scored_and_the_status_says_so():
    g = _graph()
    mon = _mon(g)
    _warm(g, "n00", 0.90)                               # into the queue
    g.step()
    assert mon.note_shown(["n05"]) == 1
    _warm(g, "n05", 1.60)                               # it fires; nothing can say what drove it
    _steps(g, 110)
    assert mon.engagement_scores() == []
    st = mon.tuning_stats()
    assert (st["total_scored"], st["threshold_ratio"], st["watching"]) == (0, 0.72, 0)
    assert _why(st["outcome"]) == (0, 0, 0, 2) and st["outcome"]["firings_reported"] == 0   # no step read after either showing
    assert st["outcome"]["mark_read_to"] is None


def test_the_cues_own_cause_an_older_cause_and_an_unmarked_firing_count_nothing():
    g = _graph()
    mark = _marked(g)
    mon = _mon(g)
    g.step()
    mark.seed(g.nodes, ["n08"], g.timestep, 5)          # cause 5 is laid on n08 BEFORE the showing; n08 is still quiet
    g.step()
    assert mon.note_shown(["n05", "n06", "n07", "n08"], learn=False, cue_source=7) == 4
    g.step()
    assert mark.seed(g.nodes, ["no-such-node"], g.timestep, 5) == 0     # a laying that marks nothing is no laying
    _bring(g, mark, "n05", 9)                           # a later cause
    _bring(g, mark, "n06", 7)                           # the cue's own cause, laid again
    _warm(g, "n07", 1.60)                               # fires with no cause at all
    _warm(g, "n08", 1.60)                               # fires under the cause laid before the showing
    res = g.step()
    assert {"n05", "n06", "n07", "n08"} <= set(res.fired_node_ids)
    _steps(g, 110)
    by = {s["node_id"]: s for s in mon.engagement_scores()}
    assert by["n05"]["excess"] > 0.8
    assert by["n06"]["excess"] == 0.0 and by["n07"]["excess"] == 0.0 and by["n08"]["excess"] == 0.0
    assert [by[n]["fires"] for n in ("n06", "n07", "n08")] == [1, 1, 1]   # they did fire: it is the cause that is asked
    out = mon.tuning_stats()["outcome"]
    assert (out["firings_reported"], out["counted_later"], out["cues_own_cause"], out["no_cause"],
            out["no_such_arrival"]) == (4, 1, 1, 1, 1)


def test_the_queue_holds_six_warmest_first():
    g = _graph()
    mon = _mon(g)
    for i in range(9):
        _warm(g, "n%02d" % i, 0.80 + 0.01 * i)
    g.step()
    assert _ids(mon) == ["n08", "n07", "n06", "n05", "n04", "n03"]
    assert mon.get_surfaced(2)[1]["node_id"] == "n07" and len(mon.get_surfaced(2)) == 2


def test_key_off_is_the_existing_path_and_the_queue_does_nothing():
    g = _graph()
    mon = _mon(g, on=False)
    _warm(g, "n00", 0.90)
    g.step()
    assert mon.get_surfaced(100) == [] and mon.tuning_stats() is None
    assert g.nodes.sf_stats()[0] is False and g.nodes.sf_queue() == []
    assert mon.persist_tuning() is None and "surfacing_threshold_ratio" not in g.config


def test_a_node_with_nothing_showable_is_passed_over_at_the_read():
    g = _graph()
    mon = _mon(g, bare=("n00",))
    _warm(g, "n00", 0.95)
    _warm(g, "n01", 0.90)
    g.step()
    assert _ids(mon) == ["n01"] and mon.tuning_stats()["queue_size"] == 2



def _one_unused_outcome(g, mark, mon):
    """A queued node that usually takes part stays quiet when an experience arrives: the ratio moves up by its
    shortfall."""
    _usual(g, mark, "n00")
    _warm(g, "n00", 0.90)
    g.step()
    _warm(g, "n00", 0.05)
    _arrive(g, 99)
    _steps(g, 110)
    (score,) = mon.engagement_scores()
    assert score["engagement"] < 0
    return 0.72 - score["engagement"] * EXPIRE


def test_the_learned_ratio_is_saved_to_config_and_handed_back_to_a_new_queue():
    g = _graph()
    mark = _marked(g)
    mon = _mon(g)
    moved = _one_unused_outcome(g, mark, mon)
    ratio = mon.persist_tuning()
    assert ratio > 0.72 and ratio == pytest.approx(moved, abs=1e-12) and g.config["surfacing_threshold_ratio"] == ratio

    g2 = _graph()
    g2.config["surfacing_threshold_ratio"] = 0.6
    mon2 = _mon(g2)
    assert mon2.tuning_stats()["threshold_ratio"] == 0.6
    g3 = _graph()
    g3.config["surfacing_threshold_ratio"] = 7.0        # out of bounds: clamped by the queue
    assert _mon(g3).tuning_stats()["threshold_ratio"] == 0.92


def test_switching_the_key_off_empties_the_queue_and_keeps_the_ratio():
    g = _graph()
    mon = _mon(g)
    g.config["surfacing_threshold_ratio"] = 0.5
    mon2 = SurfacingMonitor(g, _Vdb(), CESConfig())     # a second monitor on the same graph: the queue is the store's
    _warm(g, "n00", 0.90)
    g.step()
    assert _ids(mon) == ["n00"]
    g.config[KEY] = False
    assert mon.get_surfaced(100) == []                  # the read stops at once ...
    assert g.nodes.sf_stats()[0] is True                # ... and does not touch the switch
    assert mon.sync_tuning() is False
    assert g.nodes.sf_queue() == [] and g.nodes.sf_stats()[0] is False
    assert g.nodes.sf_stats()[1] == 0.72 and mon2 is not None


def test_a_graph_without_a_native_node_store_logs_once_and_stays_on_the_existing_path(caplog):
    g = _graph(kind="dict")
    with caplog.at_level(logging.ERROR):
        mon = _mon(g)
        _warm(g, "n00", 0.90)
        g.step()
        assert mon.get_surfaced(100) == [] and mon.get_surfaced(100) == []
    assert caplog.text.count("surfacing_selftune is on but") == 1


def test_reads_never_switch_the_queue_only_sync_does():
    g = _graph()
    mon = _mon(g, on=False)
    g.config[KEY] = True                                # the key turns on after construction
    assert mon.tuning_stats() is None and mon.persist_tuning() is None and mon.get_surfaced(100) == []
    assert g.nodes.sf_stats()[0] is False and "surfacing_threshold_ratio" not in g.config
    assert mon.sync_tuning() is True and g.nodes.sf_stats()[0] is True
    _warm(g, "n00", 0.90)
    g.step()
    assert _ids(mon) == ["n00"]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), "not a number", None])
def test_a_saved_ratio_that_is_not_a_finite_number_is_ignored(bad):
    g = _graph()
    g.config["surfacing_threshold_ratio"] = bad
    assert _mon(g).tuning_stats()["threshold_ratio"] == 0.72


def test_a_restore_while_on_takes_the_restored_ratio_at_the_next_sync(tmp_path):
    g = _graph()
    mark = _marked(g)
    mon = _mon(g)
    moved = _one_unused_outcome(g, mark, mon)                 # the ratio has moved
    learned = mon.persist_tuning()
    assert learned > 0.72 and learned == pytest.approx(moved, abs=1e-12)
    path = str(tmp_path / "c.msgpack")
    g.checkpoint(path)
    g.config["surfacing_threshold_ratio"] = 0.5         # a different value in memory, then restore over it
    g.nodes.sf_configure(True, 0.5)
    g.restore(path)
    assert g.nodes.sf_stats()[0] is False               # the restore put the queue back to off / defaults
    assert mon.persist_tuning() is None                 # nothing is written while it is off
    g.config[KEY] = True
    assert mon.sync_tuning() is True
    assert mon.tuning_stats()["threshold_ratio"] == pytest.approx(learned, abs=1e-12)





def test_a_failing_read_falls_through_to_the_existing_paths(caplog):
    g = _graph()
    mon = _mon(g)
    mon._selftune_surfaced = lambda n: (_ for _ in ()).throw(RuntimeError("boom"))
    with caplog.at_level(logging.ERROR):
        assert mon.get_surfaced(100) == [] and mon.get_surfaced(100) == []
    assert caplog.text.count("could not be read") == 1


# ---- [2026-11-24 evening] the salience weights tune themselves (crate surfacing_tune.rs Weights) ----

BOOT = [0.5, 0.3, 0.2, 2.0, 10.0]


def test_the_weights_start_at_the_values_in_force_and_are_not_readable_while_off():
    g = _graph()
    off = _mon(g, on=False)
    assert off.tuned_weights() is None
    g2 = _graph()
    w = _mon(g2).tuned_weights()
    assert w["values"] == BOOT and w["competence"] == [0.0] * 5 and w["outcomes"] == [0] * 5 and w["cycles"] == 0
    assert w["names"][1] == "weight_excitability" and w["last_mean_engagement"] is None



def _shown_half_brought_up(g, mark, mon, learn):
    shown = ["n%02d" % i for i in range(24)]
    for i, nid in enumerate(shown):                     # half excitable, half not; no hyperedges; nothing has fired
        g.nodes[nid].intrinsic_excitability = 1.5 if i % 2 == 0 else 0.5
    g.step()
    assert mon.note_shown(shown, learn=learn) == 24
    g.step()
    for i, nid in enumerate(shown):
        if i % 2 == 0:
            _bring(g, mark, nid, 9)                     # a later cause brings the excitable ones up
    _steps(g, 110)
    return shown


def test_a_weight_whose_term_goes_with_engagement_is_raised_by_the_tuningsocket_step():
    g = _graph(n=30)
    mark = _marked(g)
    mon = _mon(g)
    _shown_half_brought_up(g, mark, mon, True)
    scores = mon.engagement_scores()
    assert len(scores) == 24 and all(s["source"] == "shown" for s in scores)
    mean = sum(s["engagement"] for s in scores) / 24.0
    assert 0.2 < mean < 0.25                            # half brought up by a later cause, half not at all
    w = mon.tuned_weights()
    assert w["cycles"] == 1 and w["last_mean_engagement"] == pytest.approx(mean)
    assert w["values"][1] == pytest.approx(0.3 * 1.02)  # excitability went with engagement: +2 % at zero competence
    assert w["values"][0] == 0.5 and w["values"][2] == 0.2 and w["values"][3:] == [2.0, 10.0]   # no spread: untouched
    assert w["outcomes"] == [0] * 5                     # judged at the next cycle


def test_the_tuned_weights_ride_in_the_config_across_a_restart_and_a_bad_record_is_ignored(caplog):
    g = _graph()
    mon = _mon(g)
    g.nodes.sf_restore_weights([0.7, 0.25, 0.4, 3.0, 20.0], [0.2, 0.1, 0.0, 0.3, 0.0], [6, 2, 0, 5, 0])
    mon.persist_tuning()
    saved = g.config["surfacing_tuned_weights"]
    assert saved == {"values": [0.7, 0.25, 0.4, 3.0, 20.0], "competence": [0.2, 0.1, 0.0, 0.3, 0.0], "outcomes": [6, 2, 0, 5, 0]}
    g2 = _graph()
    g2.config["surfacing_tuned_weights"] = saved
    w = _mon(g2).tuned_weights()
    assert w["values"] == saved["values"] and w["competence"] == saved["competence"] and w["outcomes"] == saved["outcomes"]
    for bad in ({"values": [1.0]}, {"values": "x", "competence": [], "outcomes": []}, "nonsense"):
        g3 = _graph()
        g3.config["surfacing_tuned_weights"] = bad
        with caplog.at_level(logging.WARNING):
            assert _mon(g3).tuned_weights()["values"] == BOOT


def test_with_the_tuner_on_the_fired_reading_and_the_warm_reading_take_turns():
    g = _graph()
    g.config["surfacing_native_scan"] = True
    mon = _mon(g)
    _warm(g, "n00", 1.60)                               # fires: the fired reading
    _warm(g, "n01", 1.60)
    _warm(g, "n02", 0.90)                               # warm, does not fire: the warm reading
    res = g.step()
    assert {"n00", "n01"} <= set(res.fired_node_ids) and "n02" not in res.fired_node_ids
    ids = _ids(mon)
    assert set(ids) == {"n00", "n01", "n02"} and ids[1] == "n02" and ids[0] in ("n00", "n01")
    assert [r["node_id"] for r in mon.get_surfaced(2)] == ids[:2]


def test_the_fired_reading_ranks_with_the_tuned_cap():
    g = _graph()
    g.config["surfacing_native_scan"] = True
    mon = _mon(g)
    g.nodes["n00"].intrinsic_excitability = 4.0
    g.nodes["n01"].intrinsic_excitability = 2.0
    _warm(g, "n00", 1.60)
    _warm(g, "n01", 1.60)
    g.step()
    tie = {r["node_id"]: r["score"] for r in mon.get_surfaced(10)}
    assert tie["n00"] == tie["n01"]                     # the formula's cap of 2.0 cannot tell them apart
    g.nodes.sf_restore_weights([0.5, 0.3, 0.2, 5.0, 10.0], [0.0] * 5, [0] * 5)
    wide = {r["node_id"]: r["score"] for r in mon.get_surfaced(10)}
    assert wide["n00"] > wide["n01"]



def test_nodes_shown_without_learn_are_scored_but_do_not_teach_the_weights():
    g = _graph(n=30)
    mark = _marked(g)
    mon = _mon(g)
    _shown_half_brought_up(g, mark, mon, False)
    assert len(mon.engagement_scores()) == 24
    w = mon.tuned_weights()
    assert w["cycles"] == 0 and w["values"] == BOOT


def test_a_queued_node_the_host_then_shows_gets_a_watch_of_its_own_once():
    g = _graph()
    mon = _mon(g)
    _warm(g, "n00", 0.90)
    g.step()
    assert _ids(mon) == ["n00"]                         # in the queue: already being watched, without its inputs
    assert mon.note_shown(["n00"]) == 1                 # the host shows it
    assert mon.note_shown(["n00"]) == 0                 # once
    if not _TWO_WATCHES:
        assert mon.tuning_stats()["watching"] == 1      # older wheel: the one watch took the inputs
        return
    # [2026-12-22 second review] the host's showing is a watch of its own (own start, usual rate and fade): what the
    # queue's watch had already seen cannot reach the weights
    assert mon.tuning_stats()["watching"] == 2


def test_a_node_removed_mid_window_is_dropped_without_a_score():
    g = _graph()
    _marked(g)
    mon = _mon(g)
    assert mon.note_shown(["n05", "n06"], learn=False) == 2
    g.step()
    _arrive(g, 99)                                      # an experience arrives; neither takes part
    g.remove_node("n05")
    _steps(g, 110)
    assert [s["node_id"] for s in mon.engagement_scores()] == ["n06"]
    assert mon.tuning_stats()["watch_dropped"] == 1


def test_the_open_cycles_sample_count_is_reported_when_the_wheel_has_it():
    g = _graph()
    _marked(g)
    mon = _mon(g)
    tw = mon.tuned_weights()
    if not hasattr(g.nodes, "sf_weights_samples"):
        assert "samples_in_cycle" not in tw
        return
    assert tw["samples_in_cycle"] == 0
    _warm(g, "n00", 0.90)
    g.step()
    assert mon.note_shown(["n00", "n01"], learn=True) >= 1
    _arrive(g, 99)
    _steps(g, 110)
    assert mon.tuned_weights()["samples_in_cycle"] >= 1 and mon.tuned_weights()["cycles"] == 0


# ---- [2026-12-21] the design's own four cases, on a small real mind with real links (design section 5) ----

def test_only_a_later_arrival_reaching_a_shown_node_scores_above_zero():
    """One node shown, then (a) experiences arrive and it takes part in none, (b) the cue's own cause fires it
    again, (c) later turns' causes reach it down a link, in more arrivals than is usual for it, (d) a node that
    takes part in a few. Only (c) is clearly above zero; (a) is below; (b) is the same as (a): the cue's own
    refiring is credited nothing."""
    g = _graph(n=4)
    mark = _marked(g, old_wheel_skips=False)
    for nid in ("a", "b", "c", "d", "later"):
        g.create_node(nid)
    g.create_synapse("later", "c", weight=2.0, delay=1) # what a later turn deposits is tied to c
    mon = _mon(g)
    g.step()                                            # (an arrival said before the queue's first step is void)
    for i, nid in enumerate(("a", "b", "c", "d")):      # each has the same usual rate: it took part in 3 of 12 arrivals
        for j in range(3):
            _bring(g, mark, nid, 600 + 10 * i + j)
            _steps(g, 3)
    _steps(g, 70)                                       # those responses are over
    assert mon.note_shown(["a", "b", "c", "d"], learn=False, cue_source=7) == 4
    g.step()
    for k in range(33):
        if k == 0:
            _bring(g, mark, "b", 7)                     # (b) the cue's own cause again
        if k in (0, 4, 8, 12):
            _bring(g, mark, "later", 9 + k)             # (c) later turns arrive on THEIR node; c is reached
        if k in (4, 14, 24):
            _bring(g, mark, "d", 30 + k)                # (d) three more arrivals; d takes part in those
        g.step()
    _steps(g, 80)                                       # the responses they met are over: the watches are scored
    # (the host's showings; a node that fired may also have entered the queue and been watched there, apart)
    by = {s["node_id"]: s for s in mon.engagement_scores() if s["source"] == "shown"}
    assert set(by) == {"a", "b", "c", "d"}
    assert all(0.15 < by[n]["usual_rate_per_arrival"] < 0.35 for n in by)
    assert by["c"]["fires"] == 4 and by["c"]["excess"] > 1.0   # in four arrivals, where one in four is usual
    assert by["a"]["fires"] == 0 and by["a"]["excess"] < -0.8
    # (b) fired, and that counts as nothing at all: the arrival a node is shown FOR is neither in its outcome nor
    # on its own count
    assert by["b"]["fires"] >= 1 and by["b"]["excess"] == pytest.approx(by["a"]["excess"])
    assert by["d"]["fires"] == 3 and by["a"]["excess"] < by["d"]["excess"] < by["c"]["excess"]
    out = mon.tuning_stats()["outcome"]
    assert out["cues_own_cause"] >= 1 and out["arrivals"]["said"] == 12 + 8


# ---- [2026-12-22] outside review of the new outcome (Codex): each finding as it shows on a real mind ----

def test_a_cue_cannot_earn_credit_through_a_node_another_cause_marked():
    """x was marked by cause 9. Later the cue's own cause 7 drives p -> x -> y. y's mark takes x's source (9), and
    what DROVE y's firing is still 7: the shown node y is not credited."""
    g = _graph(n=2)
    mark = _marked(g)
    for nid in ("p", "x", "y"):
        g.create_node(nid)
    g.create_synapse("p", "x", weight=2.0, delay=1)
    g.create_synapse("x", "y", weight=2.0, delay=1)
    mon = _mon(g)
    g.step()
    assert mon.note_shown(["y"], learn=False, cue_source=7) == 1
    g.step()
    _arrive(g, 99)                                      # another experience arrives; y takes no part
    mark.seed(g.nodes, ["x"], g.timestep, 9)            # a later cause marks x (x stays quiet; y is not reached)
    _steps(g, 6)                                        # longer than the mark looks back
    _bring(g, mark, "p", 7)                             # the cue's own cause: p, then x, then y
    fired = set()
    for _ in range(4):
        fired |= set(g.step().fired_node_ids)
    assert {"p", "x", "y"} <= fired
    _steps(g, 110)
    (score,) = mon.engagement_scores()
    assert score["fires"] >= 1 and score["excess"] == 0.0
    out = mon.tuning_stats()["outcome"]
    assert out["counted_later"] == 0 and out["cues_own_cause"] >= 1


def test_what_a_cause_brought_a_queued_node_is_left_out_when_that_cause_becomes_its_cue():
    g = _graph()
    mark = _marked(g)
    mon = _mon(g)
    _warm(g, "n00", 0.90)
    g.step()
    assert _ids(mon) == ["n00"]                         # in the queue: watched
    g.step()
    _bring(g, mark, "n00", 7)                           # a prompt's cause brings it up ...
    g.step()
    g.step()
    # its part is on that arrival's own record, on nothing else yet: the response is still going on
    assert mon.tuning_stats()["outcome"]["counted_later"] == 0
    assert mon.note_shown(["n00"], cue_source=7) == 1   # ... and the host then shows it for that same prompt
    _arrive(g, 99)                                      # another experience arrives; n00 takes no part in it
    _steps(g, 110)
    scores = mon.engagement_scores()
    assert len(scores) == (2 if _TWO_WATCHES else 1)    # the queue's watch, and the host's own
    by = {sc["source"]: sc for sc in scores}
    # the part it took in its cue's arrival is not "what followed", and (law review 20575) is not on its own count
    # either: at that arrival's settlement its one record says "this node's cue" to the watch and the count alike.
    # What is left is one arrival it took no part in, by a node that has never taken part in any. Nothing is
    # usual for it yet, so it is scored at zero, not down, and the entry ratio does not move
    out = mon.tuning_stats()["outcome"]
    assert (out["arrivals"]["parts_own_cue"], out["arrivals"]["cues_told"]) == (1, 1)
    assert (out["arrivals"]["settled"], out["arrivals"]["void"]) == (2, 0)
    assert by["queue"]["excess"] == 0.0 and by["queue"]["usual_rate_per_arrival"] == 0.0
    assert mon.tuning_stats()["threshold_ratio"] == pytest.approx(0.72)
    if _TWO_WATCHES:
        assert by["shown"]["excess"] == 0.0
    assert mon.tuning_stats()["outcome"]["counted_later"] == 0      # no watch was given a part: its only one was its cue's


def test_when_the_queues_own_step_stops_running_an_arrivals_parts_wait_and_it_is_settled_when_the_step_runs_again():
    """With a pre_fire handler the engine detects firing in Python and the queue's step does not run, while the
    cause mark goes on reporting. [2026-12-22 third outside review] Whether a response was read whole is kept on
    the arrival alone: the reports' spans (joined into one) and the parts given to open arrivals wait, so an arrival
    said in the stall is settled from its whole record when the step runs again, and the watch is scored over it.
    Only the watch's own firing notes are thrown away (counted). Before: the stall closed the watch unscored."""
    g = _graph()
    mark = _marked(g)
    mon = _mon(g)
    g.step()
    assert mon.note_shown(["n05"], learn=False) == 1
    g.step()
    g.register_event_handler("pre_fire", lambda **kw: 0.0)
    _bring(g, mark, "n05", 9)
    _steps(g, 40)                                       # the queue's step is not running
    assert mon.tuning_stats()["steps"] <= 3
    g._event_handlers["pre_fire"].clear()
    _bring(g, mark, "n05", 10)
    _steps(g, 120)
    assert [sc["node_id"] for sc in mon.engagement_scores()] == ["n05"]
    out = mon.tuning_stats()["outcome"]
    arr = out["arrivals"]
    assert (arr["said"], arr["settled"], arr["void"], arr["parts_counted"]) == (2, 2, 0, 2)
    assert out["watches_closed_broken"] == 0 and out["counted_later"] == 2 and out["reports_thrown_away"] >= 1
    assert mon.tuning_stats()["watching"] == 0


def test_a_lived_clock_that_does_not_tick_cannot_hold_a_watch_open():
    g = _graph()
    _marked(g)
    mon = _mon(g)
    g.nodes.set_lived_time(True)                        # on, and its sensor never runs on this mind: it never ticks
    g.step()
    assert mon.note_shown(["n05"], learn=False) == 1
    _arrive(g, 99)
    _steps(g, 110)
    assert mon.tuning_stats()["watching"] == 0 and len(mon.engagement_scores()) == 1


def test_a_second_mark_stepped_beside_the_minds_own_tells_the_queue_nothing():
    g = _graph()
    mark = _marked(g)
    other = NF.ng_tract.EvokedMark()
    mon = _mon(g)
    g.step()
    assert mon.note_shown(["n05"], learn=False) == 1
    g.step()
    _bring(g, mark, "n05", 9)
    other.seed(g.nodes, ["n05"], g.timestep, 9)
    g.step()
    other.step(g.nodes, g.synapses, g.timestep)         # a second reader of the same firing
    _steps(g, 110)
    (score,) = mon.engagement_scores()
    assert score["fires"] == 1 and 0.8 < score["excess"] < 1.0      # one firing, counted once
    assert mon.tuning_stats()["outcome"]["firings_reported"] == 1


def test_a_mark_taken_away_mid_watch_leaves_the_watch_unscored():
    g = _graph()
    _marked(g)
    mon = _mon(g)
    g.step()
    assert mon.note_shown(["n05"], learn=False) == 1
    _steps(g, 3)
    g.synapses.set_cause_mark(None)                     # nothing can say what drives a firing from here on
    _arrive(g, 99)                                      # [2026-12-22 20:40] an experience arrives; nothing reads its response
    _steps(g, 110)
    assert mon.engagement_scores() == []
    out = mon.tuning_stats()["outcome"]
    assert _why(out) == (1, 0, 0, 1)                 # the arrival is void for want of a report; nothing is left to score over
    assert (out["arrivals"]["said"], out["arrivals"]["settled"], out["arrivals"]["watches_that_met_a_void"]) == (1, 0, 1)


@pytest.mark.skipif(getattr(NF.ng_tract.NodeStore, "sf_arrival_status", None) is None,
                    reason="installed ng_tract is older than the third review's arrival counters")
def test_a_void_arrival_is_said_out_loud_once_by_its_cause_and_not_again_at_every_sync(caplog):
    """[2026-12-22 third outside review, finding 6] A void arrival scores nobody. The host's own clock
    (sync_tuning, before each save) says so with the cause, the first time and not again until a hundred more."""
    g = _graph()
    _marked(g)
    mon = _mon(g)
    g.step()
    g.synapses.set_cause_mark(None)                     # nothing reads the response
    _arrive(g, 99)
    _steps(g, 110)
    with caplog.at_level("WARNING", logger="neurograph.ces.surfacing"):
        mon.sync_tuning()
        mon.sync_tuning()
    said = [r.getMessage() for r in caplog.records if "VOID" in r.getMessage()]
    assert len(said) == 1 and "no report of the cause mark" in said[0] and "1 arrivals were said" in said[0]


@pytest.mark.skipif(getattr(NF.ng_tract.NodeStore, "sf_arrival_status", None) is None,
                    reason="installed ng_tract is older than the third review's arrival counters")
def test_arrivals_left_open_while_the_queues_step_does_not_run_are_said_at_the_next_sync(caplog):
    """[2026-12-22 20:45, law review 20618 finding 8] Nothing settles or goes void while the queue's own step does
    not run, so no void would ever be said. The host's sync says it when the step count has not moved since the
    sync before and arrivals are open; not while the mind steps."""
    g = _graph()
    _marked(g)
    mon = _mon(g)
    g.step()
    _arrive(g, 99)
    with caplog.at_level("WARNING", logger="neurograph.ces.surfacing"):
        mon.sync_tuning()
        g.step()
        mon.sync_tuning()                               # the mind stepped in between: nothing to say
        assert not [r for r in caplog.records if "has not" in r.getMessage()]
        mon.sync_tuning()                               # and now it did not
    said = [r.getMessage() for r in caplog.records if "has not" in r.getMessage()]
    assert len(said) == 1 and "1 arrival(s) are open" in said[0] and "LAW 8" in said[0]


# ---- [2026-12-22] second outside review (Codex): each remaining finding as it shows on a real mind ----

@needs_second_review
def test_what_fired_just_before_the_hosts_showing_teaches_the_weights_nothing():
    """Finding 1. A queued node fires under cause 9; the mark's report on that firing is still waiting when the host
    shows the node for another cue. The queue's own watch keeps the firing; the host's watch (the one whose outcome
    reaches the weights) starts at the showing and saw nothing follow."""
    g = _graph()
    mark = _marked(g)
    mon = _mon(g)
    _warm(g, "n00", 0.90)
    g.step()
    assert _ids(mon) == ["n00"]
    g.step()
    _bring(g, mark, "n00", 9)
    assert "n00" in g.step().fired_node_ids             # fired; the report on it waits for the queue's next step
    assert mon.note_shown(["n00"], learn=True, cue_source=7) == 1
    _arrive(g, 98)                                      # another experience arrives after the host's showing; no part taken
    _steps(g, 110)
    by = {sc["source"]: sc for sc in mon.engagement_scores()}
    assert set(by) == {"queue", "shown"}
    assert by["queue"]["excess"] > 0.3                  # the queue showed it first, and it took part in what then arrived
    assert by["shown"]["excess"] <= 0.0                 # it took no part in what followed the host's showing
    out = mon.tuning_stats()["outcome"]
    assert out["counted_later"] == 1 and "watches_closed_unread" not in out


@needs_second_review
def test_an_arrival_before_the_hosts_showing_of_a_queued_node_teaches_the_weights_nothing():
    """Finding 1, second form: the cause is laid, the host shows the queued node, and only then the node fires."""
    g = _graph()
    mark = _marked(g)
    g.create_node("pre")
    g.create_synapse("pre", "n00", weight=2.0, delay=1)
    mon = _mon(g)
    _warm(g, "n00", 0.90)
    g.step()
    assert _ids(mon) == ["n00"]
    g.step()
    _bring(g, mark, "pre", 9)                           # laid now; pre fires at the next step, n00 the step after
    assert "pre" in g.step().fired_node_ids
    assert mon.note_shown(["n00"], learn=True) == 1     # shown between the two
    assert "n00" in g.step().fired_node_ids
    _steps(g, 110)
    by = {sc["source"]: sc for sc in mon.engagement_scores()}
    # [2026-12-22] the host's watch met no arrival (9 arrived before its showing): it is not scored at all
    assert set(by) == {"queue"} and by["queue"]["excess"] > 0.5
    out = mon.tuning_stats()["outcome"]
    assert out["no_such_arrival"] == 1 and out["counted_later"] == 1 and out["watches_met_no_arrival"] == 1
    assert mon.tuned_weights().get("samples_in_cycle", 0) == 0 and mon.tuned_weights()["cycles"] == 0


@needs_second_review
def test_one_step_the_mark_did_not_report_on_leaves_the_watch_unscored():
    """Finding 3. The mark is away for ONE step of a watch (not its first) and then reports again, a later cause's
    firing included: the record has a hole and the watch is not scored. (The first queue step after a showing
    carries the report on firings from before it and need not cover the watch.)"""
    g = _graph()
    mark = _marked(g)
    mon = _mon(g)
    g.step()
    assert mon.note_shown(["n05"], learn=False) == 1
    _steps(g, 2)
    g.synapses.set_cause_mark(None)
    g.step()                                            # no report on this step
    g.synapses.set_cause_mark(mark)
    _bring(g, mark, "n05", 9)
    _steps(g, 110)
    assert mon.engagement_scores() == []
    out = mon.tuning_stats()["outcome"]
    # [2026-12-22] settle-once: the mark reports one step behind, so the queue step after it is put back brings no
    # report while the arrival's response is going on. That arrival is void for everyone, by its cause, and the
    # part n05 took in it is counted nowhere (before: counted, on a watch that was then thrown away).
    arr = out["arrivals"]
    assert _why(out) == (1, 0, 0, 1) and out["counted_later"] == 0
    assert (arr["said"], arr["settled"], arr["void"], arr["void_no_report_in_a_queue_step"]) == (1, 0, 1, 1)
    assert arr["watches_that_met_a_void"] == 1 and arr["parts_counted"] == 0


@needs_second_review
def test_ordinary_stepping_leaves_no_watch_unscored():
    """The other side of finding 3: with the mark reporting every step, every watch closes scored, the queue's and
    the host's, opened at any point between steps."""
    g = _graph(n=30)
    _marked(g)
    mon = _mon(g)
    shown = 0
    for k in range(12):
        _warm(g, "n%02d" % k, 0.90)
        g.step()
        shown += mon.note_shown(["n%02d" % (12 + k)], learn=False)
    _arrive(g, 99)                                      # an experience arrives while all of them are open
    _steps(g, 110)
    st = mon.tuning_stats()
    assert shown == 12 and st["watching"] == 0
    assert "watches_closed_unread" not in st["outcome"] and st["outcome"]["watches_closed_broken"] == 0
    assert st["total_scored"] == 12 + st["total_surfaced"]


@needs_second_review
def test_a_mark_put_in_the_first_ones_place_and_stepped_over_the_same_firing_is_not_a_second_report():
    """Finding 4. After the step's own report, another mark is attached and stepped by hand over the same step:
    one firing, counted once; the repeat is ignored and counted."""
    g = _graph()
    mark = _marked(g)
    mon = _mon(g)
    g.step()
    assert mon.note_shown(["n05"], learn=False) == 1
    g.step()
    _bring(g, mark, "n05", 9)
    laid = g.timestep
    assert "n05" in g.step().fired_node_ids
    other = NF.ng_tract.EvokedMark()
    other.seed(g.nodes, ["n05"], laid, 9)
    g.synapses.set_cause_mark(other)
    other.step(g.nodes, g.synapses, g.timestep)         # the same step, read again by the mark now attached
    _steps(g, 110)
    out = mon.tuning_stats()["outcome"]
    assert out["firings_reported"] == 1 and out["reports_repeated"] == 1
    # [2026-12-22 22:26] two marks read this one response, so nobody read it whole: it is void, said by its cause,
    # and scores nobody (fourth outside review; before that the first mark's reading was taken as the whole).
    assert mon.engagement_scores() == [] and out["arrivals"]["void_reader_changed"] == 1
    assert (out["arrivals"]["said"], out["arrivals"]["void"]) == (1, 1)


@needs_second_review
def test_a_marked_node_that_fires_by_itself_long_after_passes_no_cause_to_what_it_brings_up():
    """Finding 5. relay was marked by cause 9 and stayed quiet past the mark's look-back. It then fires with nothing
    marked driving it and brings up the shown node: no cause drove that, and the shown node earns nothing."""
    g = _graph(n=2)
    mark = _marked(g)
    for nid in ("relay", "y"):
        g.create_node(nid)
    g.create_synapse("relay", "y", weight=2.0, delay=1)
    mon = _mon(g)
    g.step()
    assert mon.note_shown(["y"], learn=False) == 1
    g.step()
    _arrive(g, 99)
    mark.seed(g.nodes, ["relay"], g.timestep, 9)        # a later cause marks relay; relay stays quiet
    _steps(g, 6)
    _warm(g, "relay", 1.60)                             # it fires by itself (background), then y
    fired = set()
    for _ in range(3):
        fired |= set(g.step().fired_node_ids)
    assert {"relay", "y"} <= fired
    _steps(g, 110)
    (score,) = mon.engagement_scores()
    assert score["fires"] >= 1 and score["excess"] == 0.0
    out = mon.tuning_stats()["outcome"]
    assert out["counted_later"] == 0 and out["no_cause"] >= 1


@needs_second_review
def test_a_stall_costs_the_watches_open_through_it_nothing_of_an_arrivals_outcome():
    """Second review's finding 6, as it stands after the third outside review (2026-12-22 20:40). While the queue's
    own step is stopped the watch's firing notes are thrown away (counted). A watch is scored over the arrivals it
    met, and each arrival keeps whether ITS response was read whole: the arrival said in the stall and the one
    said after it are both read whole and settled, so the watch open through the stall is scored as the one
    opened after it is. Before: the stall closed the first watch unscored."""
    g = _graph()
    mark = _marked(g)
    mon = _mon(g)
    g.step()
    assert mon.note_shown(["n05"], learn=False) == 1
    g.step()
    g.register_event_handler("pre_fire", lambda **kw: 0.0)
    _steps(g, 5)
    _bring(g, mark, "n05", 9)                           # fires in the stall's last step: its report is the last one
    g.step()
    g._event_handlers["pre_fire"].clear()
    assert mon.note_shown(["n06"], learn=False) == 1    # opened after the last report of the stall
    _arrive(g, 99)
    _steps(g, 110)
    assert sorted(sc["node_id"] for sc in mon.engagement_scores()) == ["n05", "n06"]
    out = mon.tuning_stats()["outcome"]
    assert out["watches_closed_broken"] == 0 and "watches_closed_unread" not in out
    assert (out["arrivals"]["said"], out["arrivals"]["settled"], out["arrivals"]["void"]) == (2, 2, 0)
    assert out["reports_thrown_away"] >= 1 and out["counted_later"] == 1     # n05's part in the arrival said in the stall


# ---- [2026-12-22 22:26] the cause mark keeps its marks when the store repacks its rows ----
# [23:10] no skip marker: on a wheel whose mark drops its marks at a repack this test FAILS, which is what it is for
# (the fifth outside review found it skipped on the wheel it was meant to judge).

def test_a_repack_of_the_node_rows_inside_a_response_keeps_the_marks_and_the_score():
    """Josh 2026-12-22: "Why would we think that designing a fix that throws out the marks is the way to go?" An
    experience reaches a shown node; before the node fires, another node is removed and the store repacks its rows.
    The mark goes with the node: the firing is read as part of the response, by the same reader, and the showing is
    scored. (Before: every mark was dropped at a repack; the response was void, or settled with nothing counted.)"""
    g = _graph()
    mark = _marked(g)
    mon = _mon(g)
    g.step()
    assert mon.note_shown(["n05"], learn=False) == 1
    g.step()
    _bring(g, mark, "n05", 9)
    g.remove_node("n00")
    g.nodes.compact_now()                               # n05 is in another row now
    # [23:10, fifth outside review 3] BEFORE the mark is stepped again: whoever reads the mark now (the queue's
    # scan, the regulator) finds n05's mark at once. The 22:26 form carried marks over only at the mark's next step.
    assert mark.depths(g.nodes, ["n05"], int(g.timestep)) == [0]
    assert "n05" in g.step().fired_node_ids
    _steps(g, 110)
    (score,) = mon.engagement_scores()
    assert score["fires"] == 1 and 0.8 < score["excess"] < 1.0
    out = mon.tuning_stats()["outcome"]
    assert (out["arrivals"]["said"], out["arrivals"]["settled"], out["arrivals"]["void"]) == (1, 1, 0)
    assert not hasattr(mark, "rows_followed")           # nothing is followed: a mark is kept by its node
    assert mark.nodes_gone()[3] == 0                    # and no firing was read under a removed node's name


# ---- [2026-12-22] third outside review ----

def _shown_mind(n=12):
    g = _graph(n)
    mark = _marked(g)
    mon = _mon(g)
    g.step()
    return g, mark, mon


@needs_third_review
def test_a_firing_read_again_a_step_later_by_a_mark_put_in_the_first_ones_place_is_counted_once():
    """Finding 1. The mind's mark reports the firing; another mark, seeded before the firing, is then attached and
    its first native step reads back over that step: one firing, one gain."""
    g, mark, mon = _shown_mind()
    assert mon.note_shown(["n05"], learn=False) == 1
    g.step()
    other = NF.ng_tract.EvokedMark()
    _bring(g, mark, "n05", 9)
    other.seed(g.nodes, ["n05"], g.timestep, 9)
    assert "n05" in g.step().fired_node_ids
    g.synapses.set_cause_mark(other)
    _steps(g, 110)
    out = mon.tuning_stats()["outcome"]
    assert out["reports_repeated"] >= 1 and "watches_closed_unread" not in out
    # [2026-12-22 22:26] read by two marks: void, as above
    assert mon.engagement_scores() == [] and out["arrivals"]["void_reader_changed"] == 1


@needs_third_review
@pytest.mark.parametrize("host_first", [True, False])
def test_a_cues_own_cause_earns_nothing_whichever_watch_of_the_node_was_opened_first(host_first):
    """Finding 2. Shown for cue 7, and in the queue: the cue's own cause then fires it. Neither watch gains, in
    either order of opening, and the entry ratio does not move."""
    g, mark, mon = _shown_mind()
    if host_first:
        assert mon.note_shown(["n05"], learn=False, cue_source=7) == 1
    _warm(g, "n05", 0.90)
    g.step()
    assert _ids(mon) == ["n05"]
    if not host_first:
        assert mon.note_shown(["n05"], learn=False, cue_source=7) == 1
    _arrive(g, 99)                                      # another experience; n05 takes no part
    g.step()
    _bring(g, mark, "n05", 7)
    assert "n05" in g.step().fired_node_ids
    _steps(g, 110)
    scores = mon.engagement_scores()
    assert sorted(sc["source"] for sc in scores) == ["queue", "shown"]
    assert all(sc["excess"] == 0.0 for sc in scores)
    st = mon.tuning_stats()
    assert st["outcome"]["counted_later"] == 0 and st["threshold_ratio"] == 0.72


@needs_third_review
def test_a_step_with_neither_a_queue_step_nor_a_report_leaves_the_watch_unscored():
    """Finding 3, first form. For one firing step detection is taken over (the queue's step does not run) and the
    mark is off; a fresh mark then reports again. No queue step went without a report, yet a step was read by
    nobody: the watch has a hole."""
    g, mark, mon = _shown_mind()
    assert mon.note_shown(["n05"], learn=False) == 1
    _steps(g, 2)
    _bring(g, mark, "n05", 9)
    g.synapses.set_cause_mark(None)
    g.register_event_handler("pre_fire", lambda **kw: 0.0)
    assert "n05" in g.step().fired_node_ids
    g._event_handlers["pre_fire"].clear()
    g.synapses.set_cause_mark(NF.ng_tract.EvokedMark())
    _steps(g, 110)
    assert mon.engagement_scores() == []
    out = mon.tuning_stats()["outcome"]
    assert _why(out) == (0, 1, 0, 1) and out["counted_later"] == 0    # the arrival is void: its reports left a gap


@needs_third_review
def test_a_watched_node_the_mark_cannot_read_is_left_unscored():
    """Finding 3, second form. The node's excitability is an exact-Python value (an int) on the step it fires, so
    the mark skips its row. It says so, and the watch is closed unscored instead of scored as if nothing fired."""
    g = _graph()
    mark = _marked(g)
    mon = _mon(g)
    g.config["native_propagation_enabled"] = False      # the mark is stepped by hand, every step
    for t in range(1, 120):                             # past the response's life: an un-hit watch waits it out
        g.step()
        mark.step(g.nodes, g.synapses, g.timestep)
        if t == 1:
            assert mon.note_shown(["n05"], learn=False) == 1
        if t == 2:
            _bring(g, mark, "n05", 9)
            g.nodes["n05"].intrinsic_excitability = 1   # an int: kept as an exact-Python value
        if t == 3:
            g.nodes["n05"].intrinsic_excitability = 1.0
    assert mon.engagement_scores() == []
    assert _why(mon.tuning_stats()["outcome"]) == (0, 0, 1, 1)    # void: a report did not read every node


@needs_third_review
def test_nodes_shown_to_learn_from_after_a_showing_without_inputs_still_teach_the_weights():
    """Finding 4. 24 nodes are shown without their inputs, then shown again to learn from: the second showing is a
    watch of its own and its outcomes reach the weights' tuner (one cycle of 24)."""
    g, mark, mon = _shown_mind(24)
    ids = ["n%02d" % k for k in range(24)]
    assert mon.note_shown(ids, learn=False, cue_source=7) == 24
    g.step()
    assert mon.note_shown(ids, learn=True, cue_source=8) == 24
    assert mon.tuning_stats()["watching"] == 48
    g.step()
    for nid in ids[::2]:
        _bring(g, mark, nid, 9)
    _steps(g, 110)
    assert mon.tuned_weights()["cycles"] == 1
    assert "watches_closed_unread" not in mon.tuning_stats()["outcome"]


@needs_third_review
@pytest.mark.parametrize("seconds, arrives, scored", [(87, True, 2), (90, True, 2), (90, False, 0)])
def test_lived_time_running_a_trace_out_inside_one_step_leaves_the_watch_the_arrival_it_met(seconds, arrives, scored):
    """The queue's watch and the host's showing of one node, and then 90 lived seconds in one step (a whole trace at
    3 s a step). [2026-12-22 20:45, law review 20618] An experience that arrived while the trace was still up was
    met, its response is read whole, and both watches are scored over it, as at 87 seconds. With no arrival there
    is nothing to score and both are counted as having met none. (Before: the watch asked for itself whether a
    step after its showing had been read, and threw the arrival's result away.)"""
    g, mark, mon = _shown_mind()
    g.config.update(node_homeo_evidence_enabled=True, node_homeo_input_evidence_enabled=True,
                    syn_scale_evidence_enabled=True)
    g.nodes.set_lived_time(True)
    g.nodes.lived_clock_set(0.0)
    _warm(g, "n05", 0.9)
    g.step()
    assert _ids(mon) == ["n05"]
    assert mon.note_shown(["n05"], learn=False) == 1
    if arrives:
        _arrive(g, 99)
    g.nodes.lived_clock_set(seconds)
    g.step()
    g.nodes.lived_clock_set(seconds + 6)
    _steps(g, 110)
    assert len(mon.engagement_scores()) == scored
    out = mon.tuning_stats()["outcome"]
    assert "watches_closed_unread" not in out and _why(out) == (0, 0, 0, 2 - scored)


@needs_third_review
def test_a_report_older_than_the_one_waiting_breaks_nothing():
    """Finding 9. A report is waiting for the queue; a watch is opened; a mark put in the first one's place is
    stepped at an EARLIER step. That older report replaces nothing: the watch is scored, nothing is broken."""
    g, mark, mon = _shown_mind()
    other = NF.ng_tract.EvokedMark()
    assert mon.note_shown(["n05"], learn=False) == 1
    _arrive(g, 99)
    g.synapses.set_cause_mark(other)
    other.step(g.nodes, g.synapses, g.timestep - 1)
    _steps(g, 110)
    assert [sc["node_id"] for sc in mon.engagement_scores()] == ["n05"]
    out = mon.tuning_stats()["outcome"]
    assert out["watches_closed_broken"] == 0 and "watches_closed_unread" not in out


@needs_third_review
def test_a_recent_seed_that_a_cues_link_fires_answers_the_cue():
    """Finding 7. The shown node is seeded by cause 9 and barely stimulated; the cue's cause (7) then fires it
    through a link strong enough to fire it by itself. What drove that firing is the cue, and it earns nothing."""
    g, mark, mon = _shown_mind()
    g.create_synapse("n01", "n05", weight=2.0, delay=1)
    assert mon.note_shown(["n05"], learn=False, cue_source=7) == 1
    g.step()
    _arrive(g, 99)
    mark.seed(g.nodes, ["n05"], g.timestep, 9)
    _warm(g, "n05", 0.01)
    _bring(g, mark, "n01", 7)
    assert "n01" in g.step().fired_node_ids
    assert "n05" in g.step().fired_node_ids
    assert mark.driven(g.nodes, ["n01", "n05"]) == [7, 7]
    _steps(g, 110)
    (score,) = mon.engagement_scores()
    assert score["excess"] == 0.0
    out = mon.tuning_stats()["outcome"]
    assert out["counted_later"] == 0 and out["cues_own_cause"] == 1


# ---- [2026-12-22] fourth outside review ----

@needs_third_review
@pytest.mark.parametrize("delay, driver, excess_low", [(1, 7, None), (5, 9, 0.8)])
def test_a_link_answers_for_a_seeds_firing_only_once_what_it_sent_has_arrived(delay, driver, excess_low):
    """The cue's cause (7) fires n01, linked strongly to the shown node; cause 9 then stimulates the shown node,
    which fires at the next step. With a delay of 1 the link's drive is there and would have fired it: the cue
    drove it. With a delay of 5 nothing of it has arrived: the stimulation (9) drove it, and it earns."""
    g, mark, mon = _shown_mind()
    g.create_synapse("n01", "n05", weight=2.0, delay=delay)
    assert mon.note_shown(["n05"], learn=False, cue_source=7) == 1
    g.step()
    _bring(g, mark, "n01", 7)
    assert "n01" in g.step().fired_node_ids
    _bring(g, mark, "n05", 9)
    assert "n05" in g.step().fired_node_ids
    assert mark.driven(g.nodes, ["n05"]) == [driver]
    _steps(g, 75)                                       # [2026-12-22] a part is counted when its arrival is settled
    out = mon.tuning_stats()["outcome"]
    # [2026-12-25, law check 14: the cause travels with the spike] With the delay of 5 the link's current LANDS four
    # steps after the stimulation's firing and fires the shown node again: that later firing is the cue's own (it
    # was read as nobody's before: the sender's firing was beyond the look-back counted from the SEND).
    assert (out["counted_later"], out["cues_own_cause"]) == ((0, 1) if excess_low is None else (1, 1))


@needs_third_review
def test_cues_do_not_pile_up_along_overlapping_showings_of_one_node():
    """Plain and learning showings of one node alternate every 16 steps, 17 of them for a cue of their own, then
    eight for none. Every one of the 25 is scored; none is closed for holding too many cues."""
    g, mark, mon = _shown_mind()
    for i in range(25):
        assert mon.note_shown(["n05"], learn=bool(i % 2), cue_source=(100 + i) if i < 17 else None) == 1
        _arrive(g, 900 + i)                             # something arrives inside every one of them
        _steps(g, 16)
    _steps(g, 110)
    st = mon.tuning_stats()
    assert st["total_scored"] == 25 and st["outcome"]["watches_closed_broken"] == 0
    assert "watches_closed_unread" not in st["outcome"]


@needs_third_review
@pytest.mark.parametrize("before", [0, 1, 2])
def test_a_step_nobody_read_is_a_hole_however_soon_after_the_showing(before):
    """As the third review's hole, with the unread step 0, 1 or 2 steps after the showing: the showing's step is
    known at the opening, so it is not moved over the missing step."""
    g, mark, mon = _shown_mind()
    assert mon.note_shown(["n05"], learn=False) == 1
    _steps(g, before)
    _bring(g, mark, "n05", 9)
    g.synapses.set_cause_mark(None)
    g.register_event_handler("pre_fire", lambda **kw: 0.0)
    assert "n05" in g.step().fired_node_ids
    g._event_handlers["pre_fire"].clear()
    g.synapses.set_cause_mark(NF.ng_tract.EvokedMark())
    _steps(g, 110)
    assert mon.engagement_scores() == []
    assert _why(mon.tuning_stats()["outcome"]) == (0, 1, 0, 1)    # void: the reports left a gap in its response



# ---- [2026-12-22] fifth outside review ----

def _played(links, stim, end, ref=None, pre_ref=None):
    """A shown mind (n05 shown for cue 7 at step 1) with the given links onto n05, stepped to `end`; before step t
    the entries of stim[t - 1] are stimulated: (node, cause), or (node, None) for a push that carries no cause.
    Returns the mind, the monitor, and what the mark recorded as driving n05's firing at the last step."""
    g, mark, mon = _shown_mind()
    if ref is not None:
        g.nodes["n05"].refractory_period = ref
    for nid, r in (pre_ref or {}).items():
        g.nodes[nid].refractory_period = r
    for pre, w, d in links:
        g.create_synapse(pre, "n05", weight=w, delay=d)
    assert mon.note_shown(["n05"], learn=False, cue_source=7) == 1
    fired = ()
    for t in range(2, end + 1):
        for nid, cause in stim.get(t - 1, []):
            if cause is None:
                _warm(g, nid, 1.6)
            else:
                _bring(g, mark, nid, cause)
        fired = g.step().fired_node_ids
    assert "n05" in fired
    return g, mon, mark.driven(g.nodes, ["n05"])


@needs_third_review
def test_a_stronger_link_whose_drive_has_not_landed_is_not_what_drove_the_firing():
    """The cue (7) fires n01 (0.95, delay 1) and cause 9 fires n02 (1.0, delay 2) in one step; the cue then
    stimulates the shown node, which fires at the next step. Only n01's drive is there: the cue drove it."""
    g, mon, driver = _played([("n01", 0.95, 1), ("n02", 1.0, 2)], {2: [("n01", 7), ("n02", 9)], 3: [("n05", 7)]}, 4)
    assert driver == [7]
    g.step()
    out = mon.tuning_stats()["outcome"]
    assert (out["counted_later"], out["cues_own_cause"]) == (0, 1)


@needs_third_review
def test_drive_the_previous_firing_used_up_does_not_make_a_later_firing_another_causes():
    """The cue's own strong input fires the shown node (step 4). Two steps later it fires again on a push that
    carries no cause, with a 0.1 input of cause 9 beside it. The strong input was used up at step 4: the 0.1 did
    not fire it, and the cue's stimulation is still recent, so this is the cue's firing too."""
    g, mon, driver = _played([("n01", 1.5, 1), ("n02", 0.1, 1), ("n03", 1.5, 1)],
                             {2: [("n01", 7)], 3: [("n05", 7)], 4: [("n02", 9), ("n03", None)]}, 6, ref=1)
    assert driver == [7]
    _steps(g, 110)
    (score,) = mon.engagement_scores()
    # it took part in no arrival but its cue's; cause 9 arrived too, and it rarely takes part: a little under zero
    assert -0.1 < score["excess"] <= 0.0 and mon.tuning_stats()["outcome"]["counted_later"] == 0


@needs_third_review
def test_an_input_that_fired_again_since_is_read_by_the_firing_that_is_landing():
    """Cause 9 fires n01 at step 3 over a delay-3 link; n01 fires again at step 5 on a push that carries no cause.
    The shown node, stimulated by its cue, fires at step 6, when the step-3 firing's drive lands (enough by itself):
    cause 9 drove it, whatever n01 did at step 5."""
    g, mon, driver = _played([("n01", 1.5, 3)], {2: [("n01", 9)], 4: [("n01", None)], 5: [("n05", 7)]}, 6,
                             pre_ref={"n01": 1})
    assert driver == [9]
    _steps(g, 110)
    (score,) = mon.engagement_scores()
    assert 0.7 < score["excess"] < 1.0


@needs_third_review
@pytest.mark.parametrize("cause, earns", [(115, False), (116, False), (117, True)])
def test_a_cue_given_past_the_limit_is_still_a_cue(cause, earns):
    """Seventeen showings of one node for seventeen cues (100 to 116), then a learning showing. A firing under the
    seventeenth cue (116) is a cue's own, as one under the sixteenth is; one under a cause that was never a cue
    earns."""
    g, mark, mon = _shown_mind()
    for i in range(17):
        assert mon.note_shown(["n05"], learn=False, cue_source=100 + i) == 1
        g.step()
    assert mon.note_shown(["n05"], learn=True) == 1
    g.step()
    _bring(g, mark, "n05", cause)
    assert "n05" in g.step().fired_node_ids
    _steps(g, 110)
    learned = [s for s in mon.engagement_scores() if s["excess"] > 0.5]
    assert bool(learned) == earns


@needs_third_review
@pytest.mark.parametrize("before", [0, 1])
def test_a_showing_before_the_minds_first_step_is_not_moved_over_a_step_nobody_read(before):
    """As the fourth review's hole, with the showing made before the mind has taken any step."""
    g = _graph()
    mark = _marked(g)
    mon = _mon(g)
    assert mon.note_shown(["n05"], learn=False, cue_source=7) == 1
    _steps(g, before)
    _bring(g, mark, "n05", 9)
    g.synapses.set_cause_mark(None)
    g.register_event_handler("pre_fire", lambda **kw: 0.0)
    assert "n05" in g.step().fired_node_ids
    g._event_handlers["pre_fire"].clear()
    g.synapses.set_cause_mark(NF.ng_tract.EvokedMark())
    _steps(g, 110)
    assert mon.engagement_scores() == []
    # said before the queue's first step: no report came in a queue step of its response; a step later: a gap
    assert _why(mon.tuning_stats()["outcome"]) == ((1, 0, 0, 1) if before == 0 else (0, 1, 0, 1))


# ---- [2026-12-22] the door says when an experience arrived (cc_ng_organism.cc_surfacing_arrived) ----

needs_arrival = pytest.mark.skipif(not hasattr(getattr(NF.ng_tract, "NodeStore", None), "sf_arrival"),
                                   reason="installed ng_tract is older than the arrival outcome")


@needs_arrival
def test_the_door_says_the_arrival_at_first_contact_and_what_the_nudge_brought_up_is_counted():
    """A prompt reaches the mind: its nudge is the first contact. The door says the arrival THEN (the deposit comes
    last), so the shown node the nudge itself brings up took part. The kept deposit names the present cause and
    says no arrival. At first contact the queue's present cause is not moved."""
    import cc_ng_organism as org
    g, mark, mon = _shown_mind()
    assert mon.note_shown(["n05", "n06"], learn=False) == 2
    g.step()
    before = dict(org.cc_cause_stats(g))
    turn = org.cc_turn_id_of_text("a prompt nobody has deposited yet")
    k = org.cc_surfacing_arrived(g, turn)
    assert k == org.cc_cue_cause("a prompt nobody has deposited yet") and "_surfacing_cause" not in g.__dict__
    mark.seed(g.nodes, ["n05"], g.timestep, k)          # the nudge, under the turn's cause
    _warm(g, "n05", 1.60)
    assert "n05" in g.step().fired_node_ids
    assert org.cc_surfacing_present(g, turn) == k and g.__dict__["_surfacing_cause"] == k   # the kept deposit
    _steps(g, 110)
    by = {s["node_id"]: s for s in mon.engagement_scores()}
    assert by["n05"]["excess"] > 0.8 and by["n06"]["excess"] == 0.0
    out = mon.tuning_stats()["outcome"]
    assert out["counted_later"] == 1 and out["arrivals"]["said"] == 1 and out["arrivals"]["said_again"] == 0
    after = org.cc_cause_stats(g)
    assert {k2: after[k2] - before[k2] for k2 in after if k2.startswith("arrivals_")} == {
        "arrivals_taken": 1, "arrivals_said_again": 0, "arrivals_queue_off": 0, "arrivals_lock_busy": 0,
        "arrivals_failed": 0, "arrivals_no_function": 0, "arrivals_at_cap": 0, "arrivals_refused": 0,
        "arrivals_not_taken_unknown": 0}


@needs_arrival
def test_a_kept_deposit_says_no_arrival_the_minds_own_reply_is_not_an_experience_from_outside():
    """Law review #20575 finding 1. Every kept deposit publishes the present cause, the mind's own reply among them.
    A reply is written after the model was given what was shown: were it an arrival, a shown node it echoes would
    have "taken part". A deposit says no arrival, so that node's watch met nothing and is not scored."""
    import cc_ng_organism as org
    g, mark, mon = _shown_mind()
    assert mon.note_shown(["n05"], learn=False) == 1
    g.step()
    reply = org.cc_turn_id_of_text("the reply, which repeats what was shown")
    k = org.cc_surfacing_present(g, reply)              # its kept deposit
    assert g.__dict__["_surfacing_cause"] == k
    mark.seed(g.nodes, ["n05"], g.timestep, k)          # and it reaches the shown node
    _warm(g, "n05", 1.60)
    assert "n05" in g.step().fired_node_ids
    _steps(g, 110)
    assert mon.engagement_scores() == []
    out = mon.tuning_stats()["outcome"]
    assert (out["arrivals"]["said"], out["counted_later"], out["watches_met_no_arrival"]) == (0, 0, 1)


@needs_arrival
def test_a_mind_whose_queue_is_off_and_a_busy_step_lock_each_have_their_own_counter():
    import threading
    import cc_ng_organism as org
    g = _graph()
    before = dict(org.cc_cause_stats(g))
    assert org.cc_surfacing_arrived(g, "cc:conv::x") > 0
    mid = dict(org.cc_cause_stats(g))
    assert mid["arrivals_queue_off"] - before["arrivals_queue_off"] == 1 and mid["arrivals_taken"] == before["arrivals_taken"]
    g2, mark, mon = _shown_mind()
    held, done = threading.Event(), threading.Event()

    def hold():
        with g2._step_lock:
            held.set()
            done.wait(5)

    th = threading.Thread(target=hold)
    th.start()
    held.wait(5)
    try:
        assert org.cc_surfacing_arrived(g2, "cc:conv::y", lock_wait_s=0.05) > 0
    finally:
        done.set()
        th.join()
    after = org.cc_cause_stats(g2)
    assert after["arrivals_lock_busy"] - mid["arrivals_lock_busy"] == 1 and after["arrivals_taken"] == mid["arrivals_taken"]
    assert mon.tuning_stats()["outcome"]["arrivals"]["said"] == 0


needs_settle = pytest.mark.skipif(getattr(NF.ng_tract.NodeStore, "sf_arrival_status", None) is None,
                                  reason="installed ng_tract is older than the arrival outcome whose coverage is the arrival's own")


@needs_settle
def test_an_arrival_the_queue_does_not_take_is_counted_by_why_it_was_not_taken():
    """[2026-12-22, second outside review, finding 8] The queue follows as many arrivals as it holds: the next one
    is not taken, and that is counted as "at the cap", not as "said again". A cause that is no cause is counted as
    refused. The same cause inside its own response stays "said again"."""
    import cc_ng_organism as org
    g, mark, mon = _shown_mind()
    b = dict(org.cc_cause_stats(g))
    for i in range(400):                                # no step is taken: every arrival's response is going on
        org.cc_surfacing_arrived(g, "cc:conv::cap%d" % i)
        if org.cc_cause_stats(g)["arrivals_at_cap"] > b["arrivals_at_cap"]:
            break
    a = dict(org.cc_cause_stats(g))
    held = a["arrivals_taken"] - b["arrivals_taken"]
    arr = mon.tuning_stats()["outcome"]["arrivals"]
    assert a["arrivals_at_cap"] - b["arrivals_at_cap"] == 1 and held >= 1
    assert (arr["said"], arr["open"], arr["dropped_at_cap"]) == (held, held, 1)
    assert a["arrivals_said_again"] == b["arrivals_said_again"] and a["arrivals_refused"] == b["arrivals_refused"]
    org.cc_surfacing_arrived(g, "cc:conv::cap0")        # the same cause inside its own response
    c = dict(org.cc_cause_stats(g))
    assert c["arrivals_said_again"] - a["arrivals_said_again"] == 1 and c["arrivals_at_cap"] == a["arrivals_at_cap"]
    org._cc_say_arrival(g, 0xFFFFFFFF)                 # no cause
    d = dict(org.cc_cause_stats(g))
    assert d["arrivals_refused"] - c["arrivals_refused"] == 1 and d["arrivals_said_again"] == c["arrivals_said_again"]
    assert mon.tuning_stats()["outcome"]["arrivals"]["refused"] == 1


@needs_settle
def test_the_queue_is_switched_only_under_the_step_lock():
    """[2026-12-22, second outside review, findings 7 and 9] Saying an arrival reads "is the queue on" and speaks
    under the step lock. While another thread holds that lock the switch does not happen; it happens when the lock
    is let go. (Made beside the lock, the switch could fall between that read and the call.)"""
    import threading
    g, mark, mon = _shown_mind()
    assert g.nodes.sf_stats()[0]
    held, done, switched = threading.Event(), threading.Event(), threading.Event()

    def hold():
        with g._step_lock:
            held.set()
            done.wait(5)

    def switch():
        g.config["surfacing_selftune"] = False
        mon.sync_tuning()
        switched.set()

    th, sw = threading.Thread(target=hold), threading.Thread(target=switch)
    th.start()
    held.wait(5)
    sw.start()
    try:
        assert not switched.wait(0.3) and g.nodes.sf_stats()[0]      # still on: the switch is waiting for the lock
    finally:
        done.set()
        th.join()
        sw.join(5)
    assert switched.is_set() and not g.nodes.sf_stats()[0]


# ---- [2026-12-22 21:45] fourth outside review (REJECT, seven); law review 20626 ----

@needs_settle
def test_a_response_read_by_two_cause_marks_is_void_and_said_by_its_cause(caplog):
    """Finding 1. An arrival's response is going on when another cause mark is put in the first one's place (the
    engine does this when the mark's settings change). No one reader read that response whole: it is void, counted
    under its own cause, and said at the host's next sync. The status adds up in one read."""
    g = _graph()
    _marked(g)
    mon = _mon(g)
    g.step()
    assert _arrive(g, 99)
    _steps(g, 3)
    g.synapses.set_cause_mark(NF.ng_tract.EvokedMark(max_depth=1, window=2, lookback=1))
    _steps(g, 4)
    a = mon.tuning_stats()["outcome"]["arrivals"]
    assert (a["said"], a["void_reader_changed"], a["settled"], a["open"], a["void"]) == (1, 1, 0, 0, 1)
    assert a["said"] == a["settled"] + a["void"] + a["open"] and a["void_share"] == 1.0
    with caplog.at_level("WARNING", logger="neurograph.ces.surfacing"):
        mon.sync_tuning()
    said = [r.getMessage() for r in caplog.records if "VOID" in r.getMessage()]
    assert len(said) == 1 and "the reader changed inside the response" in said[0]


@needs_settle
def test_a_full_restore_with_a_response_going_on_counts_it_void_and_the_status_still_adds_up(tmp_path):
    """[2026-12-22 23:12, fifth outside review, finding 5 and its test gap: through the ENGINE and a full graph
    restore, not the native status after a bulk load.] A response is going on when the graph is restored from a
    checkpoint. The restore empties the node store in place; before, the open arrival vanished there with nothing
    counted and "said" restarted from zero. It is void by load, the counts carry on, and "on" comes from the same
    read as the counts."""
    g = _graph()
    _marked(g)
    mon = _mon(g)
    g.step()
    path = str(tmp_path / "c.msgpack")
    g.checkpoint(path)
    assert _arrive(g, 99)
    _steps(g, 3)
    g.restore(path)
    assert mon.tuning_stats() is None                   # the restore put the queue back to off
    c = dict(g.nodes.sf_arrival_status(False)[0])
    assert (c["on"], c["said"], c["void_load"], c["settled"], c["open"]) == (0, 1, 1, 0, 0)
    g.config[KEY] = True
    assert mon.sync_tuning() is True
    out = mon.tuning_stats()
    a = out["outcome"]["arrivals"]
    assert out["on"] is True and (a["said"], a["void_checkpoint_loaded"], a["open"]) == (1, 1, 0)
    assert a["said"] == a["settled"] + a["void"] + a["open"]
    assert (a["parts_from_another_reader"], a["parts_thrown_away_waiting"]) == (0, 0)


def test_a_wheel_without_the_named_status_read_is_said_and_never_raises(caplog):
    """Finding 5. The engine met a wheel whose counters it could not read and raised inside a status read. Such a
    wheel now gives one plain status key and one WARNING from the host's sync while the queue is on."""
    class _OldStore:
        def sf_stats(self):
            return (True, 0.5, 7, 0, 0, 0, 0)

        def sf_arrival_ends(self):                      # the nine-number shape of an older candidate wheel
            return (0,) * 9

    old = _OldStore()
    out = SurfacingMonitor._outcome_stats(old)
    assert list(out) == ["wheel_too_old"]
    g = _graph()
    mon = _mon(g)
    with caplog.at_level("WARNING", logger="neurograph.ces.surfacing"):
        mon._say_voids(old)
        mon._say_voids(old)
    said = [r.getMessage() for r in caplog.records if "too old" in r.getMessage()]
    assert len(said) == 1 and "sf_arrival_status" in said[0]


def test_an_arrival_not_taken_for_a_reason_the_queue_cannot_give_is_not_called_said_again():
    """Finding 5. A wheel that takes arrivals and has no named status read: a refusal was counted as "said again"
    (which reads as harmless) whatever its reason. It has its own count and is said."""
    import cc_ng_organism as org

    class _Nodes:
        def sf_stats(self):
            return (True, 0.5, 0, 0, 0, 0, 0)

        def sf_arrival(self, k, t):
            return False

    class _G:
        nodes = _Nodes()
        timestep = 3

    b = dict(org.cc_cause_stats(_G()))
    org._cc_say_arrival(_G(), 12345)
    a = dict(org.cc_cause_stats(_G()))
    assert a["arrivals_not_taken_unknown"] - b["arrivals_not_taken_unknown"] == 1
    assert a["arrivals_said_again"] == b["arrivals_said_again"]



def test_a_surfaced_read_between_steps_leaves_out_a_node_made_again_and_the_engine_counts_it():
    """[2026-12-23 01:33, seventh outside review, finding 3 and its test gap: through the ENGINE and the native
    store.] A warm node is in the queue. It is removed and made again before the next step. The host's read gave
    the new node with the removed one's warmth; it is left out now, and the three queue counters the engine shows
    are read from the native store here, not from a stand-in."""
    g = _graph()
    _marked(g)
    mon = _mon(g)
    g.step()
    _warm(g, "n03", 0.90)
    g.step()
    assert [i["node_id"] for i in mon._selftune_surfaced(10)] == ["n03"]
    g.remove_node("n03")
    g.create_node("n03")
    assert mon._selftune_surfaced(10) == []                       # ["n03"] before, at the gone node's warmth
    a = mon.tuning_stats()["outcome"]["arrivals"]
    assert a["queue_items_left_out_of_a_read"] == 1
    assert (a["queue_items_closed_node_replaced"], a["queue_decisions_by_name"]) == (0, 0)
    g.step()                                                      # the queue's own step closes the item
    a = mon.tuning_stats()["outcome"]["arrivals"]
    assert (a["queue_items_closed_node_replaced"], a["queue_decisions_by_name"]) == (1, 0)


def test_a_node_made_again_while_the_host_is_reading_what_to_show_is_never_shown_in_its_place():
    """[2026-12-23 02:06, eighth outside review, finding 1] A surfacing read takes no step lock. Between the
    queue's own check of an item and the host's reading of the node, the node is removed and made again (here:
    inside the host's first read, as a racing step would). The new node came back with the gone node's score.
    The item now comes with its node; a gone node answers KeyError and is left out, counted."""
    g = _graph()
    _marked(g)
    mon = _mon(g)
    g.step()
    _warm(g, "n03", 0.90)
    g.step()
    real = mon._resolve_item
    raced = []

    def racing(node_id, node):
        if not raced:
            raced.append(node_id)
            g.remove_node(node_id)
            g.create_node(node_id)
        return real(node_id, node)

    mon._resolve_item = racing
    assert mon._selftune_surfaced(10) == [] and raced == ["n03"]  # [{"node_id": "n03", "score": 0.873...}] before
    out = mon.tuning_stats()
    assert out["items_gone_while_read"] == 1
    assert (out["queue_size"], out["watching"]) == (0, 0)         # finding 7: (1, 1) before, beside an empty read



def test_a_firing_the_old_write_mode_sweep_makes_is_counted_as_a_stamp_with_no_firing_record():
    """[2026-12-23 11:47, law review of finding 3a] An assigned last-firing stamp is state and writes no firing
    record (ng-tract-rs cc8bf8e). The engine's old write-mode sweep fires a node by assigning it (used with the
    unified Tonic off). Josh: there is no Python fallback. A mind that still reaches that line must SHOW it."""
    g = _graph()
    _marked(g)
    mon = _mon(g)
    g.step()
    before = mon.tuning_stats()["outcome"]["arrivals"]["last_firing_stamps_assigned_no_firing_record"]
    g.nodes["n03"].last_spike_time = float(g.timestep)            # what the sweep's write mode does to a fired node
    after = mon.tuning_stats()["outcome"]["arrivals"]["last_firing_stamps_assigned_no_firing_record"]
    assert after == before + 1
    g.step()                                                      # real steps fire natively: they add nothing
    assert mon.tuning_stats()["outcome"]["arrivals"]["last_firing_stamps_assigned_no_firing_record"] == after
