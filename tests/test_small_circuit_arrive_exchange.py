# ---- Changelog ----
# [2026-12-25 15:58] DudeMan CC (landing 12-25) -- the save-and-restore case: the forward tie across a restore is made
#   now (the cause record is saved with the mind); the pinned known limit (0 links) is lifted, the backward 0 stays.
# [2026-12-25 03:32] DudeMan CC (Claude Fable 5.2, laptop; SQ11) -- CREATE: the controlled exchange of the arrival line
# What: the outside look's table (design 5.1) on the real native stores and the normal step, with the tie at first
#       contact and growth by cause ON: identical populations handed to the arrival line in different orders, then a
#       lone cue. The bar, in its words: "reversing the order of otherwise identical sensory input reverses the
#       direction of subsequent priming."
# Why:  docs superpowers/specs/2026-12-25-experience-arriving-in-order-design.md 5.1; "Three successive spikes
#       demonstrate delivery alone." Josh 2026-12-24: "I want to emulate what a real brain does, fundamentally, here.
#       Using the tools the SNN has."
# How:  the populations and settings of tests/small_circuit_transfer.py (the daemon's own growth and plasticity
#       settings); every probe on its own identical mind; no wiring given by hand, no recall sweep, no vector store.
#       On a wheel without the line cc_arrive queues nothing and these tests FAIL, as they must.
# -------------------
import logging
import random

import pytest

import cc_ng_organism as org
import small_circuit_transfer as rig
from neuro_foundation import Graph

POPS = ("A", "B", "X", "C", "F", "G", "H", "I", "J", "K")
ON = {"sprout_first_contact_enabled": True, "sprout_tally_sleep_keep": 0.5, "sprout_tally_horizon_steps": 3000.0}
E1, E2 = "cc:conv::e1", "cc:conv::e2"


@pytest.fixture(autouse=True)
def _settings(monkeypatch):
    for k, v in (("CC_NG_HOMEO_CAUSE", "1"), ("CC_NG_GROWTH_CAUSE", "1"), ("CC_NG_CAUSE_GROUPS", "1"),
                 ("CC_NG_ARRIVE_IN_ORDER", "1")):
        monkeypatch.setenv(k, v)
    logging.disable(logging.WARNING)
    yield
    logging.disable(logging.NOTSET)


def _mind(seed=7):
    random.seed(seed)
    cfg = dict(rig.COPY)
    cfg.update({"native_propagation_enabled": True, "grace_period": 10 ** 9, "scaling_interval": 10 ** 9,
                "inactivity_threshold": 10 ** 9})
    cfg.update(ON)
    g = Graph(config=cfg, native_node_store=True, native_hyperedge_store=True)
    for p in POPS:
        for n in rig.ids(p):
            g.create_node(node_id=n)
    g.create_node(node_id="anchor")             # never fires: it keeps the unlinked cells from being collected
    for p in POPS:
        for n in rig.ids(p):
            g.create_synapse("anchor", n, weight=0.05, delay=1)
    for _ in range(5):
        g.step()
    return g


def _piece(g, pops, cells=None):
    """The populations named (letters) stimulated together, each cell just past its firing point; `cells`: only the
    first that many cells of each."""
    out = []
    for p in pops:
        for n in rig.ids(p)[:cells]:
            nd = g.nodes.get(n)
            out.append((n, nd.threshold * 1.05 / max(nd.intrinsic_excitability, 1e-6)))
    return out


def _arrive(g, pieces, cause=E1):
    ps = [p if isinstance(p, list) else _piece(g, p) for p in pieces]
    assert org.cc_arrive(g, ps, source=cause, door="edge", hand="nudge") == len(ps), \
        org.cc_cause_stats(g).get("arrive_refused")


def _run(g, n):
    fired = {}
    for _ in range(n):
        r = g.step()
        for x in (r.fired_node_ids or []):
            if x != "anchor":
                fired.setdefault(x[0], set()).add(int(g.timestep))
    return fired


def _links(g, a, b):
    pre, post = set(rig.ids(a)), set(rig.ids(b))
    return sum(1 for s in g.synapses.values() if s.pre_node_id in pre and s.post_node_id in post)


def _lift(live, cue, read, steps=10, settle=30):
    """On a fresh identical mind that lived `live`: after `settle` quiet steps the population `cue` is supplied once
    (None = nothing is). Returns (the mean over `read`'s cells of the most charge each reached, as a share of its
    firing point; how many `read` firings)."""
    g = _mind()
    live(g)
    for _ in range(settle):
        g.step()
    top, n_fired = {n: 0.0 for n in rig.ids(read)}, 0
    for t in range(steps):
        if t == 0 and cue is not None:
            rig.give(g, (cue,))
        f = set(g.step().fired_node_ids or [])
        n_fired += sum(1 for n in rig.ids(read) if n in f)
        for n in rig.ids(read):
            top[n] = max(top[n], g.nodes.get(n).voltage / g.nodes.get(n).threshold)
    return sum(top.values()) / len(top), n_fired


def _a_then_b(g):
    _arrive(g, ["A", "B"])
    return _run(g, 12)


def _b_then_a(g):
    _arrive(g, ["B", "A"])
    return _run(g, 12)


def test_the_two_pieces_fire_one_step_apart_in_the_order_given():
    g = _mind()
    t0 = int(g.timestep)
    assert _a_then_b(g) == {"A": {t0 + 1}, "B": {t0 + 2}}
    g = _mind()
    assert _b_then_a(g) == {"B": {t0 + 1}, "A": {t0 + 2}}


def test_a_then_b_leaves_a_tie_forward_only_and_a_alone_then_stirs_b():
    g = _mind()
    _a_then_b(g)
    assert (_links(g, "A", "B"), _links(g, "B", "A")) == (25, 0)
    cued, _ = _lift(_a_then_b, "A", "B")
    uncued, _ = _lift(_a_then_b, None, "B")
    back, _ = _lift(_a_then_b, "B", "A")
    assert cued > 0.5 and uncued < 0.05 and back < 0.05


def test_reversing_the_order_of_the_same_input_reverses_the_direction_of_the_priming():
    """The bar. The same two populations, the same currents, the same starting mind; only the order differs."""
    g = _mind()
    _b_then_a(g)
    assert (_links(g, "A", "B"), _links(g, "B", "A")) == (0, 25)
    fwd_ab, _ = _lift(_a_then_b, "A", "B")
    fwd_ba, _ = _lift(_a_then_b, "B", "A")
    rev_ab, _ = _lift(_b_then_a, "A", "B")
    rev_ba, _ = _lift(_b_then_a, "B", "A")
    assert fwd_ab > 0.5 and fwd_ba < 0.05          # lived A then B: A stirs B, B does not stir A
    assert rev_ba > 0.5 and rev_ab < 0.05          # lived B then A: B stirs A, A does not stir B
    assert abs(fwd_ab - rev_ba) < 0.02             # and by the same amount: nothing but the order differed


def test_together_in_one_piece_no_order_is_made_up():
    def together(g):
        _arrive(g, ["AB"])
        return _run(g, 12)
    g = _mind()
    t0 = int(g.timestep)
    assert together(g) == {"A": {t0 + 1}, "B": {t0 + 1}}
    assert (_links(g, "A", "B"), _links(g, "B", "A")) == (0, 0)
    assert _lift(together, "A", "B")[0] < 0.05 and _lift(together, "B", "A")[0] < 0.05


@pytest.mark.parametrize("between,tied", [(1, True), (2, True), (3, True), (5, False), (6, False)])
def test_the_tie_follows_the_steps_that_really_passed(between, tied):
    """One-cell pieces between A and B: B fires `between` + 1 steps after A. The pending-pair count reaches 1 to 5
    steps back; beyond that nothing ties, forward or backward."""
    g = _mind()
    t0 = int(g.timestep)
    _arrive(g, ["A"] + [_piece(g, c, cells=1) for c in "FGHIJK"[:between]] + ["B"])
    fired = _run(g, 16)
    assert fired["A"] == {t0 + 1} and fired["B"] == {t0 + between + 2}
    assert (_links(g, "A", "B") > 0) is tied
    assert _links(g, "B", "A") == 0


def test_whole_pieces_in_between_crowd_the_far_piece_out_of_a_cells_few_places():
    """Recorded as found, not as wanted: a cell keeps a few places for partners it is counting (sprout_tally_slots,
    8 here), and the pieces nearest in time fill them. With three whole pieces between, A fires four steps before B
    (inside the count's reach) and gets no place at B; the same four steps with one-cell pieces tie (above)."""
    g = _mind()
    _arrive(g, ["A", "F", "G", "H", "B"])
    _run(g, 16)
    assert (_links(g, "H", "B"), _links(g, "G", "B"), _links(g, "A", "B")) == (25, 15, 0)
    assert _links(g, "B", "A") == 0


def test_under_separate_causes_adjacent_pieces_are_not_tied():
    def separate(g):
        _arrive(g, ["A"], E1)
        fired = _run(g, 1)
        _arrive(g, ["B"], E2)
        for k, v in _run(g, 12).items():
            fired.setdefault(k, set()).update(v)
        return fired
    g = _mind()
    t0 = int(g.timestep)
    assert separate(g) == {"A": {t0 + 1}, "B": {t0 + 2}}        # the same two firings, one step apart
    assert (_links(g, "A", "B"), _links(g, "B", "A")) == (0, 0)
    assert _lift(separate, "A", "B")[0] < 0.05


def test_b_with_x_then_c_ties_each_forward_to_c_and_nothing_back():
    def bx_then_c(g):
        _arrive(g, ["BX", "C"])
        return _run(g, 12)
    g = _mind()
    bx_then_c(g)
    assert _links(g, "B", "C") > 0 and _links(g, "X", "C") > 0
    assert (_links(g, "C", "B"), _links(g, "C", "X"), _links(g, "B", "X"), _links(g, "X", "B")) == (0, 0, 0, 0)
    assert _lift(bx_then_c, "B", "C")[0] > 0.3 and _lift(bx_then_c, "C", "B")[0] < 0.05


def test_a_value_kept_outside_the_column_between_the_pieces_changes_nothing_of_the_order():
    g = _mind()
    t0 = int(g.timestep)
    _arrive(g, ["A", "B"])
    fired = _run(g, 1)
    was = float(g.nodes["K0"].intrinsic_excitability)
    g.nodes["K0"].intrinsic_excitability = 1        # an int, kept exactly: [12-26] held aside for K0 alone, no step declines
    for k, v in _run(g, 2).items():
        fired.setdefault(k, set()).update(v)
    g.nodes["K0"].intrinsic_excitability = was
    for k, v in _run(g, 8).items():
        fired.setdefault(k, set()).update(v)
    assert fired == {"A": {t0 + 1}, "B": {t0 + 2}}
    assert "arrive_steps_held_by_a_declined_step" not in org.cc_cause_stats(g)
    assert (_links(g, "A", "B"), _links(g, "B", "A")) == (25, 0)


def test_a_save_and_restore_between_the_pieces_keeps_the_order_and_ties_nothing_backward(tmp_path):
    """The waiting piece comes back and lands after the first, never with it, and nothing is tied backward.
    [2026-12-25] The forward tie across the restore IS made now, as it is without a restore (the case above): the
    cause mark of what fired before the save is saved with the mind (checkpoint key "cause_record", ng_tract
    lived_export / lived_import) and the waiting piece comes back under the same cause. Until that build this test
    pinned the opposite as a KNOWN LIMIT ("the mark is not saved with the mind": 0 links forward). On a wheel
    without lived_export the limit stands and this test fails, as it must."""
    g = _mind()
    t0 = int(g.timestep)
    _arrive(g, ["A", "B"])
    assert _run(g, 1) == {"A": {t0 + 1}}
    path = str(tmp_path / "mind.msgpack")
    g.checkpoint(path)
    g.restore(path)
    org.cc_enable_cause(g)
    assert _run(g, 6) == {"B": {t0 + 2}}
    assert _links(g, "B", "A") == 0
    assert _links(g, "A", "B") == 25
