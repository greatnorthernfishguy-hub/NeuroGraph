# ---- Changelog ----
# [2026-12-25 04:14] DudeMan CC (Claude Fable 5.2, laptop; SQ11) -- the count's places among partners of one step are DRAWN
# What: the KNOWN_FAULT case (the population made first took the places, 25 to 15) is rewritten as the repair's test:
#       whichever of two populations arriving together was made first, each gets half the places within the draw's
#       spread (law ruling 12b, condition 5). One more control (the law reviewer's): after a long quiet, the lone cue
#       of an UNRELATED population does not fire a tie's target, where the tie's own source does.
# Why:  design section 13.
# [2026-12-25 03:45] DudeMan CC (Claude Fable 5.2, laptop; SQ11) -- CREATE: the controls of the arrival line's exchange
# What: the controls asked for after the controlled exchange passed (the outside look's fourteenth read; law review 12
#       condition 7): does the direction survive the mind's regulators running, incomplete and overlapping pieces, and
#       input below the firing point; does B's edge over X follow anything but the order the cells were made in; does
#       a taught chain carry past its first hop. Several cases pin what was FOUND, not what is wanted, and say so.
# Why:  docs superpowers/specs/2026-12-25-experience-arriving-in-order-design.md section 12. "If the advantage follows
#       iteration order, you have discovered an implementation preference masquerading as neural competition."
# How:  the fixture and helpers of tests/test_small_circuit_arrive_exchange.py; every probe on its own identical mind;
#       nothing wired by hand.
# -------------------
import logging
import random

import pytest

import cc_ng_organism as org
import small_circuit_transfer as rig
import test_small_circuit_arrive_exchange as ex
from neuro_foundation import Graph

POPS = ("A", "B", "X", "C", "D", "F", "G")
E1 = ex.E1


@pytest.fixture(autouse=True)
def _settings(monkeypatch):
    for k, v in (("CC_NG_HOMEO_CAUSE", "1"), ("CC_NG_GROWTH_CAUSE", "1"), ("CC_NG_CAUSE_GROUPS", "1"),
                 ("CC_NG_ARRIVE_IN_ORDER", "1")):
        monkeypatch.setenv(k, v)
    logging.disable(logging.WARNING)
    yield
    logging.disable(logging.NOTSET)


def _mind(order=POPS, regulators=False, seed=7, draw=None):
    """`regulators`: leave scaling, the grace period and removal for inactivity at the engine's own values (the
    exchange file holds all three out of reach)."""
    random.seed(seed)
    cfg = dict(rig.COPY)
    cfg["native_propagation_enabled"] = True
    if not regulators:
        cfg.update({"grace_period": 10 ** 9, "scaling_interval": 10 ** 9, "inactivity_threshold": 10 ** 9})
    cfg.update(ex.ON)
    if draw is not None:
        cfg["spont_seed"] = int(draw)               # the mind's own seed: the count's draws derive from it
    g = Graph(config=cfg, native_node_store=True, native_hyperedge_store=True)
    for p in order:
        for n in rig.ids(p):
            g.create_node(node_id=n)
    g.create_node(node_id="anchor")
    for p in order:
        for n in rig.ids(p):
            g.create_synapse("anchor", n, weight=0.05, delay=1)
    for _ in range(5):
        g.step()
    return g


def _piece(g, pops, cells=None, k=1.05):
    return [(n, g.nodes.get(n).threshold * k / max(g.nodes.get(n).intrinsic_excitability, 1e-6))
            for p in pops for n in rig.ids(p)[:cells]]


def _live(g, pieces, cause=E1, steps=12):
    ps = [p if isinstance(p, list) else _piece(g, p) for p in pieces]
    assert org.cc_arrive(g, ps, source=cause, door="edge", hand="nudge") == len(ps)
    return ex._run(g, steps)


def _lift(make, cue, reads, settle=30, steps=12):
    """Per population in `reads`: (mean of the most charge its cells reached as a share of the firing point, firings)."""
    g = make()
    for _ in range(settle):
        g.step()
    top = {p: {n: 0.0 for n in rig.ids(p)} for p in reads}
    fired = {p: 0 for p in reads}
    for t in range(steps):
        if t == 0:
            rig.give(g, (cue,))
        f = set(g.step().fired_node_ids or [])
        for p in reads:
            fired[p] += sum(1 for n in rig.ids(p) if n in f)
            for n in top[p]:
                top[p][n] = max(top[p][n], g.nodes.get(n).voltage / g.nodes.get(n).threshold)
    return {p: (sum(top[p].values()) / len(top[p]), fired[p]) for p in reads}


def _both_orders(pieces_of, **mind):
    """(links forward, links back, lift forward, lift back) for A then B and for B then A."""
    out = []
    for a, b in (("A", "B"), ("B", "A")):
        def make(a=a, b=b):
            g = _mind(**mind)
            _live(g, pieces_of(g, a, b))
            return g
        g = make()
        out.append((ex._links(g, a, b), ex._links(g, b, a), _lift(make, a, b)[b][0], _lift(make, b, a)[a][0]))
    return out


@pytest.mark.parametrize("settle,fires", [(30, False), (300, False), (1200, True)])
def test_the_direction_holds_with_the_minds_regulators_running(settle, fires):
    """Scaling, the grace period and removal for inactivity at the engine's own values, and up to 1,200 quiet steps
    before the cue: forward only at every length. FOUND: over 1,200 quiet steps the regulator lowers these idle
    cells' firing point from 0.85 to 0.45, and A alone then FIRES B (each cell, and nothing in the other direction):
    whether a tie only primes or recruits depends on how long its target has been quiet."""
    for a, b in (("A", "B"), ("B", "A")):
        def make(a=a, b=b):
            g = _mind(regulators=True)
            _live(g, [a, b])
            return g
        g = make()
        assert (ex._links(g, a, b), ex._links(g, b, a)) == (25, 0)
        fwd, back = _lift(make, a, b, settle=settle)[b], _lift(make, b, a, settle=settle)[a]
        assert fwd[0] > 0.5 and back[0] < 0.05 and back[1] == 0
        assert (fwd[1] > 0) is fires


def test_incomplete_pieces_tie_in_proportion_and_keep_the_direction():
    for lf, lb, fwd, back in _both_orders(lambda g, a, b: [_piece(g, a, cells=3), _piece(g, b, cells=3)]):
        assert (lf, lb) == (9, 0) and 0.2 < fwd < 0.4 and back < 0.05      # 3 x 3 links; three fifths of B stirred


def test_overlapping_pieces_keep_the_direction():
    # the second piece holds two cells of the first again; and both pieces hold a third population entire
    rows = _both_orders(lambda g, a, b: [_piece(g, a), _piece(g, b) + _piece(g, a, cells=2)])
    for lf, lb, fwd, back in rows:
        assert (lf, lb) == (25, 0) and fwd > 0.5 and back < 0.05
    assert abs(rows[0][2] - rows[1][2]) < 0.02
    # [2026-12-25 04:19] the first piece is two populations: ten partners of ONE step for a cell's eight places. Before
    # the draw the population made first took five places a cell (25 links, pinned here); now the places are drawn
    # between the two, so the tie from either is partial and still one way only.
    for a, b in (("A", "B"), ("B", "A")):
        def make(a=a, b=b):
            g = _mind()
            _live(g, [_piece(g, a) + _piece(g, "X"), _piece(g, b) + _piece(g, "X")])
            return g
        g = make()
        lf, lx = ex._links(g, a, b), ex._links(g, "X", b)
        assert lf + lx == 40 and 10 <= lf <= 30 and ex._links(g, b, a) == 0
        assert _lift(make, a, b)[b][0] > 0.2 and _lift(make, b, a)[a][0] < 0.05


@pytest.mark.parametrize("k", [0.25, 0.60])
def test_input_below_the_firing_point_given_once_fires_nothing_and_ties_nothing(k):
    """Found, and it bears on joining the parser: its nudge is a quarter of the firing point. Order of arrival is
    learned from FIRING; charge that arrives in order and fires nothing leaves no direction (both ways alike)."""
    for a, b in (("A", "B"), ("B", "A")):
        g = _mind()
        assert _live(g, [_piece(g, a, k=k), _piece(g, b, k=k)]) == {}
        assert (ex._links(g, a, b), ex._links(g, b, a)) == (0, 0)


@pytest.mark.parametrize("k,times", [(0.60, 2), (0.25, 5)])
def test_the_same_weak_input_arriving_again_and_again_fires_and_then_ties_in_order(k, times):
    for lf, lb, fwd, back in _both_orders(lambda g, a, b: [_piece(g, a, k=k)] * times + [_piece(g, b, k=k)] * times):
        assert (lf, lb) == (25, 0) and fwd > 0.5 and back < 0.05


MINDS = 12


@pytest.mark.parametrize("piece", ["BX", "XB"])
def test_of_two_that_arrive_together_neither_takes_the_places_by_being_made_first(piece):
    """B and X fire in the same step; neither comes first. Each C cell has 8 places for 10 partners. Before: they went
    in the store's order, so the population MADE first took 25 links and the other 15, whatever the order inside the
    piece. Now each cell's places are drawn: over 12 minds (the mind's own seed varied) either population holds 20
    of the 40 on average, made first or second."""
    means = {}
    for order in (("A", "B", "X", "C"), ("A", "X", "B", "C")):
        got = []
        for d in range(MINDS):
            g = _mind(order + ("D", "F", "G"), draw=d)
            _live(g, [piece, "C"])
            b, x = ex._links(g, "B", "C"), ex._links(g, "X", "C")
            assert b + x == 40 and 10 <= b <= 30, (order, d, b, x)
            got.append(b)
            st = g.synapses.provisional_stats()
            assert st["feeds_without_steps"] == 0 and st["same_step_draws"] > 0
            assert st["same_step_places_ran_out"] == 5 and st["same_step_partners_not_reached"] > 0
        assert len(set(got)) > 1, "every mind drew alike: %r" % (got,)
        means[order[1]] = sum(got) / float(MINDS)
    assert 18.0 <= means["B"] <= 22.0 and 18.0 <= means["X"] <= 22.0, means       # 25 and 15 before


def test_after_a_long_quiet_an_unrelated_lone_cue_does_not_fire_a_ties_target():
    """Law ruling 12b's control. After 900 quiet steps the regulator has lowered these idle cells' firing point and
    A alone fires B through its tie (the case above). G was made beside them and never tied to anything: its lone
    cue fires no B cell and leaves B's charge flat."""
    def make():
        g = _mind(regulators=True)
        _live(g, ["A", "B"])
        return g
    assert ex._links(make(), "G", "B") == 0
    # 900, not 1,200: a cell with no tie but its anchor's is collected once that link dies of disuse (1,000 steps)
    own = _lift(make, "A", "B", settle=900)["B"]
    other = _lift(make, "G", "B", settle=900)["B"]
    assert own[1] > 0
    assert other[1] == 0 and other[0] < 0.05, other


def _three_apart(g, pairs=(("A", "B"), ("B", "C"), ("C", "D"))):
    for i, (a, b) in enumerate(pairs):
        _live(g, [a, b], "cc:conv::s%d" % i, steps=40)


def _made(g):
    return {a + b: ex._links(g, a, b) for a in "ABCD" for b in "ABCD" if a != b and ex._links(g, a, b)}


def test_a_chain_taught_as_three_separate_experiences_stops_at_its_first_hop():
    """Found, as the outside look expected: A then B, B then C, C then D, each its own experience. A alone stirs B
    to three quarters of its firing point; B does not fire, so nothing reaches C or D. Adjacency is remembered;
    the sequence is not completed."""
    def make():
        g = _mind()
        _three_apart(g)
        return g
    assert _made(make()) == {"AB": 25, "BC": 25, "CD": 25}
    got = _lift(make, "A", "BCD")
    assert got["B"][0] > 0.5 and got["B"][1] == 0
    assert got["C"][0] < 0.05 and got["D"][0] < 0.05
    one_on = _lift(make, "B", "CD")                 # each hop does work by itself
    assert one_on["C"][0] > 0.5 and one_on["D"][0] < 0.05


def test_cutting_or_reversing_the_middle_changes_nothing_a_alone_can_show():
    """The control for a hidden way round: with the chain stopping at B, the middle link is not what limits it."""
    def cut():
        g = _mind()
        _three_apart(g)
        for key in [k for k, s in g.synapses.items() if s.pre_node_id[0] == "B" and s.post_node_id[0] == "C"]:
            g.remove_synapse(key)
        return g

    def reversed_middle():
        g = _mind()
        _three_apart(g, (("A", "B"), ("C", "B"), ("C", "D")))
        return g
    assert _made(cut()) == {"AB": 25, "CD": 25}
    assert set(_made(reversed_middle())) == {"AB", "CB", "CD"}
    for make in (cut, reversed_middle):
        got = _lift(make, "A", "BCD")
        assert got["B"][0] > 0.5 and got["C"][0] < 0.05 and got["D"][0] < 0.05


def test_one_continuous_experience_also_ties_each_piece_to_the_next_but_one():
    """A, B, C, D as one arrival: beside the three neighbour ties, A to C and B to D (two steps apart, the places
    that are left). So A alone stirs C directly, and D not at all."""
    def make():
        g = _mind()
        _live(g, ["A", "B", "C", "D"], steps=40)
        return g
    assert _made(make()) == {"AB": 25, "BC": 25, "CD": 25, "AC": 15, "BD": 15}
    got = _lift(make, "A", "BCD")
    assert got["B"][0] > 0.5 and 0.3 < got["C"][0] < 0.6 and got["D"][0] < 0.05
    assert got["B"][1] == got["C"][1] == 0
