# ---- Changelog ----
# [2026-12-20 23:53] DudeMan CC (Claude Fable 5.2, laptop; quest SQ11) -- CREATE
# What: a small-circuit experiment, kept as tests: what a REWARD does to the link between two nodes that fire in order
#       (a, then b one step later), on a mind of a few nodes with the real native stores and the real step. These pin
#       what IS today; the three named KNOWN_STATE are not endorsements (punch #1306).
# Why:  outside look 2026-12-20 (docs reports/2026-12-20-outside-look-neurograph-as-a-mind.md), order step 2: "one
#       complete small learning circuit" shown in a small experiment before any whole night; its claims B1 (a reward
#       reaches a link by either endpoint), B3 (the learning rate is applied twice) and "no time filter".
# How:  six nodes, links at 0.3. Homeostatic scaling is set out of reach, because the rig fires b by stimulation and
#       scaling would then lower every input of b alike (measured: 0.300 to 0.224 in 30 occasions, a link from a
#       silent node the same), which is the rig and not the rule under test.
# [2026-12-21 00:01] DudeMan CC -- the timing test replaced by a single-pairing one at full precision (the trace fades
#   over about 100 steps; the earlier claim of no timing effect was wrong), and two pins added: the rate enters
#   twice; one reward weakens the reverse link more than it strengthens the forward one.
# -------------------
import logging

import pytest

from neuro_foundation import Graph

PERIOD = 20


def _mind(extra=None):
    cfg = {"native_propagation_enabled": True, "grace_period": 10 ** 9, "scaling_interval": 10 ** 9}
    cfg.update(extra or {})
    g = Graph(config=cfg, native_node_store=True, native_hyperedge_store=True)
    if not getattr(g, "_native_nodes", False):
        pytest.skip("this build does not run the native stores")
    for n in ("a", "b", "z", "c", "d", "anchor"):
        g.create_node(node_id=n)
    ids = {}
    for pre, post in (("a", "b"), ("b", "a"), ("a", "z"), ("c", "d")):
        ids[pre + ">" + post] = g.create_synapse(pre, post, weight=0.3, delay=1).synapse_id
    for n in ("a", "b", "z", "c", "d"):
        g.create_synapse("anchor", n, weight=0.05, delay=1)
    return g, ids


def _fire(g, n):
    nd = g.nodes.get(n)
    g.stimulate(n, (nd.threshold * 1.05 / g.config["decay_rate"] - nd.voltage) / max(nd.intrinsic_excitability, 1e-6))


def _run(occasions=30, reward=None, scope=None, reward_at=3, extra=None):
    logging.disable(logging.WARNING)
    try:
        g, ids = _mind(extra)
        for t in range(occasions * PERIOD):
            ph = t % PERIOD
            if ph == 0:
                _fire(g, "a"); _fire(g, "c")
            if ph == 1:
                _fire(g, "b"); _fire(g, "d")
            g.step()
            if reward is not None and ph == reward_at:
                g.inject_reward(reward, scope=set(scope) if scope else None)
        return {k: g.synapses.get(v).weight for k, v in ids.items()}
    finally:
        logging.disable(logging.NOTSET)


def test_without_reward_a_three_factor_mind_changes_no_weight():
    w = _run()
    assert w == pytest.approx({"a>b": 0.3, "b>a": 0.3, "a>z": 0.3, "c>d": 0.3}, abs=1e-6)


def test_the_plain_rule_gives_the_pair_a_direction():
    w = _run(extra={"three_factor_enabled": False})
    assert w["a>b"] > 0.34 and w["b>a"] < 0.05


def test_a_reward_gives_the_pair_a_direction_and_leaves_an_unnamed_pair_alone():
    w = _run(reward=1.0, scope=("a", "b"))
    assert w["a>b"] > 0.3 > w["b>a"]
    assert w["c>d"] == pytest.approx(0.3, abs=1e-6)
    assert w["a>z"] == pytest.approx(0.3, abs=1e-6)      # z never fired: no trace, so nothing to commit


def test_KNOWN_STATE_thirty_full_rewards_move_the_forward_link_by_less_than_a_hundredth():
    """The pairing's change is multiplied by the learning rate when it joins the trace, and the reward multiplies the
    trace by the learning rate again: the committed change is on the order of the rate squared. The plain rule moves
    the same link about seven times as far over the same pairings with no reward at all."""
    rewarded = _run(reward=1.0, scope=("a", "b"))["a>b"] - 0.3
    plain = _run(extra={"three_factor_enabled": False})["a>b"] - 0.3
    assert 0.0 < rewarded < 0.01
    assert plain > 5 * rewarded


def _one_pairing(delay, rate=0.03):
    """a fires, b the next step, then `delay` quiet steps, then ONE global reward of +1. Returns (the forward link's
    trace just before the reward, its weight change, the reverse link's weight change)."""
    logging.disable(logging.WARNING)
    try:
        g, ids = _mind({"learning_rate": rate})
        for _ in range(5):
            g.step()
        _fire(g, "a"); g.step()
        _fire(g, "b"); g.step()
        for _ in range(delay):
            g.step()
        f, r = g.synapses.get(ids["a>b"]), g.synapses.get(ids["b>a"])
        e0, w0, rw0 = f.eligibility_trace, f.weight, r.weight
        g.inject_reward(1.0)
        return e0, g.synapses.get(ids["a>b"]).weight - w0, g.synapses.get(ids["b>a"]).weight - rw0
    finally:
        logging.disable(logging.NOTSET)


def test_a_later_reward_commits_less_the_trace_fades_over_about_a_hundred_steps():
    """[2026-12-21] replaces a test of mine named "twelve steps later commits as much": that compared repeated
    pairings at three decimals (the outside reviewer's objection, and right). One pairing, one reward, full
    precision: the commit falls with the delay, to about 0.37 of its size at 100 steps."""
    now, soon, late = _one_pairing(0)[1], _one_pairing(10)[1], _one_pairing(100)[1]
    assert now > soon > late > 0.0
    assert late / now == pytest.approx(0.368, abs=0.03)


def test_KNOWN_STATE_the_commit_is_the_trace_times_the_rate_and_the_trace_already_carries_the_rate():
    """The rate enters twice: tripling it multiplies one pairing's rewarded change by about nine."""
    e1, d1, _ = _one_pairing(0, rate=0.01)
    e3, d3, _ = _one_pairing(0, rate=0.03)
    assert d1 == pytest.approx(e1 * 0.01, rel=1e-6) and d3 == pytest.approx(e3 * 0.03, rel=1e-6)
    assert d3 / d1 == pytest.approx(9.0, rel=0.02)


def test_KNOWN_STATE_one_reward_weakens_the_reverse_link_more_than_it_strengthens_the_forward_one():
    _, fwd, rev = _one_pairing(0)
    assert rev < 0.0 < fwd and abs(rev) > abs(fwd)


def test_KNOWN_STATE_a_reward_naming_one_end_of_a_link_reaches_it():
    w = _run(reward=1.0, scope=("d",))                   # only d is named; c>d has c at the other end
    assert w["c>d"] > 0.3
    assert w["a>b"] == pytest.approx(0.3, abs=1e-6)
