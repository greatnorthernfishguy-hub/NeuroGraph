# ---- Changelog ----
# [2026-12-20] DudeMan CC (Claude Fable 5.2, laptop; quest SQ11) -- CREATE
# What: a small-circuit experiment, kept as tests: what a group (hyperedge) can learn about "what follows me" under the
#       two rules the native store has today, on a mind of a few nodes with the real native stores and the real step.
# Why:  outside look 2026-12-20 (docs reports/2026-12-20-outside-look-neurograph-as-a-mind.md): "small native
#       experiments ... an assembly acquires an output"; and #1269, the original rule cannot be met (three firings
#       inside one five-step window by a cell that rests two steps: 1, 4, 7). These pin what IS, so the repair
#       (docs superpowers/specs/2026-12-20-what-follows-a-group-design.md) has a before to be read against.
# How:  one group of three members fired together every 20 steps; one node made to fire two steps after it every time
#       (a true follower); one node driven as hard as a node can fire (a bystander). Each node keeps a faint tie to an
#       anchor so the orphan sweep leaves it. Default engine settings; native node and hyperedge stores.
# -------------------
import logging

import pytest

from neuro_foundation import Graph

PERIOD, LAG = 20, 2


def _mind():
    g = Graph(config={"native_propagation_enabled": True, "grace_period": 10 ** 9}, native_node_store=True,
              native_hyperedge_store=True)
    if not (getattr(g, "_native_nodes", False) and getattr(g, "_native_he_passes", False)):
        pytest.skip("this build does not run the native hyperedge passes")
    names = ("m1", "m2", "m3", "follower", "busy")
    for n in names:
        g.create_node(node_id=n)
    he = g.create_hyperedge({"m1", "m2", "m3"})
    g.create_node(node_id="anchor")
    for n in names:
        g.create_synapse("anchor", n, weight=0.05, delay=1)
    return g, he.hyperedge_id


def _fire(g, n):
    nd = g.nodes.get(n)      # past the firing point after the step's leak (working map: x 1.02 / decay at least)
    g.stimulate(n, (nd.threshold * 1.05 / g.config["decay_rate"] - nd.voltage) / max(nd.intrinsic_excitability, 1e-6))


def _run(g, hid, occasions, busy=True):
    seen = {"group": 0, "follower": 0, "busy": 0, "most_busy_in_a_window": 0}
    last, in_window = None, 0
    for t in range(occasions * PERIOD):
        ph = t % PERIOD
        if ph == 0:
            for m in ("m1", "m2", "m3"):
                _fire(g, m)
        if ph == LAG:
            _fire(g, "follower")
        if busy:
            _fire(g, "busy")
        r = g.step()
        fired = set(r.fired_node_ids)
        if hid in set(r.fired_hyperedge_ids):
            seen["group"] += 1
            last, in_window = t, 0
        elif last is not None and t - last <= 5 and "busy" in fired:
            in_window += 1
            seen["most_busy_in_a_window"] = max(seen["most_busy_in_a_window"], in_window)
        seen["follower"] += "follower" in fired
        seen["busy"] += "busy" in fired
    return seen, list(g.hyperedges.get(hid).output_targets)


def test_the_original_rule_learns_nothing_from_a_true_follower_or_from_the_fastest_node():
    """#1269 by experiment: 25 firings of the group, a follower two steps after every one, and a node firing as fast
    as a node can. The rule wants three firings of one node inside one five-step window; a node rests two steps, so
    two is the most there can be."""
    logging.disable(logging.WARNING)
    try:
        g, hid = _mind()
        seen, targets = _run(g, hid, 25)
    finally:
        logging.disable(logging.NOTSET)
    assert seen["group"] >= 25 and seen["follower"] >= 24
    assert seen["busy"] > 5 * seen["group"]                 # it fired every third step
    assert seen["most_busy_in_a_window"] == 2               # never the three the rule asks for
    assert targets == []


def test_by_occasions_learns_the_true_follower():
    logging.disable(logging.WARNING)
    try:
        g, hid = _mind()
        g.hyperedges.set_follow_occasions(3.0, 20000.0, 10, False)
        seen, targets = _run(g, hid, 6, busy=False)
    finally:
        logging.disable(logging.NOTSET)
    assert targets == ["follower"]


def test_KNOWN_FAULT_by_occasions_also_takes_a_node_that_is_merely_busy():
    """The rule's own declared weakness ("it is still how often a node follows, a slower coincidence", 12-07): a node
    that fires all the time is in every window, and is learned as readily as the true follower. This pins the fault;
    the repair design weighs a node's firing AFTER the group against its firing BEFORE it."""
    logging.disable(logging.WARNING)
    try:
        g, hid = _mind()
        g.hyperedges.set_follow_occasions(3.0, 20000.0, 10, False)
        seen, targets = _run(g, hid, 6)
    finally:
        logging.disable(logging.NOTSET)
    assert sorted(targets) == ["busy", "follower"]
