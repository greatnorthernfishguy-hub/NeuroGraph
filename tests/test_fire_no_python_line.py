# ---- Changelog ----
# [2026-12-25 15:31] DudeMan CC (Claude Fable 5.2, laptop; landing 12-25) -- CREATE
# What: on a native node store the step never fires a node through the Python firing line. A node with a value
#       held aside (an int stamp, not the column's float) fires through NodeStore.fire: its firing is in the firing
#       record, no stamp is assigned, and _fire_python is not called.
# Why:  self-tuner outcome design section 27, landing condition 1 (ninth outside review, finding 3): the Python
#       line assigns the stamp and writes no firing record, so a real firing was missing from the record the
#       queue, the watches and the cause mark read.
# How:  the real Graph on the native stores; _fire_python replaced by a function that fails the test if called.
# -------------------
import neuro_foundation as nf
from neuro_foundation import Graph

CFG = {"native_propagation_enabled": True}


def _graph():
    g = Graph(config=dict(CFG), native_node_store=True, native_hyperedge_store=True)
    for nid in ("a", "b"):
        g.create_node(node_id=nid)
    g.step()
    return g


def _no_python_line(monkeypatch):
    def _never(*a, **k):
        raise AssertionError("the step fired a node through the Python firing line on a native node store")
    monkeypatch.setattr(nf, "_fire_python", _never)


def test_a_node_with_a_value_held_aside_fires_natively_and_is_in_the_firing_record(monkeypatch):
    g = _graph()
    _no_python_line(monkeypatch)
    g.nodes["a"].last_spike_time = 0                # an int: held aside by the native store, not in its column
    assert g.nodes.stats()[3] >= 1
    before = dict(g.nodes.sf_arrival_status(True)[0])["stamps_assigned"]
    g.stimulate("a", 50.0)
    res = g.step()                                  # on the parent: fire() said False and the Python line fired it
    assert "a" in res.fired_node_ids
    stamp = g.nodes["a"].last_spike_time
    assert type(stamp) is float and stamp > 0.0
    c = dict(g.nodes.sf_arrival_status(True)[0])
    assert c["stamps_assigned"] == before           # the Python line assigned the stamp: counted here before
    assert c["fire_held_aside"] >= 1 and c["fire_unknown"] == 0


def test_an_ordinary_firing_is_unchanged(monkeypatch):
    g = _graph()
    _no_python_line(monkeypatch)
    g.stimulate("a", 50.0)
    res = g.step()
    assert "a" in res.fired_node_ids
    assert dict(g.nodes.sf_arrival_status(True)[0])["fire_held_aside"] == 0
