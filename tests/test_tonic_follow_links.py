# ---- Changelog ----
# [2026-12-12] DudeMan CC (Claude Fable 5.2, laptop; SQ11) -- CREATE
# What: TonicEngine._get_activation_candidates with graph.config['tonic_follow_links'].
# Why:  Josh 2026-12-12: the March neighbour rule "doesn't seem applicable as written anymore" (the neighbours came
#       last, in set order, behind a list already full of active nodes).
# How:  the method is called on a bare object carrying only what it reads (a graph stub and the config's size).
# -------------------
import types

import tonic_engine as TE


class _Syn:
    def __init__(self, post, w):
        self.post_node_id, self.weight = post, w


def _engine(follow, out, max_nodes=5):
    syn, outgoing = {}, {}
    for pre, links in out.items():
        for i, (post, w) in enumerate(links):
            sid = "%s>%d" % (pre, i)
            syn[sid] = _Syn(post, w)
            outgoing.setdefault(pre, set()).add(sid)
    g = types.SimpleNamespace(_outgoing=outgoing, synapses=syn, config=({"tonic_follow_links": True} if follow else {}))
    e = types.SimpleNamespace(_graph=g, _config=types.SimpleNamespace(max_activation_nodes=max_nodes))
    return e, lambda feats: TE.TonicEngine._get_activation_candidates(e, feats)


FEATS = {"thread_nodes": ["t1", "t2"],
         "active_nodes": [("x%d" % i, 1.0 - i * 0.01) for i in range(20)],
         "recent_spikes": [("r%d" % i, i) for i in range(20)]}
OUT = {"t1": [("weak", 0.1), ("strong", 0.9), ("mid", 0.5)], "t2": [("other", 0.7), ("strong", 0.2)]}


def test_absent_key_is_the_original_order_and_the_neighbours_get_no_place():
    _e, cands = _engine(False, OUT)
    got = [n for n, _ in cands(FEATS)]
    assert got == ["t1", "t2"] + ["x%d" % i for i in range(8)]


def test_on_the_thread_leads_by_its_strongest_links_in_turn_alternating_with_the_active():
    e, cands = _engine(True, OUT)
    got = [n for n, _ in cands(FEATS)]
    # thread first; then lead / other alternately; leads: t1's strongest, t2's strongest, t1's next ...
    assert got == ["t1", "t2", "strong", "x0", "other", "x1", "mid", "x2", "weak", "x3"]
    assert e._follow_stats == {"calls": 1, "lead_places": 4, "places": 10}


def test_on_a_hub_offers_only_its_strongest_links_not_all_of_them():
    hub = {"t1": [("h%03d" % i, i / 1000.0) for i in range(500)]}
    _e, cands = _engine(True, hub)
    got = [n for n, _ in cands({"thread_nodes": ["t1"], "active_nodes": FEATS["active_nodes"], "recent_spikes": []})]
    leads = [n for n in got if n.startswith("h")]
    assert leads == ["h499", "h498", "h497", "h496", "h495"] and len(got) == 10


def test_on_with_nothing_to_follow_the_active_fill_the_list_and_nothing_repeats():
    _e, cands = _engine(True, {})
    got = [n for n, _ in cands(FEATS)]
    assert got == ["t1", "t2"] + ["x%d" % i for i in range(8)] and len(set(got)) == len(got)


def test_on_a_lead_that_is_already_in_the_thread_or_active_is_not_offered_twice():
    _e, cands = _engine(True, {"t1": [("t2", 0.9), ("x0", 0.8), ("new", 0.1)]})
    got = [n for n, _ in cands(FEATS)]
    assert len(set(got)) == len(got) and got[:4] == ["t1", "t2", "x0", "x1"] and "new" in got


def test_on_a_link_removed_under_the_read_costs_that_node_its_leads_not_the_tick():
    """[review 2026-12-12, Codex] the read runs beside a concurrent step."""
    e, cands = _engine(True, OUT)

    class _Boom(dict):
        def get(self, k, d=None):
            raise KeyError(k)
    e._graph.synapses = _Boom()
    got = [n for n, _ in cands(FEATS)]
    assert got == ["t1", "t2"] + ["x%d" % i for i in range(8)]
