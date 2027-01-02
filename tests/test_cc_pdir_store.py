# ---- Changelog ----
# [2027-01-01 21:27] DudeMan CC (Claude Opus 5.6, laptop; rework stage 5, addendum A) -- the backfill test expects the newly stamped directions in the store.
# [2027-01-01 20:51] DudeMan CC (Claude Opus 5.6, laptop; rework stage 5) -- cc_pdir_sweep is gone: its two uses here call the store's own pdir_adopt, or go.
# [2026-11-28] DudeMan CC (Claude Fable 5.2, laptop; quest SQ11, punch #1216 S2) -- CREATE
# What: pins CC_NG_PDIR_STORE on the real engine with the native stores: the enabler (off, no graph, a store without
#       pdir_adopt raises, on moves the directions); with the store adopted the checkpoint file is the same bytes;
#       neuro_foundation.node_poincare_dir returns what poincare_dir_array returned; a run of steps (Python
#       propagation and the native pass) on an adopted graph ends in the same checkpoint bytes as on a plain one;
#       cc_reground_synapse_delays reports the same; the backfill stamps nothing on adopted nodes; a re-stamp
#       through the dict is what readers see at once and what cc_pdir_sweep moves; the file restores to a plain graph.
#       The key stays in the dict with None (the dict keeps its place); only the bytes live in the store.
# Why:  the direction leaves the Python dict and becomes the node store's own payload; nothing may read differently.
# How:  twin graphs built the same way from a seed; one adopted. Skipped on a wheel without NodeStore.pdir_adopt.
# -------------------
import os
import random
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

import neuro_foundation as nf
from neuro_foundation import CheckpointMode
import cc_ng_organism as org

DIM = 16


def _built(native_prop=False):
    old = (nf._NATIVE_NODE_STORE_DEFAULT, nf._NATIVE_HYPEREDGE_STORE_DEFAULT)
    nf.set_native_node_store_default(True)
    nf.set_native_hyperedge_store_default(True)
    try:
        g = nf.Graph()
    finally:
        nf.set_native_node_store_default(old[0])
        nf.set_native_hyperedge_store_default(old[1])
    if not hasattr(type(g.nodes), "pdir_adopt"):
        pytest.skip("node store without pdir_adopt (an older ng_tract)")
    if native_prop:
        g.config["native_propagation_enabled"] = True
    r = random.Random(11)
    rs = np.random.RandomState(11)
    for i in range(30):
        meta = {"creation_mode": "conversational", "_forest_content": "turn %d" % (i // 3)}
        if i % 6 != 5:
            v = rs.randn(DIM).astype(np.float32)
            meta["poincare_dir"] = nf.pack_poincare_dir(v / np.linalg.norm(v))
        meta["source"] = "cc"
        g.create_node(node_id="n%02d" % i, metadata=meta)
        if i % 4 == 0:
            g.nodes["n%02d" % i].manifold_type = "spherical"
    for _ in range(90):
        a, b = r.sample(range(30), 2)
        g.create_synapse("n%02d" % a, "n%02d" % b, weight=r.uniform(0.3, 1.6))
    return g


_SEED_FILE = {}


def _graph(native_prop=False):
    """A graph restored from one saved file per kind, so two calls give byte-identical graphs (synapse ids are
    random uuids at creation)."""
    import tempfile
    if native_prop not in _SEED_FILE:
        d = tempfile.mkdtemp(prefix="pdir_seed_")
        p = os.path.join(d, "seed.msgpack")
        _built(native_prop).checkpoint(p, CheckpointMode.FULL)
        _SEED_FILE[native_prop] = p
    old = (nf._NATIVE_NODE_STORE_DEFAULT, nf._NATIVE_HYPEREDGE_STORE_DEFAULT)
    nf.set_native_node_store_default(True)
    nf.set_native_hyperedge_store_default(True)
    try:
        g = nf.Graph()
    finally:
        nf.set_native_node_store_default(old[0])
        nf.set_native_hyperedge_store_default(old[1])
    g.restore(_SEED_FILE[native_prop])
    if native_prop:
        g.config["native_propagation_enabled"] = True
    return g


class _Ids:
    """uuid4 replaced by a counter, so two runs create the same ids."""
    def __init__(self):
        self.n = 0

    def uuid4(self):
        import uuid as _u
        self.n += 1
        return _u.UUID(int=self.n)


def _file(g, tmp_path, name):
    p = str(tmp_path / (name + ".msgpack"))
    g.checkpoint(p, CheckpointMode.FULL)
    return open(p, "rb").read()


def _run(g, monkeypatch, steps=12):
    ids = _Ids()
    monkeypatch.setattr(nf.uuid, "uuid4", ids.uuid4)
    r = random.Random(5)
    random.seed(5)
    np.random.seed(5)
    for _ in range(steps):
        for nid in r.sample(sorted(g.nodes.keys()), 8):
            g.nodes[nid].voltage += 1.5
        g.step()


def test_enabler(monkeypatch):
    g = _graph()
    monkeypatch.setattr(org, "PDIR_STORE", False)
    assert org.cc_enable_pdir_store(g) == 0 and g.nodes.pdir_on is False
    assert "poincare_dir" in g.nodes["n00"].metadata
    monkeypatch.setattr(org, "PDIR_STORE", True)
    assert org.cc_enable_pdir_store(None) == 0

    class G:
        nodes = {}
    with pytest.raises(RuntimeError):
        org.cc_enable_pdir_store(G())
    assert org.cc_enable_pdir_store(g) == 25 and g.nodes.pdir_count() == 25 and g.nodes.pdir_on is True
    assert g.nodes["n00"].metadata["poincare_dir"] is None                     # the key stays, the bytes left


def test_the_file_and_every_reader_are_unchanged(tmp_path):
    g, h = _graph(), _graph()
    before = _file(g, tmp_path, "a")
    assert before == _file(h, tmp_path, "b")
    want = {nid: nf.poincare_dir_array(g.nodes[nid].metadata) for nid in g.nodes.keys()}
    g.nodes.pdir_adopt()
    assert _file(g, tmp_path, "c") == before
    for nid, w in want.items():
        got = nf.node_poincare_dir(g.nodes[nid])
        assert (got is None) == (w is None)
        if w is not None:
            assert got.dtype == np.float32 and got.tobytes() == w.tobytes()
            assert nf.poincare_dir_array(g.nodes[nid].metadata) is None        # it left the dict
    assert org.cc_reground_synapse_delays(g, dry_run=True) == org.cc_reground_synapse_delays(h, dry_run=True)
    assert org.cc_reground_synapse_delays(h, dry_run=True)["skipped_no_geometry"] < 90
    # the written file restores into a plain graph with the directions back in the dicts
    p = str(tmp_path / "c.msgpack")
    k = _graph()
    k.restore(p)
    assert k.nodes.pdir_count() == 0 and k.nodes["n00"].metadata["poincare_dir"] == h.nodes["n00"].metadata["poincare_dir"]


@pytest.mark.parametrize("native_prop", [False, True])
def test_a_run_of_steps_ends_in_the_same_checkpoint(tmp_path, monkeypatch, native_prop):
    g, h = _graph(native_prop), _graph(native_prop)
    g.nodes.pdir_adopt()
    _run(g, monkeypatch)
    _run(h, monkeypatch)
    assert g.timestep == h.timestep == 12 and len(g.synapses) == len(h.synapses)
    for x in (g, h):                                                           # the pass that was asked for is the one that ran
        assert bool(x.__dict__.get("_prop_is_native")) is native_prop
    assert _file(g, tmp_path, "g") == _file(h, tmp_path, "h")
    fired = sum(1 for n in h.nodes.values() if n.last_spike_time != float("-inf"))
    assert fired >= 8                                                          # the run did propagate


def test_the_backfill_stamps_nothing_on_adopted_nodes(tmp_path):
    g = _graph()
    g.nodes.pdir_adopt()
    before = _file(g, tmp_path, "a")
    stamped = org.cc_stamp_missing_geometry(g)
    # only the 5 nodes that never had a direction can be stamped (from their own text); the 25 adopted ones are skipped
    # [2027-01-01] this line used to pin the late direction: it expected 25, the new ones waiting in their dicts for the sweep
    assert stamped <= 5 and g.nodes.pdir_count() == 25 + stamped
    for nid in g.nodes.keys():
        if g.nodes.pdir_has(nid):
            assert g.nodes[nid].metadata["poincare_dir"] is None
    if stamped == 0:
        assert _file(g, tmp_path, "b") == before


def test_a_restamp_through_the_dict_is_read_at_once_and_adopted(tmp_path):
    g, h = _graph(), _graph()
    g.nodes.pdir_adopt()
    new = nf.pack_poincare_dir(np.ones(DIM, dtype=np.float32) / 4.0)
    for x in (g, h):
        x.nodes["n01"].metadata["poincare_dir"] = new                          # a writer that knows only the dict
    assert nf.node_poincare_dir(g.nodes["n01"]).tobytes() == new
    assert _file(g, tmp_path, "g1") == _file(h, tmp_path, "h1")
    assert g.nodes.pdir_adopt() == 1 and g.nodes["n01"].metadata["poincare_dir"] is None
    assert nf.node_poincare_dir(g.nodes["n01"]).tobytes() == new
    assert _file(g, tmp_path, "g2") == _file(h, tmp_path, "h1")
    # a rollback that puts back what the dict held before a repeat deposit (None) restores the store's direction
    old = h.nodes["n02"].metadata["poincare_dir"]
    before = g.nodes["n02"].metadata["poincare_dir"]
    assert before is None
    g.nodes["n02"].metadata["poincare_dir"] = new
    g.nodes["n02"].metadata["poincare_dir"] = before
    assert nf.node_poincare_dir(g.nodes["n02"]).tobytes() == old
    # a key removed BEFORE the direction after one was added behind it: still the same file (review, Grok 4.7)
    for x in (g, h):
        x.nodes["n03"].metadata["later"] = 1
        x.nodes["n03"].metadata.pop("creation_mode")
    assert _file(g, tmp_path, "g3") == _file(h, tmp_path, "h3")
