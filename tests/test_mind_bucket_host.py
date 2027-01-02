# ---- Changelog ----
# [2027-01-02] DudeMan CC (Claude Opus 5.6, laptop; order "the bucket on the mind", D2, D3, C2, C8) -- CREATE
# What: the host's side: each hosted organ that takes a bucket gets ONE of its own, over the mind's own node table; what a real step fired is in an
#       organ's core after its dip, with the direction the mind stamped, also of a node born between two dips; a dip with no step between learns
#       nothing; the mind is byte for byte the same with dips and without; an organ without a bucket is named with its reason.
# Why:  docs: bucket_order.md. The organ's side: Elmer's tests/test_mind_bucket.py. How: a real Graph on the native stores, the real wheel.
# -------------------
import os
import random
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

import ng_tract
import cc_ng_organism as org
import neuro_foundation as nf

if not hasattr(ng_tract, "MindBucket"):
    pytest.skip("this ng_tract has no MindBucket", allow_module_level=True)

DIM = 768


@pytest.fixture(autouse=True)
def _own(monkeypatch):
    for k in [k for k in os.environ if k.startswith(("CC_NG_", "NG_TRACT_"))]:
        monkeypatch.delenv(k)
    monkeypatch.setattr(org, "_cc_module_instances", {})


def _dir(seed):
    v = np.random.RandomState(seed).randn(DIM).astype(np.float32)
    return v / np.linalg.norm(v)


def _mind(n=12):
    g = nf.Graph({"native_propagation_enabled": True}, native_node_store=True, native_hyperedge_store=True)
    for i in range(n):
        g.create_node(node_id="n%02d" % i, metadata={"cc": True})
    r = random.Random(3)
    for _ in range(3 * n):
        a, b = r.sample(range(n), 2)
        g.create_synapse("n%02d" % a, "n%02d" % b, weight=r.uniform(0.2, 0.9))
    g.create_hyperedge({"n00", "n01", "n02"}, output_targets=["n03"])
    g.nodes.pdir_adopt()
    for i in range(n):
        g.nodes.pdir_set("n%02d" % i, _dir(i).tobytes())
    return g


def _fire(g, *ids):
    for nid in ids:
        g.nodes[nid].voltage = 5.0
        g.nodes[nid].refractory_remaining = 0
    return g.step()


class Organ:
    """What an organ must have: take_bucket, a core of its own with its own rim, its own account."""

    def __init__(self):
        self.core = ng_tract._NGLiteCore("organ", {"receptor_layer_enabled": False})
        self.core.seed_constitutional([{"embedding": _dir(9999).tolist(), "description": "rim"}])
        self.core.bind_target("river:event")
        self.given = []

    def take_bucket(self, bucket):
        self.given.append(bucket)

    def dip(self):
        return self.given[0].dip(self.core)

    def intake_figures(self):
        return self.core.intake_figures()


def _host(*names):
    for m in names:
        org._cc_module_instances[m] = Organ()
    return [org._cc_module_instances[m] for m in names]


def test_each_hosted_organ_gets_one_bucket_of_its_own_and_each_meets_everything_that_fired():
    g, (a, b) = _mind(), _host("a", "b")
    _fire(g, "n05")                                                    # before the buckets were made: not theirs
    assert org.cc_give_buckets(g) == {"a": "", "b": ""}
    assert [type(x).__name__ for x in a.given + b.given] == ["MindBucket"] * 2 and a.given[0] is not b.given[0]
    fired = set(_fire(g, "n00", "n01").fired_node_ids) | set(_fire(g, "n02").fired_node_ids)
    assert a.dip()["learned"] == b.dip()["learned"] == len(fired) >= 3
    assert org.cc_intake_figures()["a"]["learned"] == org.cc_intake_figures()["b"]["learned"] == len(fired)


def test_what_it_learns_is_the_direction_the_mind_stamped_also_of_a_node_born_between_two_dips():
    """Stage 5 and the bucket together: the direction is in the store the moment the node is stamped."""
    from universal_ingestor import SimpleVectorDB
    g, (a,) = _mind(), _host("a")
    org.cc_give_buckets(g)
    v = _dir(77)
    org._cc_deposit_memory_node(g, SimpleVectorDB(), "born", v, "text", {"cc": True})
    fired = _fire(g, "born").fired_node_ids
    answer = a.dip()
    assert "born" in fired and (answer["learned"], answer["no_direction"]) == (len(fired), 0)
    want = np.frombuffer(nf.pack_poincare_dir(org._cc_embed_to_poincare_dir(v)), dtype=np.float32)
    held = [np.asarray(n["embedding"], dtype=np.float32) for n in a.core.export_state()["nodes"].values() if not n["constitutional"]]
    assert max(float(np.dot(h, want) / np.linalg.norm(h) / np.linalg.norm(want)) for h in held) > 0.9999


def test_with_no_step_between_two_dips_the_second_learns_nothing():
    """LAW 8, C8: the dip has a clock of its own; what it can find is what the mind did meanwhile."""
    g, (a,) = _mind(), _host("a")
    org.cc_give_buckets(g)
    _fire(g, "n00")
    assert a.dip()["learned"] >= 1
    for _ in range(3):
        answer = a.dip()
        assert (answer["learned"], answer["busy"], answer["rim_whole"], answer["step_went_back"]) == (0, False, True, False)
    f = org.cc_intake_figures()["a"]
    assert f["dips"] == 4


def test_the_mind_is_the_same_with_dips_and_without(tmp_path, monkeypatch):
    """The step gains nothing and a dip leaves nothing: the same made-up life, once with an organ and once without, ends in the same checkpoint."""
    def life(path, organ):
        ids = types.SimpleNamespace(n=0)

        def uuid4():
            import uuid
            ids.n += 1
            return uuid.UUID(int=ids.n)
        monkeypatch.setattr(nf.uuid, "uuid4", uuid4)
        random.seed(5), np.random.seed(5)
        g = _mind()
        org._cc_module_instances.clear()
        o = _host("a")[0] if organ else None
        if organ:
            org.cc_give_buckets(g)
        for k in range(30):
            _fire(g, "n%02d" % (k % 12), "n%02d" % ((k * 5) % 12))
            if organ:
                o.dip()
        if organ:
            assert o.core.intake_figures()["learned"] >= 30
        import msgpack
        g.checkpoint(str(path))
        state = msgpack.unpackb(path.read_bytes(), raw=False, strict_map_key=False)
        return state
    with_, without = life(tmp_path / "a.msgpack", True), life(tmp_path / "b.msgpack", False)
    differ = [k for k in with_ if with_[k] != without[k]]
    assert set(with_) == set(without) and len(with_["nodes"]) == 12
    assert differ == [] or set(differ) <= {"saved_at", "timestamp", "created_at"}, differ


def test_an_organ_without_a_bucket_is_named_with_its_reason(monkeypatch):
    g, (a, b) = _mind(), _host("a", "b")
    org._cc_module_instances["plain"] = types.SimpleNamespace()
    b.take_bucket = lambda _b: 1 / 0
    got = org.cc_give_buckets(g)
    assert got == {"a": "", "b": "ZeroDivisionError: division by zero", "plain": "it takes none"}
    assert set(org.cc_intake_figures()) == {"a", "b"}
    python = nf.Graph({}, native_node_store=False)
    a.given.clear()
    assert org.cc_give_buckets(python)["a"].startswith("TypeError") and a.given == []
    monkeypatch.delattr(ng_tract, "MindBucket")
    assert org.cc_give_buckets(g)["a"].startswith("AttributeError") and a.given == []


def test_a_table_that_holds_no_directions_gives_nobody_a_bucket_and_the_organ_is_told():
    """CC_NG_PDIR_STORE off: the directions are in the nodes' dicts, the table has none, every dip would come back clean and empty."""
    g = nf.Graph({"native_propagation_enabled": True}, native_node_store=True, native_hyperedge_store=True)
    g.create_node(node_id="n00", metadata={"poincare_dir": _dir(0).tobytes()})
    (a,), told = _host("a"), []
    a.no_bucket = told.append
    got = org.cc_give_buckets(g)
    assert "CC_NG_PDIR_STORE is not on" in got["a"] and told == [got["a"]] and a.given == []
    g.nodes.pdir_adopt()
    assert org.cc_give_buckets(g) == {"a": ""} and len(a.given) == 1 and len(told) == 1


def test_nothing_of_it_is_on_the_minds_step():
    """D1, D3: the mind's step gains nothing. The protected engine file is byte for byte that of the stage before."""
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for name in ("neuro_foundation.py", "openclaw_hook.py", "stream_parser.py", "activation_persistence.py", "tonic_thread.py"):
        src = open(os.path.join(here, name)).read()
        for word in ("MindBucket", "_mind_did", "StepCarrier", "cc_give_buckets"):
            assert word not in src, (name, word)
