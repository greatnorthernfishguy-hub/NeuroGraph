# ---- Changelog ----
# [2026-11-28] DudeMan CC (Claude Fable 5.2, laptop; quest SQ11, punch #1201) -- CREATE
# What: pins the node store's part of Graph.checkpoint_snapshot_stores on the real engine with the native stores:
#       off, the capture holds the packed node bytes as before; on, it holds a NodeCheckpointSnapshot and the file
#       written is byte-identical to the off file, with the directions in the dicts and with them in the node store;
#       what happens to the graph between capture and write (metadata, voltages, new and removed nodes, a step) is
#       not in the file; a retry writes the same file; the file restores to the same graph; a Python node store or
#       a wheel without checkpoint_snapshot is the old capture.
# Why:  a save then takes the node store's snapshot inside the step lock and packs the bytes after it.
# How:  the twin-graph builder of test_cc_pdir_store. Skipped on a wheel without NodeStore.checkpoint_snapshot.
# -------------------
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

import neuro_foundation as nf
from neuro_foundation import CheckpointMode

import test_cc_pdir_store as P

LONG = "the distance cache rebuild finished and the kernel was repopulated; " * 9


def _graph(adopt):
    g = P._graph()
    if not hasattr(type(g.nodes), "checkpoint_snapshot"):
        pytest.skip("node store without checkpoint_snapshot (an older ng_tract)")
    for i, nid in enumerate(sorted(g.nodes.keys())):
        g.nodes[nid].metadata["_forest_content"] = LONG + str(i // 3)
    if adopt:
        g.nodes.pdir_adopt()
    return g


def _write(g, cap, tmp_path, name):
    p = str(tmp_path / (name + ".msgpack"))
    g.write_checkpoint(p, cap, CheckpointMode.FULL)
    return open(p, "rb").read()


@pytest.mark.parametrize("adopt", [False, True])
def test_on_the_capture_holds_a_node_snapshot_and_the_file_is_the_same_bytes(tmp_path, adopt):
    g = _graph(adopt)
    off_cap = g.capture_checkpoint(CheckpointMode.FULL)
    assert isinstance(off_cap["nodes"], (bytes, bytearray))
    off = _write(g, off_cap, tmp_path, "off")
    g.checkpoint_snapshot_stores = True
    cap = g.capture_checkpoint(CheckpointMode.FULL)
    assert not isinstance(cap["nodes"], (bytes, bytearray)) and hasattr(cap["nodes"], "to_msgpack")
    assert len(cap["nodes"]) == len(g.nodes) == 30
    assert list(cap) == list(off_cap)                                # the same keys in the same order
    assert _write(g, cap, tmp_path, "on") == off
    assert _write(g, cap, tmp_path, "on2") == off                    # a retry writes the same file
    assert not g._step_lock._is_owned()


@pytest.mark.parametrize("adopt", [False, True])
def test_the_file_is_the_instant_of_the_capture(tmp_path, adopt):
    g = _graph(adopt)
    at_capture = _write(g, g.capture_checkpoint(CheckpointMode.FULL), tmp_path, "ref")
    g.checkpoint_snapshot_stores = True
    cap = g.capture_checkpoint(CheckpointMode.FULL)
    # the graph moves on after the capture
    for i, nid in enumerate(sorted(g.nodes.keys())):
        n = g.nodes[nid]
        n.metadata["_forest_content"] = "replaced"
        n.metadata["added"] = i
        n.metadata.pop("source", None)
        if n.metadata.get("poincare_dir") is not None or adopt:
            n.metadata["poincare_dir"] = nf.pack_poincare_dir([0.5] * P.DIM)
        n.voltage += 0.25
    g.nodes.pdir_adopt() if adopt else None
    g.create_node(node_id="later", metadata={"x": LONG})
    g.step()
    assert _write(g, cap, tmp_path, "later") == at_capture
    g.checkpoint_snapshot_stores = False
    assert _write(g, g.capture_checkpoint(CheckpointMode.FULL), tmp_path, "now") != at_capture


def test_the_on_file_restores_to_the_same_graph(tmp_path):
    g = _graph(True)
    g.checkpoint_snapshot_stores = True
    p = str(tmp_path / "on.msgpack")
    g.checkpoint(p, CheckpointMode.FULL)
    h = P._graph()
    h.restore(p)
    assert len(h.nodes) == len(g.nodes) and len(h.synapses) == len(g.synapses)
    assert bytes(h.nodes.to_checkpoint_msgpack()) == bytes(g.nodes.to_checkpoint_msgpack())
    assert h.nodes["n00"].metadata["_forest_content"] == LONG + "0"


def test_a_python_node_store_is_the_old_capture(tmp_path):
    g = nf.Graph()                                                   # no host default: the Python node store
    g.create_node(node_id="a", metadata={"k": LONG})
    g.checkpoint_snapshot_stores = True
    cap = g.capture_checkpoint(CheckpointMode.FULL)
    assert not hasattr(cap["nodes"], "to_msgpack") or isinstance(cap["nodes"], (bytes, bytearray))
    p = str(tmp_path / "py.msgpack")
    g.write_checkpoint(p, cap, CheckpointMode.FULL)
    h = nf.Graph()
    h.restore(p)
    assert h.nodes["a"].metadata["k"] == LONG
