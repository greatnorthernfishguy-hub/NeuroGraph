"""
CC Commons persistence (#84) — the medium survives a process restart, and stays
off Syl's.

# ---- Changelog ----
# [2027-01-02] DudeMan CC (Claude Opus 5.6, laptop) -- a saved state that is refused is never written over; one that was loaded with something left out is copied first.
# [2026-10-13] Claude Code (Opus 5.5, lane nglite-rustcore) — #1096: reads the medium through NGLite.list_synapses()
#   (public read, served by either core) instead of NGLite.synapses, so this test also runs with NG_LITE_RUST_CORE=1.
# [2026-07-28] Claude Code (DudeMan CC, Opus 5) — #84 CC Commons persist/restore
# What: Covers cc_commons_checkpoint_path()/persist_cc_commons() and the restore that
#       now happens inside get_cc_commons(). Four properties: (1) the path is under CC's
#       OWN workspace and is not Syl's, (2) persist is a no-op returning False when the
#       medium was never constructed, (3) deposit -> persist -> fresh-process -> restore
#       round-trips, and (4) building CC's medium never touches the canonical
#       commons._commons singleton.
# Why: CC's Commons was in-memory only -- every daemon/gateway restart wiped the
#       deposited topology, so nothing bucketed across process lifetimes. The restore
#       lives inside get_cc_commons rather than in each host, which makes property (4)
#       the one that actually needs a guard: on the VPS this code runs INSIDE Syl's
#       process, so a regression to canonical get_commons() would silently hand CC
#       Syl's medium and start dual-writing it. That is the failure this file exists
#       to catch, not the round-trip.
# How: reset cc_ng_organism._cc_commons around each test (it is a process-wide
#       singleton, exactly like the thing it stands in for) and point workspace_dir at
#       tmp_path. Simulating "restart" is just clearing that global -- get_cc_commons
#       then re-runs its create-and-restore path against the same on-disk file.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import commons as commons_mod
import cc_ng_organism


def _emb(seed, dim=768):
    r = np.random.RandomState(seed)
    v = r.randn(dim).astype(np.float32)
    return v / (np.linalg.norm(v) + 1e-8)


def _count(commons, prefix):
    return sum(1 for s in commons._ng.list_synapses()
               if getattr(s, "target_id", "").startswith(prefix))


@pytest.fixture(autouse=True)
def _isolate_singletons():
    """Both media are process-wide singletons; hand every test a cold one and put
    whatever was there back afterward so test order can't matter."""
    cc_prev = cc_ng_organism._cc_commons
    syl_prev = commons_mod._commons
    cc_ng_organism._cc_commons = None
    commons_mod._commons = None
    yield
    cc_ng_organism._cc_commons = cc_prev
    commons_mod._commons = syl_prev


def test_checkpoint_path_is_under_cc_workspace_not_syls(tmp_path):
    """The medium's file lives under the workspace it was asked for, and nowhere near
    Syl's ~/.claude/plugins/neurograph or the canonical ~/NeuroGraph/data."""
    path = cc_ng_organism.cc_commons_checkpoint_path(str(tmp_path))

    assert path == os.path.join(str(tmp_path), "checkpoints", "commons.msgpack")
    # Distinct workspaces must yield distinct files -- this is the whole isolation
    # story at the filesystem layer.
    other = cc_ng_organism.cc_commons_checkpoint_path("/some/other/workspace")
    assert other != path

    # ~ expansion happens here, not at the call sites, so the hosts can pass the
    # tilde'd workspace strings they already hold.
    expanded = cc_ng_organism.cc_commons_checkpoint_path("~/somewhere")
    assert "~" not in expanded
    assert expanded.startswith(os.path.expanduser("~"))


def test_persist_is_a_noop_when_medium_was_never_built(tmp_path):
    """A host that never constructed the medium (gate off, early crash) must not
    write an empty file over a good one -- persist returns False and writes nothing."""
    assert cc_ng_organism._cc_commons is None
    assert cc_ng_organism.persist_cc_commons(str(tmp_path)) is False
    assert not os.path.exists(cc_ng_organism.cc_commons_checkpoint_path(str(tmp_path)))


def test_deposits_survive_a_simulated_restart(tmp_path):
    """deposit -> persist -> (process dies) -> get_cc_commons restores from disk."""
    ws = str(tmp_path)

    c1 = cc_ng_organism.get_cc_commons(ws)
    c1.deposit(_emb(1), "experience:cc-turn", metadata={"kind": "experience"})
    c1.deposit(_emb(2), "topology:cc-n1", metadata={"kind": "topology_delta"})

    assert cc_ng_organism.persist_cc_commons(ws) is True
    assert os.path.exists(cc_ng_organism.cc_commons_checkpoint_path(ws))

    # The restart: the singleton is gone, the file is not.
    cc_ng_organism._cc_commons = None
    c2 = cc_ng_organism.get_cc_commons(ws)

    assert c2 is not c1, "post-restart medium is a genuinely new object"
    assert _count(c2, "experience:") == 1
    assert _count(c2, "topology:") == 1


def test_missing_checkpoint_starts_fresh_rather_than_raising(tmp_path):
    """First-ever boot has no file. That is the normal path, not an error path."""
    c = cc_ng_organism.get_cc_commons(str(tmp_path))
    assert c is not None
    assert _count(c, "experience:") == 0


def test_corrupt_checkpoint_is_non_fatal(tmp_path):
    """A truncated/garbage checkpoint must degrade to a fresh medium, not take down
    the host it is booting inside (on the VPS, that host is Syl's process)."""
    path = cc_ng_organism.cc_commons_checkpoint_path(str(tmp_path))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"this is not msgpack")

    c = cc_ng_organism.get_cc_commons(str(tmp_path))
    assert c is not None
    assert _count(c, "experience:") == 0


def test_building_cc_medium_never_touches_syls_singleton(tmp_path):
    """The #84 restore lives inside get_cc_commons, so this is where a regression to
    canonical get_commons() would land. On the VPS that would hand CC Syl's medium
    and dual-write it -- the exact thing the direct-constructor design prevents."""
    ws = str(tmp_path)

    cc = cc_ng_organism.get_cc_commons(ws)
    assert commons_mod._commons is None, \
        "get_cc_commons must not populate the canonical process-wide singleton"

    syl = commons_mod.get_commons()
    assert cc is not syl, "CC's medium and Syl's are separate objects"
    assert commons_mod._commons is syl

    # And the separation holds through a deposit: CC's deposit must not appear in
    # Syl's medium, nor Syl's in CC's.
    cc.deposit(_emb(3), "experience:cc-only", metadata={"kind": "experience"})
    syl.deposit(_emb(4), "experience:syl-only", metadata={"kind": "experience"})

    assert _count(cc, "experience:cc-only") == 1
    assert _count(cc, "experience:syl-only") == 0
    assert _count(syl, "experience:syl-only") == 1
    assert _count(syl, "experience:cc-only") == 0


def test_persist_writes_only_ccs_medium(tmp_path):
    """persist_cc_commons writes CC's file and leaves Syl's untouched, even when both
    media are live in the same process (the VPS co-tenancy case)."""
    ws = str(tmp_path)
    syl_path = tmp_path / "syls_commons.msgpack"

    syl = commons_mod.get_commons()
    syl.deposit(_emb(5), "experience:syl-only", metadata={"kind": "experience"})
    syl.persist(str(syl_path))
    syl_bytes_before = syl_path.read_bytes()

    cc = cc_ng_organism.get_cc_commons(ws)
    cc.deposit(_emb(6), "experience:cc-only", metadata={"kind": "experience"})
    assert cc_ng_organism.persist_cc_commons(ws) is True

    assert syl_path.read_bytes() == syl_bytes_before, \
        "CC's persist must not rewrite Syl's checkpoint"

    # And what CC wrote contains CC's deposit, not Syl's.
    fresh = commons_mod.Commons()
    fresh.restore(cc_ng_organism.cc_commons_checkpoint_path(ws))
    assert _count(fresh, "experience:cc-only") == 1
    assert _count(fresh, "experience:syl-only") == 0


# ---------------------------------------------------------------- [2027-01-02] a refused load is never saved over (made files only)

@pytest.fixture(params=["python", "rust"])
def core(request, monkeypatch):
    monkeypatch.setenv("NG_LITE_RUST_CORE", "1" if request.param == "rust" else "0")
    if request.param == "rust":
        ng_tract = pytest.importorskip("ng_tract")
        monkeypatch.setattr(ng_tract, "NGLiteCore", ng_tract._NGLiteCore, raising=False)
    return request.param


def _made(ws, change):
    """A Commons of three deposits, saved by a run of its own; `change(state)` then alters the file. Returns (path, its bytes)."""
    import msgpack
    c = cc_ng_organism.get_cc_commons(ws)
    for i in range(3):
        c.deposit(_emb(i), "experience:%d" % i, metadata={"kind": "experience"})
    assert cc_ng_organism.persist_cc_commons(ws) is True
    cc_ng_organism._cc_commons = None
    path = cc_ng_organism.cc_commons_checkpoint_path(ws)
    with open(path, "rb") as f:
        state = msgpack.unpackb(f.read(), raw=False, strict_map_key=False)
    made = change(state)
    with open(path, "wb") as f:
        f.write(made if isinstance(made, bytes) else msgpack.packb(state, use_bin_type=True))
    return path, open(path, "rb").read()


def _errors(caplog):
    return [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]


def _bad_setting(state):
    state["config"]["success_boost"] = 7.0                  # the Python core takes it, the Rust core refuses the whole state


@pytest.mark.parametrize("change", [lambda s: b"\xc1 not a state", _bad_setting], ids=["garbage", "only the Rust core refuses it"])
def test_a_refused_state_is_an_error_and_its_file_is_never_written_over(tmp_path, core, change, caplog):
    path, was = _made(str(tmp_path), change)
    refused = not (core == "python" and change is _bad_setting)
    c = cc_ng_organism.get_cc_commons(str(tmp_path))
    said, state = _errors(caplog), cc_ng_organism.cc_commons_saved_state()
    if not refused:
        assert said == [] and state == {"refused": "", "saves_withheld": False, "left_out": {}} and _count(c, "experience:") == 3
        return
    assert any("was REFUSED" in m and path in m and "nothing is written over" in m for m in said) and "runs without its saved state" in said[-1]
    assert state["saves_withheld"] is True and state["refused"] and state["refused"] in said[0]
    assert c._ng.node_count() == 0, "nothing of it half loaded"
    c.deposit(_emb(9), "experience:new", metadata={"kind": "experience"})
    assert _count(c, "experience:") == 1, "it works, in memory"
    for _ in range(3):
        assert cc_ng_organism.persist_cc_commons(str(tmp_path)) is False
    with pytest.raises(commons_mod.SavesWithheld):
        c.persist(path)
    assert open(path, "rb").read() == was and os.listdir(os.path.dirname(path)) == ["commons.msgpack"] and _errors(caplog) == said
    c.persist(str(tmp_path / "elsewhere.msgpack"))         # another file is nobody's loss
    assert (tmp_path / "elsewhere.msgpack").exists()


def test_what_a_load_left_out_is_said_and_the_file_is_kept_before_the_first_save(tmp_path, core, caplog):
    def bad_node(state):
        n = next(iter(state["nodes"].values()))
        n["embedding"] = [float("nan")] * 768
    if core == "python":
        pytest.skip("the Python core leaves nothing out and counts nothing")
    path, was = _made(str(tmp_path), bad_node)
    c = cc_ng_organism.get_cc_commons(str(tmp_path))
    said = _errors(caplog)
    assert len(said) == 1 and "nodes_left_out 1" in said[0] and "links_left_out 1" in said[0] and _count(c, "experience:") == 2
    assert cc_ng_organism.cc_commons_saved_state()["left_out"] == {"nodes_left_out": 1, "links_left_out": 1}
    assert open(path, "rb").read() == was
    assert cc_ng_organism.persist_cc_commons(str(tmp_path)) is True and cc_ng_organism.persist_cc_commons(str(tmp_path)) is True
    kept = [f for f in os.listdir(os.path.dirname(path)) if ".as-loaded-" in f]
    assert len(kept) == 1 and open(os.path.join(os.path.dirname(path), kept[0]), "rb").read() == was != open(path, "rb").read()


def test_a_clean_load_and_no_file_say_nothing(tmp_path, core, caplog):
    path, _was = _made(str(tmp_path), lambda s: None)
    for ws in (str(tmp_path), str(tmp_path / "new")):
        cc_ng_organism._cc_commons = None
        cc_ng_organism.get_cc_commons(ws)
        assert cc_ng_organism.cc_commons_saved_state() == {"refused": "", "saves_withheld": False, "left_out": {}}
        assert cc_ng_organism.persist_cc_commons(ws) is True
    assert _errors(caplog) == [] and os.listdir(os.path.dirname(path)) == ["commons.msgpack"]


def test_a_save_that_fails_for_another_reason_is_a_warning(tmp_path, monkeypatch, caplog):
    c = cc_ng_organism.get_cc_commons(str(tmp_path))
    monkeypatch.setattr(c._ng, "save", lambda _p: (_ for _ in ()).throw(OSError("disk full")))
    assert cc_ng_organism.persist_cc_commons(str(tmp_path)) is False
    assert any(r.levelname == "WARNING" and "disk full" in r.getMessage() for r in caplog.records)
