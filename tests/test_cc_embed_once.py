# ---- Changelog ----
# [2026-11-29] DudeMan CC (Claude Fable 5.2, laptop; quest SQ11, punch #1263) -- CREATE
# What: CC_NG_EMBED_ONCE: (1) the cue vector, the GSG vector, the deposit's turn vector and its windows for ONE text
#       cost one embed_windows call; (2) two askers at the same moment: one call, the second waits; (3) a failure is
#       never kept and the waiter makes its own try; (4) only the last 8 texts are kept; (5) the pooled vector handed
#       out is a private copy; (6) switch off: ng_embed.embed and embed_windows are called exactly as before.
# Why:  Josh 2026-11-29: "It should only need embedding once."
# How:  a fake NGEmbed that counts calls; no model load.
# -------------------
import os
import sys
import threading
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import cc_ng_organism as org  # noqa: E402
import ng_embed  # noqa: E402


class _Fake:
    def __init__(self, delay=0.0, fail_first=False):
        self.calls = []
        self.delay = delay
        self.fail_first = fail_first

    def embed_windows(self, text, normalize=False, is_query=False):
        self.calls.append(text)
        if self.delay:
            time.sleep(self.delay)
        if self.fail_first and len(self.calls) == 1:
            raise ng_embed.EmbeddingUnavailableError("down")
        v = np.full(768, float(len(text) % 7 + 1), dtype=np.float32)
        wins = (ng_embed.EmbedWindow(text=text[:5], embedding=v.copy(), token_count=3),) if len(text) > 20 else ()
        return ng_embed.WindowedEmbedding(pooled=v, windows=wins, token_count=3)

    def embed(self, text, normalize=False, is_query=False):
        return self.embed_windows(text, normalize=normalize, is_query=is_query).pooled


@pytest.fixture
def fake(monkeypatch):
    f = _Fake()
    monkeypatch.setattr(ng_embed.NGEmbed, "get_instance", classmethod(lambda cls, config=None: f))
    monkeypatch.setattr(ng_embed, "embed", lambda text, normalize=False, is_query=False: f.embed(text))
    st = org._CC_EMBED_ONCE
    with st["lock"]:
        st["done"].clear(); st["flying"].clear(); st["computed"] = st["reused"] = st["waited"] = 0
    return f


def test_one_text_costs_one_model_run_across_cue_gsg_and_deposit(fake, monkeypatch):
    monkeypatch.setenv("CC_NG_EMBED_ONCE", "1")
    text = "a prompt long enough to have a window of its own"
    cue = org._cc_cue_vec(text)
    gsg = org.cc_embed_once(text)
    turn = org.cc_embed_once(text)
    wins = org.cc_embed_windows_once(text).windows
    assert fake.calls == [text]
    assert len(wins) == 1 and np.allclose(turn, gsg)
    assert np.isclose(float(np.linalg.norm(cue)), 1.0)
    assert org.cc_embed_once_stats() == {"on": True, "computed": 1, "reused": 3, "waited": 0, "kept": 1}
    org.cc_embed_once("another text")
    assert fake.calls == [text, "another text"]


def test_the_pooled_vector_handed_out_is_a_private_copy(fake, monkeypatch):
    monkeypatch.setenv("CC_NG_EMBED_ONCE", "1")
    a = org.cc_embed_once("some text")
    a[:] = 0.0
    assert float(org.cc_embed_once("some text")[0]) != 0.0


def test_two_askers_at_once_share_one_run(fake, monkeypatch):
    monkeypatch.setenv("CC_NG_EMBED_ONCE", "1")
    fake.delay = 0.3
    out = []
    ts = [threading.Thread(target=lambda: out.append(org.cc_embed_once("the same prompt"))) for _ in range(3)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(5)
    assert len(out) == 3 and fake.calls == ["the same prompt"]
    st = org.cc_embed_once_stats()
    assert st["computed"] == 1 and st["waited"] + st["reused"] == 2


def test_a_failure_is_never_kept(fake, monkeypatch):
    monkeypatch.setenv("CC_NG_EMBED_ONCE", "1")
    fake.fail_first = True
    with pytest.raises(ng_embed.EmbeddingUnavailableError):
        org.cc_embed_once("text")
    assert org.cc_embed_once_stats()["kept"] == 0 and not org._CC_EMBED_ONCE["flying"]
    assert org.cc_embed_once("text") is not None          # asked again: computed this time
    assert fake.calls == ["text", "text"]


def test_only_the_last_eight_texts_are_kept(fake, monkeypatch):
    monkeypatch.setenv("CC_NG_EMBED_ONCE", "1")
    for i in range(10):
        org.cc_embed_once("text %d" % i)
    assert org.cc_embed_once_stats()["kept"] == 8
    org.cc_embed_once("text 0")                           # fell out: computed again
    org.cc_embed_once("text 9")                           # still kept
    assert len(fake.calls) == 11


def test_switch_off_is_the_calls_as_before(fake, monkeypatch):
    monkeypatch.delenv("CC_NG_EMBED_ONCE", raising=False)
    text = "a prompt long enough to have a window of its own"
    org._cc_cue_vec(text)
    org.cc_embed_once(text)
    org.cc_embed_windows_once(text)
    assert fake.calls == [text, text, text]
    assert org.cc_embed_once_stats()["kept"] == 0 and org.cc_embed_once_stats()["on"] is False


def test_prepare_uses_one_run_for_the_turn_vector_and_its_windows(fake, monkeypatch):
    monkeypatch.setenv("CC_NG_EMBED_ONCE", "1")
    fake.prepare_dual_record = lambda text: {"concepts": [], "tree_embeddings": [], "failure_class": None}
    text = "a prompt long enough to have a window of its own"
    org._cc_cue_vec(text)                                  # the recall got there first
    out = org.prepare_conversational_dual_pass(text)
    assert fake.calls == [text]
    assert out["embedding"] is not None and len(out["windows"]) == 1


def test_a_waiter_blocked_on_a_failing_first_asker_makes_its_own_try(fake, monkeypatch):
    """Review 2026-11-29: the failure with a second asker actually waiting."""
    monkeypatch.setenv("CC_NG_EMBED_ONCE", "1")
    fake.delay = 0.3
    fake.fail_first = True
    out, errs = [], []

    def ask():
        try:
            out.append(org.cc_embed_once("the same prompt"))
        except Exception as exc:  # noqa: BLE001
            errs.append(type(exc).__name__)
    a = threading.Thread(target=ask); a.start()
    time.sleep(0.1)                                   # the first asker is inside the model
    b = threading.Thread(target=ask); b.start()
    a.join(5); b.join(5)
    assert errs == ["EmbeddingUnavailableError"] and len(out) == 1      # the first failed; the waiter computed its own
    assert fake.calls == ["the same prompt", "the same prompt"]
    assert not org._CC_EMBED_ONCE["flying"]


def test_the_commons_deposit_of_the_same_prompt_reuses_the_run(fake, monkeypatch):
    monkeypatch.setenv("CC_NG_EMBED_ONCE", "1")
    seen = []

    class _Commons:
        def deposit(self, embedding, target_id, metadata=None, **k):
            seen.append(np.array(embedding)); return target_id
    monkeypatch.setattr(org, "get_cc_commons", lambda ws=None: _Commons())
    text = "a prompt long enough to have a window of its own"
    org._cc_cue_vec(text)
    assert org.deposit_cc_experience(text, "cc:experience:x", "/nonexistent-workspace") == "cc:experience:x"
    assert fake.calls == [text] and len(seen) == 1


def test_a_text_of_very_many_windows_is_not_kept(fake, monkeypatch):
    monkeypatch.setenv("CC_NG_EMBED_ONCE", "1")
    monkeypatch.setattr(org, "_CC_EMBED_ONCE_MAX_WINDOWS", 0)
    org.cc_embed_windows_once("a prompt long enough to have a window of its own")
    assert org.cc_embed_once_stats()["kept"] == 0 and org.cc_embed_once_stats()["computed"] == 1
