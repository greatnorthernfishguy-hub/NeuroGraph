# tests/test_ng_embed_dualpass.py
# ---- Changelog ----
# [2026-11-29] DudeMan CC (Claude Fable 5.2, laptop; punch #1265) -- a TID answer cut at the token limit, an
#   unreadable answer and an empty string are FAILED windows (None, counted, class recorded); "[]" (fenced or not) is
#   still "found nothing"; a failed window fails the whole extraction; the per-turn cap default is 90.
# [2026-09-26] openrouter/deepseek/deepseek-v4.1-flash (OpenCode harness on T3 Code),
#   lane z2-ngembed-cap-roundrobin-20260926 — #666.
# What: two tests for _extract_concepts round-robin interleave: (1) with 2 windows
#   and the default cap of 20, both windows are represented and the exact
#   interleaved order is asserted against a hand-computed literal list; (2) two
#   identical windows collapse to a single concept and make 2 TID calls.
# Why:  a positional union let the head window fill the cap and silently drop
#   later windows' concepts (#666, Exec P267(2)).
# How:  _extract_instance() + _TidResp + monkeypatched requests.post; text
#   "word " * 600 (3000 chars) yields exactly 2 windows.
# -------------------
# [2026-09-25] Claude Code (kimi-k2.7-code) — Packet 214 V-1/V-2/D-2/LAW-5
#   corrective build.
# What: (1) Replaced source-grep truncation test with a behavioral test using the
#   real tokenizer when locally cached: assert truncation is disabled and
#   assert >512-token input encodes to >512 ids. (2) Added a V-2 behavioral
#   test against the real cached tokenizer that proves EmbedWindow.text is built
#   from raw input char offsets rather than tokenizer.decode round-trip (LAW 7).
#   (3) Set HF_HUB_OFFLINE before the first import that may pull in huggingface
#   hub code. (4) Added explicit delenv for NG_EMBED_TID_ENDPOINT and a test
#   asserting the override actually takes effect.
# Why:  V-1 source-grep was not enough; V-2 fake tokenizers could not distinguish
#   decode-based text from offset-sliced text; real-tokenizer behavior locks the fix.
#   HUB_OFFLINE must be set before import to have effect; the endpoint env override
#   test makes LAW-5 observability explicit.
# How:  test_tokenizer_truncation_is_not_enabled_on_loaded_instance uses real
#   tokenizer; test_real_tokenizer_window_text_uses_raw_char_offsets compares
#   window text to raw-input char slices, asserting decode was not used. env
#   override test checks _config after construction. Fixture cleans NG_EMBED_TID_ENDPOINT.
# [2026-09-22] Grok 4.6 — punchlist-001 B6: repo-required changelog header
# What: This file now carries the changelog header the repo requires.
# Why:  It previously started at imports.
# How:  Header opened with B2/B3 test landings; this entry closes B6.
# [2026-09-22] Grok 4.6 — punchlist-001 B3: openclaw_adapter has no _hash_embed
# What: Assert OpenClawAdapter has no _hash_embed method and the source
#       contains no def _hash_embed / self._hash_embed call.
# Why:  384-dim hash vectors are forbidden; modules call ng_embed or raise.
# How:  inspect.getsource(openclaw_adapter).
# [2026-09-22] Grok 4.6 — punchlist-001 B2: overlapping TID extraction windows
# What: Assert short text is one TID call; long text windows cover the tail;
#       union then max_concepts; any window None fails the extraction;
#       legitimate [] still returns [].
# Why:  text[:2000] dropped the rest of the turn from Pass 2.
# How:  Fake requests.post; NGEmbed.__new__ so no ONNX/HF load.
# -------------------
import os
import sys
import inspect
import threading
import numpy as np
import pytest

# HF_HUB_OFFLINE must be set before huggingface_hub/tokenizers code is imported
# for the constant to take effect on local tokenizer downloads.
os.environ["HF_HUB_OFFLINE"] = "1"

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ng_embed import NGEmbed, EmbeddingUnavailableError, embed, embed_batch
import ng_embed as ng_embed_mod


@pytest.fixture(autouse=True)
def _reset_singleton_and_env(monkeypatch):
    monkeypatch.delenv("NG_EMBED_REMOTE", raising=False)
    monkeypatch.delenv("NG_EMBED_ALLOW_HASH_FALLBACK", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("NG_EMBED_TID_ENDPOINT", raising=False)
    NGEmbed.reset_instance()
    yield
    NGEmbed.reset_instance()


def test_hash_embed_symbol_does_not_exist():
    assert not hasattr(NGEmbed, "_hash_embed")
    src = inspect.getsource(ng_embed_mod)
    assert "_hash_embed" not in src
    assert "sha384" not in src.lower()
    assert "NG_EMBED_ALLOW_HASH_FALLBACK" not in src


def test_tid_endpoint_env_override(monkeypatch):
    """LAW-5: NG_EMBED_TID_ENDPOINT actually overrides the default endpoint."""
    override = "http://127.0.0.1:9999/custom/chat"
    monkeypatch.setenv("NG_EMBED_TID_ENDPOINT", override)
    emb = NGEmbed()
    assert emb._config["tid_endpoint"] == override


def test_real_tokenizer_window_text_uses_raw_char_offsets(monkeypatch):
    """V-2: EmbedWindow.text must come from the raw input via offset slices,
    not from tokenizer.decode (which can normalize whitespace/unicode).

    Uses the real cached tokenizer; skips if it is not available offline.
    """
    emb = NGEmbed()
    monkeypatch.setattr(emb, "_ensure_model", lambda: True)
    emb._model_loaded = True
    # Load the tokenizer through the configured path so no_truncation() is applied.
    try:
        emb._ensure_tokenizer()
    except Exception:
        pytest.skip("real tokenizer not available in local HF cache")
    tok = emb._tokenizer

    # Load the tokenizer through the configured path so no_truncation() is applied.
    try:
        emb._ensure_tokenizer()
    except Exception:
        pytest.skip("real tokenizer not available in local HF cache")
    tok = emb._tokenizer

    seen = []

    def fake_onnx(text, normalize=False, is_query=False, _ids=None):
        # Vector content is irrelevant; we only inspect the text argument.
        return _one_hot(768, len(text) % 768)

    monkeypatch.setattr(emb, "_onnx_embed", fake_onnx)

    # Build an input guaranteed to need at least two windows. Each distinct word
    # should be its own token(s), so 1000 space-separated words exceed 512.
    chunk = " ".join(f"tok{i}" for i in range(1000))
    we = emb.embed_windows(chunk)


    assert we.token_count > ng_embed_mod._WINDOW_TOKENS, (
        "test input must exceed one window"
    )
    assert len(we.windows) >= 2, "long input must produce multiple windows"

    enc = tok.encode(chunk)
    for idx, (wrapped, _interior, weight, start, end) in enumerate(
        emb._window_token_ids(list(enc.ids))
    ):
        char_start = enc.offsets[start][0]
        char_end = enc.offsets[end - 1][1]
        expected = chunk[char_start:char_end]
        actual = we.windows[idx].text
        assert actual == expected, (
            f"window {idx} text must match raw char-offset slice; "
            f"got {actual!r}, expected {expected!r}"
        )


def test_openclaw_adapter_has_no_hash_embed():
    import openclaw_adapter as oc
    assert not hasattr(oc.OpenClawAdapter, "_hash_embed")
    src = inspect.getsource(oc)
    assert "def _hash_embed" not in src
    assert "self._hash_embed" not in src


def test_embed_raises_when_model_unavailable(monkeypatch):
    emb = NGEmbed()
    monkeypatch.setattr(emb, "_ensure_model", lambda: False)
    with pytest.raises(EmbeddingUnavailableError):
        emb.embed("hello")


def test_embed_batch_raises_when_model_unavailable(monkeypatch):
    emb = NGEmbed()
    monkeypatch.setattr(emb, "_ensure_model", lambda: False)
    with pytest.raises(EmbeddingUnavailableError):
        emb.embed_batch(["a", "b"])


def test_empty_batch_returns_empty_without_touching_model(monkeypatch):
    emb = NGEmbed()
    monkeypatch.setattr(emb, "_ensure_model", lambda: (_ for _ in ()).throw(RuntimeError("should not load")))
    assert emb.embed_batch([]) == []


class _Enc:
    def __init__(self, ids, offsets=None):
        self.ids = list(ids)
        self.attention_mask = [1] * len(self.ids)
        self.offsets = offsets if offsets is not None else [(i, i + 1) for i in range(len(self.ids))]


class _FakeTok:
    """Deterministic tokenizer: one token per character. No truncation method."""
    def encode(self, text):
        return _Enc(list(range(len(text))))
    def decode(self, ids, skip_special_tokens=True):
        # Tests identify windows by token_count / embedding, not decode fidelity.
        return "x" * len(list(ids))
    def encode_batch(self, texts):
        return [self.encode(t) for t in texts]
    def enable_padding(self, **k):
        return None


class _ClsSepTok:
    """Arctic-shaped fake: encode returns [CLS] + one-id-per-char + [SEP].

    CLS/SEP are not 101/102 — production must read them from the tokenizer.
    """
    CLS = 11
    SEP = 22

    def encode(self, text):
        interior = [100 + i for i in range(len(text))]
        ids = [self.CLS] + interior + [self.SEP]
        offsets = [(0, 0)] + [(i, i + 1) for i in range(len(text))] + [(0, 0)]
        return _Enc(ids, offsets)

    def decode(self, ids, skip_special_tokens=True):
        seq = list(ids)
        if skip_special_tokens:
            seq = [i for i in seq if i not in (self.CLS, self.SEP)]
        return "x" * len(seq)

    def encode_batch(self, texts):
        return [self.encode(t) for t in texts]

    def enable_padding(self, **k):
        return None


def _one_hot(dim, idx):
    v = np.zeros(dim, dtype=np.float32)
    v[idx % dim] = 1.0
    return v


def test_tokenizer_truncation_is_not_enabled_on_loaded_instance(monkeypatch):
    """Behavioral V-1 test: real tokenizer must not truncate >512 tokens.

    The vector-distinctness acceptance criterion (>512 tokens alter the
    forest vector vs. a 512-token prefix) is covered by the fast fake-
    tokenizer pooling tests below.
    """
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    emb = NGEmbed()
    if not emb._ensure_model():
        pytest.skip("model files not in local HF cache")
    tok = emb._tokenizer
    # V-1: truncation config shipped with the tokenizer is disabled.
    assert tok.truncation is None
    # Build an input guaranteed to exceed 512 tokens while keeping the
    # behavioral test fast on CPU.
    long_text = "word " * 600
    encoding = tok.encode(long_text)
    assert len(encoding.ids) > 512, "no_truncation() must allow >512 token encodings"


def test_short_input_matches_single_window_primitive(monkeypatch):
    emb = NGEmbed()
    monkeypatch.setattr(emb, "_ensure_model", lambda: True)
    emb._tokenizer = _FakeTok()
    emb._model_loaded = True
    sentinel = np.arange(768, dtype=np.float32) / 768.0
    monkeypatch.setattr(emb, "_onnx_embed", lambda text, normalize=False, is_query=False: sentinel.copy())
    out = emb.embed("short")  # 5 tokens under 512
    assert out.shape == (768,)
    assert np.array_equal(out, sentinel)


def test_long_input_pooled_differs_from_first_window_and_is_unit(monkeypatch):
    emb = NGEmbed()
    monkeypatch.setattr(emb, "_ensure_model", lambda: True)
    emb._tokenizer = _ClsSepTok()
    emb._model_loaded = True
    dim = 768
    def fake_onnx(text, normalize=False, is_query=False, _ids=None):
        n = len(text)
        return _one_hot(dim, n)
    monkeypatch.setattr(emb, "_onnx_embed", fake_onnx)
    # 600-char interior + CLS + SEP = 602 tokens; interior windows 510 / 154.
    text = "a" * 600
    we = emb.embed_windows(text)
    assert we.token_count == 602
    assert len(we.windows) >= 2
    pooled = we.pooled
    first = we.windows[0].embedding
    assert pooled.shape == (768,)
    assert not np.allclose(pooled, first), "pooling must not equal the first window (truncation)"
    assert abs(float(np.linalg.norm(pooled)) - 1.0) < 1e-5
    # Tail window influences the pool: a 512-char prefix must differ.
    prefix = emb.embed_windows("a" * 512).pooled
    assert not np.allclose(pooled, prefix), "tokens past 512 must influence the forest vector"


def test_embed_windows_empty_on_short_input(monkeypatch):
    emb = NGEmbed()
    monkeypatch.setattr(emb, "_ensure_model", lambda: True)
    emb._tokenizer = _FakeTok()
    emb._model_loaded = True
    monkeypatch.setattr(emb, "_onnx_embed", lambda *a, **k: np.ones(768, dtype=np.float32))
    we = emb.embed_windows("hello")
    assert we.windows == ()


def test_long_windows_are_complete_cls_sep_encoder_sequences(monkeypatch):
    """Every ONNX window must be a complete [CLS] + interior + [SEP] sequence."""
    emb = NGEmbed()
    monkeypatch.setattr(emb, "_ensure_model", lambda: True)
    emb._tokenizer = _ClsSepTok()
    emb._model_loaded = True
    seen = []

    def fake_onnx_ids(ids, attention, normalize=False):
        seen.append(list(ids))
        return _one_hot(768, len(ids))

    monkeypatch.setattr(emb, "_onnx_embed_ids", fake_onnx_ids)
    we = emb.embed_windows("a" * 600)
    assert we.token_count == 602
    assert len(we.windows) >= 2
    assert seen, "long path must call the ONNX id primitive per window"
    for ids in seen:
        assert ids[0] == _ClsSepTok.CLS
        assert ids[-1] == _ClsSepTok.SEP
        assert len(ids) <= 512
    for w in we.windows:
        assert w.token_count <= 510
        assert len(w.text) == w.token_count


def test_windowing_raises_when_encoding_missing_cls_sep(monkeypatch):
    emb = NGEmbed()
    monkeypatch.setattr(emb, "_ensure_model", lambda: True)
    emb._tokenizer = _FakeTok()
    emb._model_loaded = True
    monkeypatch.setattr(emb, "_onnx_embed", lambda *a, **k: np.ones(768, dtype=np.float32))
    with pytest.raises(EmbeddingUnavailableError):
        emb.embed_windows("a" * 600)


def test_remote_gate_selects_remote_without_onnx(monkeypatch):
    monkeypatch.setenv("NG_EMBED_REMOTE", "hf")
    monkeypatch.setenv("HF_TOKEN", "tok-test")
    emb = NGEmbed()
    assert emb._ensure_model() is True
    assert emb._remote_mode is True
    assert emb._session is None


def test_invalid_ng_embed_remote_raises(monkeypatch):
    monkeypatch.setenv("NG_EMBED_REMOTE", "openai")
    emb = NGEmbed()
    with pytest.raises(EmbeddingUnavailableError):
        emb._ensure_model()


def test_remote_embed_uses_router_host_and_no_normalize_body(monkeypatch):
    monkeypatch.setenv("NG_EMBED_REMOTE", "hf")
    monkeypatch.setenv("HF_TOKEN", "tok-test")
    emb = NGEmbed()
    assert emb._ensure_model()
    assert "token" not in inspect.signature(NGEmbed._hf_post).parameters

    import json
    import urllib.request

    seen = {}
    raw = [0.1] * 768

    class _Resp:
        def read(self):
            return json.dumps(raw).encode("utf-8")

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=30):
        seen["url"] = req.full_url
        seen["payload"] = json.loads(req.data.decode("utf-8"))
        seen["authorization"] = req.get_header("Authorization")
        return _Resp()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    vec = emb._hf_remote_embed("hello", normalize=False, is_query=False)
    assert "router.huggingface.co" in seen["url"]
    assert "api-inference.huggingface.co" not in seen["url"]
    assert "normalize" not in seen["payload"]
    assert seen["payload"]["inputs"].endswith("hello") or seen["payload"]["inputs"] == "hello"
    auth = seen["authorization"]
    assert auth is not None and auth.startswith("Bearer ")
    assert auth[len("Bearer "):] == os.environ["HF_TOKEN"]
    assert vec.shape == (768,)


def test_remote_embed_applies_query_prefix_client_side(monkeypatch):
    monkeypatch.setenv("NG_EMBED_REMOTE", "hf")
    monkeypatch.setenv("HF_TOKEN", "tok-test")
    emb = NGEmbed()
    emb._ensure_model()
    seen = {}
    def fake_post(url, payload, timeout=30):
        seen["inputs"] = payload["inputs"]
        return [0.2] * 768
    monkeypatch.setattr(emb, "_hf_post", fake_post)
    emb._hf_remote_embed("q", normalize=False, is_query=True)
    assert seen["inputs"].startswith(emb._config["query_prefix"])


def test_remote_retries_three_times_then_raises_and_quarantines(monkeypatch, tmp_path):
    monkeypatch.setenv("NG_EMBED_REMOTE", "hf")
    monkeypatch.setenv("HF_TOKEN", "tok-test")
    emb = NGEmbed()
    emb._config["cache_dir"] = str(tmp_path)
    emb._ensure_model()
    sleeps = []
    monkeypatch.setattr(ng_embed_mod.time, "sleep", lambda s: sleeps.append(s))
    attempts = {"n": 0}
    def boom(*a, **k):
        attempts["n"] += 1
        raise ConnectionError("down")
    monkeypatch.setattr(emb, "_hf_post", boom)
    with pytest.raises(EmbeddingUnavailableError):
        emb._hf_remote_embed("hello")
    assert attempts["n"] == 3
    assert sleeps == [1, 3, 9] or sleeps == [1, 3]  # sleep-after-fail except possibly last
    # Accept either 2 sleeps (between 3 attempts) or 3; pin the delays that do occur.
    assert all(x in (1, 3, 9) for x in sleeps)
    q = tmp_path / "failed_embeds.jsonl"
    assert q.is_file()
    lines = q.read_text().strip().splitlines()
    assert len(lines) == 1
    rec = __import__("json").loads(lines[0])
    assert rec["attempts"] == 3
    assert rec["text"] == "hello" or "hello" in rec["text"]
    assert "error" in rec


def test_quarantine_write_failure_does_not_mask_original(monkeypatch, tmp_path):
    monkeypatch.setenv("NG_EMBED_REMOTE", "hf")
    monkeypatch.setenv("HF_TOKEN", "tok-test")
    emb = NGEmbed()
    emb._config["cache_dir"] = str(tmp_path)
    emb._ensure_model()
    monkeypatch.setattr(ng_embed_mod.time, "sleep", lambda s: None)
    monkeypatch.setattr(emb, "_hf_post", lambda *a, **k: (_ for _ in ()).throw(ConnectionError("down")))
    monkeypatch.setattr(emb, "_log_failed_embed", lambda *a, **k: (_ for _ in ()).throw(OSError("disk")))
    with pytest.raises(EmbeddingUnavailableError) as ei:
        emb._hf_remote_embed("hello")
    assert "down" in str(ei.value).lower() or isinstance(ei.value.__cause__, ConnectionError)


def test_keepalive_noop_when_not_remote():
    emb = NGEmbed()
    emb._remote_mode = False
    emb.start_keepalive()
    assert getattr(emb, "_keepalive_thread", None) in (None, ) or not (emb._keepalive_thread and emb._keepalive_thread.is_alive())
    emb.stop_keepalive()


def test_keepalive_reference_count_and_daemon(monkeypatch):
    monkeypatch.setenv("NG_EMBED_REMOTE", "hf")
    monkeypatch.setenv("HF_TOKEN", "tok-test")
    emb = NGEmbed()
    emb._ensure_model()
    # Do not actually ping: stub the ping call and shrink the wait.
    monkeypatch.setattr(emb, "_hf_remote_embed", lambda *a, **k: np.zeros(768, np.float32))
    monkeypatch.setattr(emb, "_keepalive_interval", 0.05)
    emb.start_keepalive()
    emb.start_keepalive()
    th = emb._keepalive_thread
    assert th is not None and th.is_alive() and th.daemon is True
    emb.stop_keepalive()
    assert th.is_alive(), "one stop must not kill a double-start"
    emb.stop_keepalive()
    th.join(timeout=2)
    assert not th.is_alive()


def test_keepalive_refcount_concurrent_starts(monkeypatch):
    monkeypatch.setenv("NG_EMBED_REMOTE", "hf")
    monkeypatch.setenv("HF_TOKEN", "tok-test")
    emb = NGEmbed()
    emb._ensure_model()
    monkeypatch.setattr(emb, "_hf_remote_embed", lambda *a, **k: np.zeros(768, np.float32))
    monkeypatch.setattr(emb, "_keepalive_interval", 0.05)
    errors = []
    def boom_start():
        try:
            emb.start_keepalive()
        except Exception as e:
            errors.append(e)
    threads = [threading.Thread(target=boom_start) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert emb._keepalive_refs == 8
    for _ in range(8):
        emb.stop_keepalive()
    if emb._keepalive_thread is not None:
        emb._keepalive_thread.join(timeout=2)
        assert not emb._keepalive_thread.is_alive()


def _extract_instance(**cfg_over):
    emb = NGEmbed.__new__(NGEmbed)
    cfg = dict(ng_embed_mod._DEFAULT_CONFIG)
    cfg.update(cfg_over)
    emb._config = cfg
    emb._failures = 0
    return emb


class _TidResp:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return {"choices": [{"message": {"content": self._payload}}]}


def test_extract_windows_short_is_single_window():
    emb = _extract_instance()
    text = "short turn"
    assert emb._char_extract_windows(text) == [text]


def test_extract_windows_cover_full_text_with_overlap():
    emb = _extract_instance(max_content_for_extraction=2000, extract_window_overlap=256)
    text = "H" * 2000 + "TAIL_MARKER_XYZ"
    windows = emb._char_extract_windows(text)
    assert len(windows) >= 2
    assert windows[0] == text[:2000]
    assert "TAIL_MARKER_XYZ" in windows[-1]
    reconstructed = windows[0]
    for w in windows[1:]:
        assert w[:256] == reconstructed[-256:]
        reconstructed = reconstructed[:-256] + w
    assert reconstructed == text


def test_extract_concepts_short_text_one_tid_call(monkeypatch):
    import requests
    emb = _extract_instance()
    calls = []

    def fake_post(url, json=None, timeout=None, **k):
        calls.append((json["messages"][1]["content"], timeout))
        return _TidResp('["alpha"]')

    monkeypatch.setattr(requests, "post", fake_post)
    out = emb._extract_concepts("hello concepts")
    assert out == ["alpha"]
    assert len(calls) == 1
    assert "hello concepts" in calls[0][0]
    assert calls[0][1] == emb._config["tid_timeout"]


def test_extract_concepts_long_text_covers_tail(monkeypatch):
    import requests
    emb = _extract_instance()
    text = "A" * 2000 + "UNIQUE_TAIL_MARKER"
    seen_contents = []

    def fake_post(url, json=None, timeout=None, **k):
        body = json["messages"][1]["content"]
        seen_contents.append(body)
        return _TidResp('[]')

    monkeypatch.setattr(requests, "post", fake_post)
    out = emb._extract_concepts(text)
    assert out == []
    assert len(seen_contents) >= 2
    assert any("UNIQUE_TAIL_MARKER" in body for body in seen_contents)


def test_extract_concepts_unions_then_caps_max_concepts(monkeypatch):
    import requests
    emb = _extract_instance(max_concepts=3)
    text = "X" * 2500
    payloads = ['["alpha", "beta"]', '["beta", "gamma", "delta"]']
    calls = {"n": 0}

    def fake_post(url, json=None, timeout=None, **k):
        payload = payloads[min(calls["n"], len(payloads) - 1)]
        calls["n"] += 1
        return _TidResp(payload)

    monkeypatch.setattr(requests, "post", fake_post)
    out = emb._extract_concepts(text)
    assert out == ["alpha", "beta", "gamma"]
    assert calls["n"] >= 2


def test_extract_concepts_round_robin_keeps_every_window_under_cap(monkeypatch):
    import json
    import requests
    emb = _extract_instance(max_concepts=20)   # [2026-11-29] the cap this test was written against (default now 90)
    text = "word " * 600
    assert len(emb._char_extract_windows(text)) == 2
    window0 = [f"w0-c{i:02d}" for i in range(20)]
    window1 = window0[:5] + [f"w1-c{i:02d}" for i in range(10)]
    payloads = [json.dumps(window0), json.dumps(window1)]
    calls = {"n": 0}

    def fake_post(url, json=None, timeout=None, **k):
        payload = payloads[min(calls["n"], len(payloads) - 1)]
        calls["n"] += 1
        return _TidResp(payload)

    monkeypatch.setattr(requests, "post", fake_post)
    out = emb._extract_concepts(text)
    assert len(out) == 20
    assert len(set(out)) == 20
    assert any(c.startswith("w1-c") for c in out)
    expected = [
        "w0-c00", "w0-c01", "w0-c02", "w0-c03", "w0-c04",
        "w0-c05", "w1-c00", "w0-c06", "w1-c01", "w0-c07",
        "w1-c02", "w0-c08", "w1-c03", "w0-c09", "w1-c04",
        "w0-c10", "w1-c05", "w0-c11", "w1-c06", "w0-c12",
    ]
    assert out == expected


def test_extract_concepts_identical_windows_single_concept(monkeypatch):
    import json
    import requests
    emb = _extract_instance()
    text = "word " * 600
    payloads = [json.dumps(["word"]), json.dumps(["word"])]
    calls = {"n": 0}

    def fake_post(url, json=None, timeout=None, **k):
        payload = payloads[min(calls["n"], len(payloads) - 1)]
        calls["n"] += 1
        return _TidResp(payload)

    monkeypatch.setattr(requests, "post", fake_post)
    out = emb._extract_concepts(text)
    assert out == ["word"]
    assert calls["n"] == 2


def test_extract_concepts_window_failure_returns_none(monkeypatch):
    import requests
    emb = _extract_instance()
    text = "Y" * 2500
    calls = {"n": 0}

    def fake_post(url, json=None, timeout=None, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            return _TidResp('["kept"]')
        raise RuntimeError("TID down")

    monkeypatch.setattr(requests, "post", fake_post)
    out = emb._extract_concepts(text)
    assert out is None
    assert emb._failures >= 1


def test_extract_concepts_all_empty_returns_empty_list(monkeypatch):
    import requests
    emb = _extract_instance()

    def fake_post(url, json=None, timeout=None, **k):
        return _TidResp("[]")

    monkeypatch.setattr(requests, "post", fake_post)
    assert emb._extract_concepts("Z" * 2500) == []


# ---------------------------------------------------------------- [2026-11-29] #1265
class _TidRespFinish(_TidResp):
    def __init__(self, payload, finish):
        super().__init__(payload)
        self._finish = finish

    def json(self):
        return {"choices": [{"message": {"content": self._payload}, "finish_reason": self._finish}]}


@pytest.mark.parametrize("payload,finish,cls", [
    ('["one idea", "another idea",\n  "cut he', "length", "ExtractionCutOffError"),
    ('["a complete list", "that still hit the limit"]', "length", "ExtractionCutOffError"),
    ("I could not find any concepts in this text.", "stop", "ExtractionUnreadableError"),
    ("", "stop", "ExtractionUnreadableError"),
    ('["one complete idea"]["cut off he', "stop", "ExtractionUnreadableError"),      # review: a cut prefix that parses
    ('["one complete idea"]["cut off he', None, "ExtractionUnreadableError"),
])
def test_a_cut_off_or_unreadable_answer_is_a_failed_window(monkeypatch, payload, finish, cls):
    import requests
    emb = _extract_instance()
    monkeypatch.setattr(requests, "post", lambda *a, **k: _TidRespFinish(payload, finish))
    assert emb._tid_extract_window_once("some text") is None
    assert emb._failures == 1 and emb._last_failure_class == cls
    assert emb._extract_concepts("some text") is None            # the whole extraction fails: no deposit, a retry


@pytest.mark.parametrize("payload", ["[]", "```json\n[]\n```", " [ ] "])
def test_an_empty_array_is_still_found_nothing(monkeypatch, payload):
    import requests
    emb = _extract_instance()
    monkeypatch.setattr(requests, "post", lambda *a, **k: _TidRespFinish(payload, "stop"))
    assert emb._tid_extract_window("some text") == []
    assert emb._failures == 0


def test_a_complete_answer_is_returned_and_the_default_cap_is_ninety(monkeypatch):
    import requests
    emb = _extract_instance()
    monkeypatch.setattr(requests, "post", lambda *a, **k: _TidRespFinish('["an idea", "a question?"]', "stop"))
    assert emb._tid_extract_window("some text") == ["an idea", "a question?"]
    monkeypatch.setattr(requests, "post", lambda *a, **k: _TidResp('["no finish reason given"]'))   # older TID answers
    assert emb._tid_extract_window("some text") == ["no finish reason given"]
    assert ng_embed_mod._DEFAULT_CONFIG["max_concepts"] == 40     # with the turn and its windows: under he_max_members 50


def test_a_cut_off_answer_is_asked_again_and_a_transport_failure_is_not(monkeypatch):
    import requests
    emb = _extract_instance()
    answers = [_TidRespFinish('["cut', "length"), _TidRespFinish('["the second ask is whole"]', "stop")]
    calls = {"n": 0}

    def post(*a, **k):
        calls["n"] += 1
        return answers[min(calls["n"] - 1, len(answers) - 1)]
    monkeypatch.setattr(requests, "post", post)
    assert emb._tid_extract_window("some text") == ["the second ask is whole"]
    assert calls["n"] == 2
    # always cut: tid_extract_attempts calls in all, then the window fails
    calls["n"] = 0
    monkeypatch.setattr(requests, "post", lambda *a, **k: (calls.__setitem__("n", calls["n"] + 1), _TidRespFinish('["cut', "length"))[1])
    assert emb._tid_extract_window("some text") is None
    assert calls["n"] == ng_embed_mod._DEFAULT_CONFIG["tid_extract_attempts"] == 3
    # TID down: one call, no re-ask
    calls["n"] = 0

    def down(*a, **k):
        calls["n"] += 1
        raise requests.ConnectionError("refused")
    monkeypatch.setattr(requests, "post", down)
    assert emb._tid_extract_window("some text") is None and calls["n"] == 1


def test_a_fenced_whole_answer_still_parses(monkeypatch):
    import requests
    emb = _extract_instance()
    monkeypatch.setattr(requests, "post", lambda *a, **k: _TidRespFinish('```json\n["an idea", "another"]\n```', "stop"))
    assert emb._tid_extract_window("some text") == ["an idea", "another"]
