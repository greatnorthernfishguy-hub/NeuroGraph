# ---- Changelog ----
# [2026-12-28 16:20] DudeMan CC (Claude Opus 5.6, laptop; brief addendum 38, build 1) -- CREATE
# What: cc_gateway_deposit writes what the gateway's writer writes, and the reader the drain uses knows every id it can write.
# Why:  the daemon hands it the replies that wait at a stop. How: python3 -m pytest tests/test_cc_gateway_deposit.py
# -------------------
import pytest

ng_tract = pytest.importorskip("ng_tract")
import cc_ng_organism as org


@pytest.mark.parametrize("line, source", [(None, "cc_gateway"), ("out", "cc_gateway.self"), ("in", "cc_gateway.user")])
def test_a_text_is_on_the_gateways_tract_as_the_gateway_writes_one(monkeypatch, tmp_path, line, source):
    p = tmp_path / "turns.tract"; monkeypatch.setenv("CC_GATEWAY_TRACT_PATH", str(p))
    org.cc_gateway_deposit("one \u00e9 text", line); org.cc_gateway_deposit("two", line)
    got = list(ng_tract.TractReader(p.read_bytes()))
    assert [(e.entry_type, e.source, e.content) for e in got] == [(ng_tract.ENTRY_EXPERIENCE, source, "one \u00e9 text"), (ng_tract.ENTRY_EXPERIENCE, source, "two")]
    assert all(org.cc_gateway_source_ok(e.source) and org.cc_gateway_source_line(e.source) == line for e in got)


def test_what_cannot_be_written_raises(monkeypatch, tmp_path):
    monkeypatch.setenv("CC_GATEWAY_TRACT_PATH", str(tmp_path / "no" / "folder" / "t"))
    with pytest.raises(OSError): org.cc_gateway_deposit("x")
    with pytest.raises(KeyError): org.cc_gateway_deposit("x", "sideways")
