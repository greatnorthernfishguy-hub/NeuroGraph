"""The tract magic is two bytes, "BT", never a number; nobody builds a frame by hand.

# ---- Changelog ----
# [2026-12-30] DudeMan CC (Claude Fable 5.2, laptop) — Created.
#   What: (1) THE RULE: searches this repository's own tracked source and fails,
#         naming file and line, when the magic is held as a number (any integer
#         literal whose value is the two magic bytes read as one number, in either
#         byte order, in any base) or when a frame check is done by hand (crc32).
#         (2) BEHAVIOUR: the bytes deposit_outbound_intent leaves on disk begin
#         0x42 0x54, the installed wheel's reader reads them back, an empty
#         embedding is accepted, a failed deposit is said at ERROR and returns
#         False. (3) AGREEMENT: the same bytes are read by Animus's reader.
#         (4) LATE WRITER (law review 43 E(i), added the same day on the
#         Executive's ruling): a writer that opened the tract before a drain's
#         rename waits for the tract lock and lands in the new file. True only
#         for a wheel that has the lock (ng-tract-rs e848af1 lineage); with a
#         wheel of ng-tract-rs main (no lock) that test fails and the loss is open.
#   Why:  deposit_outbound_intent packed the magic as a number and so wrote "TB";
#         Animus read it the same wrong way, so the pair agreed and three earlier
#         repairs passed it by. Josh 2026-12-30: "There should NEVER be any
#         reversed bytes or differing formats." A rule nobody runs comes back.
#   How:  Python source is read with tokenize, so only CODE is searched: comments
#         and strings (docstring changelogs that record the old bug) are excused
#         by being comments and strings, never by a list of file names. Other
#         tracked text source is searched line by line with its comments cut off.
# -------------------
"""
import io
import logging
import os
import re
import subprocess
import sys
import tokenize
from pathlib import Path

import pytest

_NG_DIR = str(Path(__file__).resolve().parent.parent)
if _NG_DIR not in sys.path:
    sys.path.insert(0, _NG_DIR)

MAGIC = b"BT"
# The two forbidden numbers are derived from the bytes, so this file holds no
# such literal itself: "BT" read as one big-endian number, and the reverse.
_FORBIDDEN_NUMBERS = {
    int.from_bytes(MAGIC, "big"): 'the magic "BT" held as a number',
    int.from_bytes(MAGIC, "little"): 'the reversed magic "TB" held as a number',
}
# A frame check done by hand. The wheel owns the check; no source here needs it.
_FORBIDDEN_NAMES = {"crc32": "a frame check by hand (crc32): the wheel checks frames"}

# Tracked text source that is not Python, and how each kind marks a comment.
_LINE_COMMENT = {
    ".sh": "#", ".bash": "#", ".toml": "#", ".yml": "#", ".yaml": "#", ".service": "#",
    ".rs": "//", ".js": "//", ".ts": "//", ".mjs": "//", ".cjs": "//", ".c": "//", ".h": "//",
}
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_.])(0[xX][0-9A-Fa-f_]+|0[oO][0-7_]+|0[bB][01_]+|[0-9][0-9_]*)")
_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _tracked_files():
    out = subprocess.run(
        ["git", "ls-files", "-z"], cwd=_NG_DIR, capture_output=True, check=True
    ).stdout
    return [p for p in out.decode("utf-8", "surrogateescape").split("\0") if p]


def _int_value(text):
    try:
        return int(text.replace("_", ""), 0)
    except ValueError:
        try:
            return int(text.replace("_", ""), 10)  # e.g. a leading-zero decimal
        except ValueError:
            return None


def _scan_python(rel, source):
    """Violations in the CODE of one Python source: comments and strings are not read."""
    found = []
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        # Not tokenizable (e.g. an archived Python 2 file). It is still searched,
        # line by line with comments cut off, rather than passed over.
        return _scan_lines(rel, source, "#")
    for tok in tokens:
        if tok.type == tokenize.NUMBER:
            value = _int_value(tok.string)
            if value in _FORBIDDEN_NUMBERS:
                found.append((rel, tok.start[0], _FORBIDDEN_NUMBERS[value], tok.line.strip()))
        elif tok.type == tokenize.NAME and tok.string in _FORBIDDEN_NAMES:
            found.append((rel, tok.start[0], _FORBIDDEN_NAMES[tok.string], tok.line.strip()))
    return found


def _scan_lines(rel, source, comment_mark):
    found = []
    for lineno, line in enumerate(source.splitlines(), 1):
        code = line.split(comment_mark, 1)[0]
        for m in _NUMBER_RE.finditer(code):
            value = _int_value(m.group(1))
            if value in _FORBIDDEN_NUMBERS:
                found.append((rel, lineno, _FORBIDDEN_NUMBERS[value], line.strip()))
        for m in _NAME_RE.finditer(code):
            if m.group(0) in _FORBIDDEN_NAMES:
                found.append((rel, lineno, _FORBIDDEN_NAMES[m.group(0)], line.strip()))
    return found


def find_violations():
    found = []
    scanned = 0
    for rel in _tracked_files():
        suffix = Path(rel).suffix.lower()
        if suffix != ".py" and suffix not in _LINE_COMMENT:
            continue
        path = Path(_NG_DIR) / rel
        if not path.is_file():
            continue  # tracked but deleted in the working tree
        source = path.read_text(encoding="utf-8", errors="replace")
        scanned += 1
        if suffix == ".py":
            found.extend(_scan_python(rel, source))
        else:
            found.extend(_scan_lines(rel, source, _LINE_COMMENT[suffix]))
    return found, scanned


# --- 1. THE RULE -----------------------------------------------------------


def test_no_magic_as_a_number_and_no_frame_by_hand_in_tracked_source():
    found, scanned = find_violations()
    assert scanned > 50, f"only {scanned} source files were searched: the search itself is broken"
    report = "\n".join(f"  {rel}:{line}: {why}\n      {text}" for rel, line, why, text in found)
    assert not found, (
        'The tract magic is the two bytes "BT", never a number, and nobody builds or '
        "checks a frame by hand: use the ng_tract wheel's writer and reader.\n" + report
    )


def test_the_rule_catches_each_forbidden_form():
    """The search is itself tested: every form the order names is caught, comments are not."""
    big = int.from_bytes(MAGIC, "big")
    little = int.from_bytes(MAGIC, "little")
    bad = [
        f'MAGIC = struct.pack("<H", {hex(big)})',
        f"MAGIC = {hex(little)}",
        f"MAGIC = {big}",
        f"magic = 0X{big:X}",
        "c = zlib.crc32(payload) & 0xFFFFFFFF",
    ]
    for line in bad:
        assert _scan_python("x.py", line + "\n"), f"not caught: {line}"
    excused = [
        f"# the old bug packed {hex(big)} as a number\n",
        f'"""Changelog: MAGIC={hex(big)}, zlib.crc32 (the old hand-built frame)."""\n',
        "x = 1  # crc32 of the payload was computed by hand here once\n",
    ]
    for src in excused:
        assert not _scan_python("x.py", src), f"a comment or string was read as code: {src}"
    assert _scan_lines("x.rs", f"const MAGIC: u16 = {hex(big)};", "//")
    assert not _scan_lines("x.rs", f"// const MAGIC: u16 = {hex(big)};", "//")


# --- 2. BEHAVIOUR ----------------------------------------------------------

_TEXT = "bt-magic agreement: written by the wheel"
_CHANNEL = "agreement"


@pytest.fixture()
def outbound(tmp_path, monkeypatch):
    path = tmp_path / "animus_outbound.tract"
    monkeypatch.setenv("ANIMUS_OUTBOUND_TRACT", str(path))
    return path


def test_deposit_writes_bt_and_the_wheel_reads_it_back(outbound):
    import msgpack
    import ng_tract
    import neurograph_rpc as rpc

    assert rpc.deposit_outbound_intent(_TEXT, _CHANNEL) is True
    data = outbound.read_bytes()
    assert data[0] == 0x42 and data[1] == 0x54, f"tract begins {data[:2]!r}, the format is b'BT'"

    entries = list(ng_tract.TractReader(data))
    assert len(entries) == 1, f"the wheel's reader read {len(entries)} entries, expected 1"
    entry = entries[0]
    assert entry.entry_type == ng_tract.ENTRY_OUTCOME
    assert entry.module_id == "neurograph"
    assert entry.target_id == "outbound_intent"
    assert entry.success is True
    # Law review 43 A: an empty embedding is accepted by the wheel's writer.
    assert entry.embedding_dim == 0
    assert msgpack.unpackb(entry.metadata(), raw=False) == {
        "module_id": "neurograph",
        "event_type": "outbound_intent",
        "payload": {"text": _TEXT, "channel_id": _CHANNEL},
    }


def test_deposits_append_whole_entries(outbound):
    import msgpack
    import ng_tract
    import neurograph_rpc as rpc

    assert rpc.deposit_outbound_intent("first", "cli") is True
    assert rpc.deposit_outbound_intent("second — with non-ASCII é", "discord") is True
    entries = list(ng_tract.TractReader(outbound.read_bytes()))
    texts = [msgpack.unpackb(e.metadata(), raw=False)["payload"] for e in entries]
    assert texts == [
        {"text": "first", "channel_id": "cli"},
        {"text": "second — with non-ASCII é", "channel_id": "discord"},
    ]


def test_a_failed_deposit_is_said_at_error_and_returns_false(tmp_path, monkeypatch, caplog):
    import neurograph_rpc as rpc

    missing_dir = tmp_path / "no_such_dir" / "animus_outbound.tract"
    monkeypatch.setenv("ANIMUS_OUTBOUND_TRACT", str(missing_dir))
    with caplog.at_level(logging.DEBUG):
        assert rpc.deposit_outbound_intent("never lands", "cli") is False
    errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert errors, "a failed deposit must be logged at ERROR"
    assert "NOT deposited" in errors[-1].getMessage()
    assert not missing_dir.exists()


def test_no_path_at_all_is_said_at_error_and_returns_false(monkeypatch, caplog):
    import neurograph_rpc as rpc

    monkeypatch.delenv("ANIMUS_OUTBOUND_TRACT", raising=False)
    monkeypatch.delenv("HOME", raising=False)
    with caplog.at_level(logging.DEBUG):
        assert rpc.deposit_outbound_intent("nowhere to go", "cli") is False
    assert any(r.levelno >= logging.ERROR for r in caplog.records)


def test_the_caller_does_not_say_deposited_when_it_was_not(tmp_path, monkeypatch, caplog):
    import neurograph_rpc as rpc

    monkeypatch.setenv("ANIMUS_OUTBOUND_TRACT", str(tmp_path / "no_such_dir" / "x.tract"))
    with caplog.at_level(logging.DEBUG):
        rpc._check_outbound_intent(
            {"lastAssistantMessage": {
                "role": "assistant",
                "content": "[OUTBOUND channel=cli]hello[/OUTBOUND]",
            }}
        )
    said = [r.getMessage() for r in caplog.records]
    assert not any("Outbound intent deposited" in m for m in said), said
    assert any(r.levelno >= logging.ERROR for r in caplog.records)


def test_a_late_writer_waits_for_the_drain_and_lands_in_the_new_file(outbound):
    """Law review 43 E(i), the writer's half: no frame is lost to a drain in progress.

    The drain (Animus) renames the tract, takes the tract lock on the renamed
    file, reads, releases, deletes. A writer that opened the tract BEFORE the
    rename must not append to the old file AFTER the drain has read it: that
    frame would be deleted unread. The wheel's writer prevents it by taking the
    same lock and re-checking that the path is still the file it opened.

    THIS HOLDS ONLY FOR A WHEEL THAT HAS THE LOCK (ng-tract-rs e848af1 lineage,
    tract_write::append_frame). A wheel built from ng-tract-rs main appends with
    no lock: there the writer does not wait, this test fails at the marked
    assertion, and the late-writer loss is NOT closed.

    The drain's steps are played here by the test, with the same flock the
    Animus reader takes (std File::lock is flock(LOCK_EX) on Linux).
    """
    import fcntl
    import threading

    import msgpack
    import ng_tract
    import neurograph_rpc as rpc

    def texts(data):
        return [msgpack.unpackb(e.metadata(), raw=False)["payload"]["text"]
                for e in ng_tract.TractReader(data)]

    assert rpc.deposit_outbound_intent("already there", "cli") is True
    staging = outbound.with_name(outbound.name + ".draining")

    # Someone holds the tract lock (in life: the drain, or another writer).
    with open(outbound, "rb") as held:
        fcntl.flock(held, fcntl.LOCK_EX)

        result = {}
        writer = threading.Thread(
            target=lambda: result.update(ok=rpc.deposit_outbound_intent("late writer", "cli"))
        )
        writer.start()  # opens the tract by its path, then waits for the lock
        writer.join(timeout=1.0)
        # (marked assertion) A wheel with no lock has already appended by now.
        assert writer.is_alive(), (
            "the wheel's writer did not wait for the tract lock: this wheel appends "
            "with no lock, and a frame written during a drain can be lost"
        )

        # The drain: rename, read under the lock, release.
        os.rename(outbound, staging)
        drained = held.read()
        fcntl.flock(held, fcntl.LOCK_UN)

    writer.join(timeout=30)
    assert not writer.is_alive(), "the writer never finished after the lock was released"
    assert result.get("ok") is True

    assert texts(drained) == ["already there"]
    assert staging.read_bytes() == drained, (
        "the late writer appended to the file the drain had already read: "
        "that frame would be deleted unread"
    )
    os.remove(staging)  # the drain deletes what it read
    assert outbound.exists(), "the late writer's frame went nowhere"
    assert texts(outbound.read_bytes()) == ["late writer"], "the late frame is in the new tract file"


# --- 3. AGREEMENT: two crates, one format ----------------------------------


def test_animus_reader_reads_what_the_wheel_wrote(outbound):
    """The wheel is built from ng-tract-rs; Animus builds against UniAI's rust_core.

    Two crates, one format: this is the test that shows they agree. It needs an
    Animus checkout that carries the canonical reader (branch
    cc-laptop-bt-magic-20261230 or later) named by BT_MAGIC_ANIMUS_DIR, and cargo.
    """
    animus_dir = os.environ.get("BT_MAGIC_ANIMUS_DIR")
    if not animus_dir:
        pytest.skip(
            "BT_MAGIC_ANIMUS_DIR is not set: the wheel-writes / Animus-reads agreement "
            "was NOT checked in this run (set it to an Animus checkout to check it)"
        )
    import neurograph_rpc as rpc

    assert rpc.deposit_outbound_intent(_TEXT, _CHANNEL) is True
    env = dict(os.environ)
    env["ANIMUS_WHEEL_WRITTEN_TRACT"] = str(outbound)
    env["ANIMUS_WHEEL_WRITTEN_TEXT"] = _TEXT
    env["ANIMUS_WHEEL_WRITTEN_CHANNEL"] = _CHANNEL
    run = subprocess.run(
        [
            "cargo", "test", "--manifest-path", str(Path(animus_dir) / "Cargo.toml"), "--lib",
            "--", "--ignored", "--exact", "outbound::tests::wheel_written_tract_is_read_by_animus",
        ],
        env=env, capture_output=True, text=True, timeout=3600,
    )
    tail = (run.stdout + "\n" + run.stderr)[-4000:]
    assert run.returncode == 0, "Animus's reader did not read the wheel's bytes:\n" + tail
    assert "1 passed" in run.stdout, "the Animus agreement test did not run:\n" + tail
    assert outbound.exists(), "the agreement test reads a copy; the wheel's file stays"
