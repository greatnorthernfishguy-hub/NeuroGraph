# ---- Changelog ----
# [2027-01-01] DudeMan CC (Claude Fable 5.2, laptop; order bridge0101, the Executive) — the bridge does not read once and delete
# What: tests of ng_tract_bridge.py for the order as amended after law review 46: myelinate_tract with a torn
#       tail and with the wheel review's H1 fixture leaves the tract file whole, the cursor file unchanged and the
#       mmap empty; the drain without the wheel reads nothing, deletes nothing, moves no cursor, says so once at
#       ERROR and counts; demyelinate_tract removes nothing before every deposit has returned; the names
#       _drain_single_tract and MmapTract.preload are gone.
# Why:  each test fails on 9306081 for the reason its docstring names.
# How:  frames come from the installed ng_tract wheel's own encoder; temp dirs only. WRITTEN, NOT RUN.
# -------------------
"""Order bridge0101 tests. Temp dirs only; no live tract, cursor or checkpoint is read."""

import json
import logging
import os
import shutil
import struct
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent.parent  # the checkout under test, never ~/NeuroGraph
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import ng_tract  # noqa: E402
from ng_tract_bridge import NGTractBridge  # noqa: E402

ENVELOPE = 24


def frame(i: int, dim: int = 64) -> bytes:
    emb = np.full(dim, (i % 997) / 997.0, dtype=np.float32)
    return bytes(ng_tract.write_outcome(1.0 + i, "mod_a", "t:%d" % i, True, emb, None))


def nested(n: int, count: int) -> bytes:
    """The wheel review's H1 damage (ng-tract-rs tests/test_tract_truth.py, _nested): `count` envelopes,
    24 bytes apart from offset 0, each declaring a span to the end of the n bytes with a CRC that does
    not match; zeroes behind them."""
    out = bytearray(n)
    for k in range(count):
        i = k * ENVELOPE
        out[i:i + ENVELOPE] = (b"BT\x01\x03" + struct.pack("<I", n - i) + struct.pack("<d", 0.0)
                               + struct.pack("<I", 0xDEADBEEF) + b"\x01\x00\x00\x00")
    return bytes(out)


class _Errors(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.ERROR)
        self.lines = []

    def emit(self, record):
        self.lines.append(record.getMessage())


class BridgeDrain0101(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.mkdtemp(prefix="bridge0101_")
        self.tracts = Path(self._tmp) / "tracts"
        self.tracts.mkdir()
        self._env = {k: os.environ.get(k) for k in ("ET_TRACTS_DIR", "ET_SHARED_LEARNING_DIR")}
        os.environ["ET_TRACTS_DIR"] = str(self.tracts)
        os.environ["ET_SHARED_LEARNING_DIR"] = str(Path(self._tmp) / "shared")
        self.errors = _Errors()
        logging.getLogger("ng_tract_bridge").addHandler(self.errors)
        self.a = NGTractBridge(module_id="mod_a", tracts_dir=str(self.tracts), legacy_compat=False)
        self.tract = self.a._module_dir / "mod_b.tract"      # mod_a -> mod_b, the tract myelinate_tract reads

    def tearDown(self):
        logging.getLogger("ng_tract_bridge").removeHandler(self.errors)
        for k, v in self._env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        for mt in list(self.a._myelinated.values()):
            mt.close()
        shutil.rmtree(self._tmp, ignore_errors=True)

    # ---- myelination moves no pending entries ----

    def _myelinate_leaves_everything(self, data: bytes):
        self.tract.write_bytes(data)
        cursor_path = self.tract.with_suffix(".cursor")
        cursor_path.write_text(json.dumps({"offset": 0, "ts": 1.0, "entries": 0}))
        before = cursor_path.read_bytes()
        self.assertTrue(self.a.myelinate_tract("mod_b"))
        self.assertTrue(self.tract.exists(), "the tract file was deleted")
        self.assertEqual(self.tract.read_bytes(), data, "the tract no longer holds its bytes")
        self.assertEqual(cursor_path.read_bytes(), before, "myelinate_tract moved the consumer's cursor")
        self.assertEqual(list(self.a._module_dir.glob(".draining.*")), [])
        self.assertEqual(self.a._myelinated["mod_b"].drain(), [], "something was put into the mmap")
        mm = self.a._myelinated["mod_b"]._mm
        self.assertEqual(bytes(mm[:]), bytes(len(mm)), "the mmap is not empty")

    def test_myelinate_with_a_torn_tail_moves_nothing(self):
        """Two whole frames and a torn third (a write in flight). On 9306081 myelinate_tract renamed the
        tract, read it once and unlinked it: the tract file is gone and the torn bytes with it."""
        self._myelinate_leaves_everything(frame(0) + frame(1) + frame(2)[:50])

    def test_myelinate_with_the_h1_fixture_moves_nothing(self):
        """The wheel review's H1 case: six overlapping CRC-failed candidates, then one valid frame. On
        9306081 myelinate_tract unlinked the file, the valid frame with it (the wheel branch's reader
        holds at its work bound before it reaches that frame)."""
        self._myelinate_leaves_everything(nested(65536, 6) + frame(7))

    # ---- the drain without the wheel ----

    def test_without_the_wheel_the_drain_reads_nothing_and_says_so_once(self):
        """With ng_tract not importable, 9306081 fell back to rename, read as JSON lines, unlink: the
        tract file is deleted and its frames with it. Now nothing is read, nothing deleted, no cursor
        moves; one ERROR line, and a second call is counted and not logged again."""
        b = NGTractBridge(module_id="mod_b", tracts_dir=str(self.tracts), legacy_compat=False)
        data = frame(0) + frame(1)
        self.tract.write_bytes(data)
        cursor_path = self.tract.with_suffix(".cursor")
        real = sys.modules["ng_tract"]
        start = getattr(NGTractBridge, "_no_wheel_drains", 0)
        sys.modules["ng_tract"] = None          # `import ng_tract` now raises ImportError
        try:
            first = b._drain_all()
            second = b._drain_all()
        finally:
            sys.modules["ng_tract"] = real
        self.assertEqual((first, second), ([], []))
        self.assertTrue(self.tract.exists(), "the tract file was deleted without the wheel")
        self.assertEqual(self.tract.read_bytes(), data)
        self.assertFalse(cursor_path.exists(), "a cursor was written without the wheel")
        self.assertEqual(list(self.a._module_dir.glob(".draining.*")), [])
        self.assertEqual(NGTractBridge._no_wheel_drains - start, 2)
        self.assertEqual(b.get_stats()["no_wheel_drains"], NGTractBridge._no_wheel_drains)
        said = [line for line in self.errors.lines if "ng_tract wheel not importable" in line]
        self.assertEqual(len(said), 1 if start == 0 else 0, self.errors.lines)

    # ---- removed names ----

    def test_the_read_once_and_delete_drain_and_the_preload_are_gone(self):
        """On 9306081 both names exist."""
        import ng_tract_bridge
        self.assertFalse(hasattr(NGTractBridge, "_drain_single_tract"))
        self.assertFalse(hasattr(ng_tract_bridge.MmapTract, "preload"))

    # ---- point 7 ----

    def test_demyelinate_removes_nothing_before_every_deposit_has_returned(self):
        """Three signals wait in the mmap; the second deposit to the file tract is refused. On 9306081
        the mapping was closed, the mmap file unlinked and the pair dropped BEFORE the first deposit:
        after the refusal the mmap file is gone and the pair is no longer myelinated."""
        self.assertTrue(self.a.myelinate_tract("mod_b"))
        mt = self.a._myelinated["mod_b"]
        for i in range(3):
            line = json.dumps({"timestamp": time.time(), "module_id": "mod_a", "target_id": "m:%d" % i,
                               "success": True, "embedding": [0.5] * 8, "metadata": {}}) + "\n"
            self.assertTrue(mt.deposit(line.encode("utf-8")))
        mmap_path = self.a._module_dir / "mod_b.myelinated"
        real, calls = ng_tract.deposit_outcome, []

        def refusing(**kw):
            calls.append(kw["target_id"])
            if len(calls) == 2:
                raise ValueError("refused by the test")
            return real(**kw)

        ng_tract.deposit_outcome = refusing
        try:
            self.assertFalse(self.a.demyelinate_tract("mod_b"))
        finally:
            ng_tract.deposit_outcome = real
        self.assertEqual(calls, ["m:0", "m:1"])
        self.assertTrue(mmap_path.exists(), "the mmap file was removed before its signals were deposited")
        self.assertTrue(self.a.is_myelinated("mod_b"), "the pair was dropped before its signals were deposited")
        self.assertTrue(any("1 of 3 pending" in line for line in self.errors.lines), self.errors.lines)


if __name__ == "__main__":
    unittest.main()
