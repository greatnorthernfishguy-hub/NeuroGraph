# ---- Changelog ----
# [2027-01-01] DudeMan CC (Claude Fable 5.2, laptop; order bridge0101, the Executive) — the bridge does not read once and delete
# What: tests of ng_tract_bridge.py points 4, 6 and 7 of the order: myelinate_tract with a held tail and with
#       the wheel review's H1 fixture deletes nothing; _drain_single_tract keeps the renamed file when its reader
#       did not reach the end; demyelinate_tract removes nothing before every deposit has returned.
# Why:  each test fails on 9306081 for the reason its docstring names. Points 5 and 8 of the order were stopped
#       (see the changelog of ng_tract_bridge.py), so there is no test of the drain without the wheel and none
#       of the two drains in neurograph_rpc.py.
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

    # ---- point 4 ----

    def test_myelinate_with_a_held_tail_deletes_nothing(self):
        """Two whole frames and a torn third (a write in flight). On 9306081 myelinate_tract renamed the
        tract, read it once and unlinked it: the tract file is gone and the torn bytes with it."""
        whole = frame(0) + frame(1)
        data = whole + frame(2)[:50]
        self.tract.write_bytes(data)
        self.assertTrue(self.a.myelinate_tract("mod_b"))
        self.assertTrue(self.tract.exists(), "the tract file was deleted")
        self.assertEqual(self.tract.read_bytes(), data, "the tract no longer holds its bytes")
        cursor = json.loads(self.tract.with_suffix(".cursor").read_text())
        self.assertEqual(cursor["offset"], len(whole), "the cursor is not held at the start of the torn tail")
        self.assertEqual(list(self.a._module_dir.glob(".draining.*")), [])

    def test_myelinate_with_the_h1_fixture_deletes_nothing(self):
        """The wheel review's H1 case: six overlapping CRC-failed candidates, then one valid frame. The
        wheel's reader holds at its work bound before it reaches the frame; on 9306081 myelinate_tract
        then unlinked the file, the valid frame with it. Through the cursor drain the file stays, the
        damaged bytes are preserved beside it and the cursor stands behind the valid frame."""
        data = nested(65536, 6) + frame(7)
        self.tract.write_bytes(data)
        self.assertTrue(self.a.myelinate_tract("mod_b"))
        self.assertTrue(self.tract.exists(), "the tract file was deleted")
        self.assertEqual(self.tract.read_bytes(), data)
        cursor = json.loads(self.tract.with_suffix(".cursor").read_text())
        self.assertEqual((cursor["offset"], cursor["entries"]), (len(data), 1))
        damaged = Path(str(self.tract) + ".damaged")
        self.assertTrue(damaged.exists() and data[:65536] in damaged.read_bytes(),
                        "the damaged region was not preserved")

    # ---- point 6 ----

    def test_drain_single_tract_keeps_the_file_its_reader_did_not_finish(self):
        """_drain_single_tract with the H1 fixture: the reader does not reach the end of the buffer
        (with the wheel branch's reader: held at the work bound). On 9306081 the renamed file was
        unlinked whatever the reader did. Now it is kept, whole, and one ERROR line names it.
        With a reader that does reach the end of this buffer (an older wheel that skips the damage
        without a bound) the file is read whole and removed: then this test does not apply, and says so."""
        data = nested(65536, 6) + frame(7)
        if self._reaches_the_end(data):
            self.skipTest("this wheel's reader reaches the end of the H1 fixture: nothing is held back")
        self.tract.write_bytes(data)
        self.a._drain_single_tract(self.tract, "mod_b")
        kept = list(self.a._module_dir.glob(".draining.*"))
        self.assertEqual(len(kept), 1, "the renamed file was deleted although its reader stopped early")
        self.assertEqual(kept[0].read_bytes(), data)
        self.assertTrue(any("NOTHING deleted" in line and str(kept[0]) in line for line in self.errors.lines),
                        self.errors.lines)

    def test_drain_single_tract_removes_a_file_read_to_its_end(self):
        """Holds on 9306081 too: a tract of whole frames is read to its end and the renamed file removed."""
        self.tract.write_bytes(frame(0) + frame(1))
        got = self.a._drain_single_tract(self.tract, "mod_b")
        self.assertEqual([e.target_id for e in got], ["t:0", "t:1"])
        self.assertEqual(list(self.a._module_dir.glob(".draining.*")), [])
        self.assertFalse(self.tract.exists())

    @staticmethod
    def _reaches_the_end(data: bytes) -> bool:
        reader = ng_tract.TractReader(data)
        for _ in reader:
            pass
        return reader.position() == len(data)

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
