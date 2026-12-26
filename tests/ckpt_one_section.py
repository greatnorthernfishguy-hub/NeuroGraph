# ---- Changelog ----
# [2026-12-26 04:46] DudeMan CC (Claude Fable 5.2, laptop; the re-form, outside review finding 9) -- incremental_with_flight_folded: an incremental capture is compared ON its currents in flight (folded, never deleted).
# [2026-12-26 04:10] DudeMan CC (Claude Fable 5.2, laptop; the re-form of 12-25/26, part B) -- CREATE
# What: as_before_one_section(bytes): a checkpoint's bytes with the currents in flight read back into the place they
#       were kept before the re-form ("delay_buffer"), for the files that hold "these two minds are the same mind" by
#       comparing checkpoint bytes with the Python dict store's, or with an older commit's.
# Why:  since the re-form a native store's save keeps the currents in flight in ONE section of their own ("in_flight":
#       each current with what it carries) and writes "delay_buffer" empty (self-tuner design page, section 32, part B;
#       law review 19 condition 3). The dict store and every older commit keep them in "delay_buffer". So the two
#       checkpoints of one same mind differ in WHERE that one fact sits, by ruling, and nowhere else. The whole suite
#       of 12-26 showed it: about thirty files of byte comparisons failed on the candidate and passed on live.
# How:  only a checkpoint that HAS "in_flight" is touched. Every entry in it must carry nothing (no cause): a current
#       that carries a cause has no older shape to be compared with, and the helper REFUSES it (AssertionError) rather
#       than drop what it carries. A "delay_buffer" that is not empty beside "in_flight" is refused the same way (the
#       save never writes both). Everything else is re-packed as the engine packs it; a checkpoint without
#       "in_flight" is returned as the very bytes it came in.
# -------------------
import msgpack


def as_before_one_section(raw):
    if b"in_flight" not in raw:
        return raw
    data = msgpack.unpackb(raw, raw=False, strict_map_key=False)
    if not isinstance(data, dict) or "in_flight" not in data:
        return raw
    assert not data.get("delay_buffer"), "a checkpoint holds currents in flight in both sections"
    out = {}
    for key, value in data.items():
        if key == "in_flight":
            continue
        if key == "delay_buffer":
            folded = {}
            for ts, entries in data["in_flight"]:
                for e in entries:
                    assert e[2] == 0 and e[3] is None, "a current in flight carries a cause: it has no older shape"
                folded.setdefault(str(int(ts)), []).extend([e[0], e[1]] for e in entries)
            value = folded
        out[key] = value
    return msgpack.packb(out, use_bin_type=True)


def incremental_with_flight_folded(inc, g):
    """[2026-12-26 04:46, outside review of the re-form, finding 9] An incremental capture `inc` of mind `g`, for a
    comparison between two minds that must SEE the currents in flight: "in_flight" is folded to the older shape
    under "delay_buffer" (never deleted). An incremental that has no "in_flight" (the dict store; an older engine:
    its incremental never held the currents) gets, under the same key, what that mind holds in flight right now,
    so a current the other side's capture left out shows as a difference. Entries that carry a cause are refused,
    as in as_before_one_section. Changes `inc` in place and returns it."""
    assert "delay_buffer" not in inc, "an incremental capture holds a delay_buffer: this helper does not know that shape"
    folded = {}
    if "in_flight" in inc:
        for ts, entries in inc.pop("in_flight"):
            for e in entries:
                assert e[2] == 0 and e[3] is None, "a current in flight carries a cause: it has no older shape"
            folded.setdefault(str(int(ts)), []).extend([str(e[0]), float(e[1])] for e in entries)
    else:
        rows = list(g._delay_buffer.items())
        export = getattr(g.synapses, "delay_export", None)
        if export is not None:
            rows += list(export())
        for ts, entries in rows:
            if entries:
                folded.setdefault(str(int(ts)), []).extend([str(n), float(c)] for n, c in entries)
    inc["delay_buffer"] = {ts: sorted(v) for ts, v in sorted(folded.items())}
    return inc
