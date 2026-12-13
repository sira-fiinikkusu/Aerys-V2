"""#147: the Home Assistant side's reader of the Brain's streamed reply (no Home Assistant needed)."""

import importlib.util
import json
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "aerys_ha_stream", Path(__file__).resolve().parents[1] / "ha_custom_components" / "aerys_conversation" / "stream.py")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
StreamedReply = _mod.StreamedReply


def line(**kw) -> bytes:
    return (json.dumps(kw) + "\n").encode()


def test_pieces_are_spoken_in_order_and_the_end_line_repeats_nothing():
    got = StreamedReply()
    assert got.feed(line(say="Hello there. ")) == "Hello there. "
    assert got.feed(line(say="Rain later?")) == "Rain later?"
    end = line(end=True, reply="Hello there. Rain later?", thread_id="t", keep_listening=True, streamed=True)
    assert got.feed(end) is None, "a streamed reply is never spoken twice"
    assert got.said == "Hello there. Rain later?" and got.ended and got.keep_listening and not got.failed


def test_a_turn_that_did_not_stream_is_spoken_whole_once():
    got = StreamedReply()
    assert got.feed(line(end=True, reply="All at once.", thread_id="t", keep_listening=False, streamed=False)) == "All at once."
    assert got.said == "All at once." and got.ended and not got.keep_listening
    assert got.feed(line(say="more")) is None, "nothing after the end line is spoken"


def test_an_empty_reply_is_silence_and_junk_lines_are_never_spoken():
    got = StreamedReply()
    for junk in (b"", b"\n", b"not json\n", b"[1, 2]\n", b'{"say": 5}\n', b'{"say": ""}\n', b"\xff\xfe\n", b'{"other": "x"}\n'):
        assert got.feed(junk) is None
    assert got.feed(line(end=True, reply="", thread_id="t", keep_listening=False, streamed=False)) is None
    assert got.said == "" and got.ended


def test_a_failure_after_words_keeps_what_was_said_and_never_opens_the_mic():
    got = StreamedReply()
    got.feed(line(say="Half of it. "))
    assert got.feed(line(end=True, error="RuntimeError", reply="", thread_id="", keep_listening=False, streamed=True)) is None
    assert got.said == "Half of it. " and got.failed and not got.keep_listening
