"""#257 (Chris 12/03 19:49): Jev's "is this a password or code?" for the words a memory would keep.

The patterns in secret_guard can't see "the code is tulip"; a Jev check installed per process can. Its
probability is the input and keeping is decided at SAID_YES (the TypeSafe rule). An outage is None and
the patterns alone decide, as before. Every writer goes through memory_secret_kind."""
import json
from types import SimpleNamespace

import pytest

from aerys_v2.services import secret_guard as sg
from aerys_v2.services.secret_guard import SECRET_REFUSAL, memory_secret_kind


@pytest.fixture(autouse=True)
def _clean():
    sg.set_said_check(None)
    yield
    sg.set_said_check(None)


def says(p, seen=None):
    def check(text):
        if seen is not None:
            seen.append(text)
        return p
    return check


def test_off_by_default_the_patterns_alone_decide():
    assert memory_secret_kind("the code is tulip") is None


def test_jev_yes_at_or_above_the_line_is_a_password_or_code():
    sg.set_said_check(says(0.7))
    assert memory_secret_kind("the code is tulip") == sg.SAID_KIND
    sg.set_said_check(says(0.69))
    assert memory_secret_kind("the code is tulip") is None


def test_an_outage_never_refuses():
    sg.set_said_check(says(None))
    assert memory_secret_kind("the code is tulip") is None


def test_one_call_on_the_distinct_texts_and_none_when_the_shape_already_decided():
    seen = []
    sg.set_said_check(says(0.0, seen))
    memory_secret_kind("a", None, "a", "  ", "b", 7)
    assert seen == ["a | b"]
    seen.clear()
    assert memory_secret_kind("card 4111 1111 1111 1111") == "card number" and seen == []


def test_install_needs_the_switch_and_a_key():
    key = SimpleNamespace(get_secret_value=lambda: "k")
    assert sg.install_said_check(SimpleNamespace(memory_secret_jev=False, typesafe_api_key=key)) is False
    assert sg.install_said_check(SimpleNamespace(memory_secret_jev=True, typesafe_api_key=None)) is False
    assert sg._said_check is None


def test_the_jev_client_failure_is_none(monkeypatch):
    class Boom:
        def system_one(self, **kw):
            raise RuntimeError("down")
    assert sg.jev_said_check("k", client=Boom())("the code is tulip") is None


def test_the_jev_answer_is_read_as_a_probability():
    class Ok:
        def __init__(self, v): self.v = v
        def system_one(self, **kw):
            assert kw["questions"]["q"]["type"] == "noul" and kw["state"] == {"fact": "x"}
            return SimpleNamespace(answers={"q": SimpleNamespace(noul=self.v)})
    assert sg.jev_said_check("k", client=Ok(0.93))("x") == 0.93
    assert sg.jev_said_check("k", client=Ok(True))("x") is None
    assert sg.jev_said_check("k", client=Ok(1.5))("x") is None


# --- every writer -------------------------------------------------------------------------------------

def test_tell_refuses_a_said_password():
    from test_discord_commands import FakeConn, PERSON
    from aerys_v2.transports.discord_commands import tell
    sg.set_said_check(says(0.95))
    conn = FakeConn()
    assert tell(conn, PERSON, "the side door code is tulip", lambda t: [0.1], "private") == SECRET_REFUSAL
    assert conn.calls == []


def test_triage_skips_a_said_password():
    from aerys_v2.workers.extraction import triage_memory
    sg.set_said_check(says(0.95))
    class Conn:
        def __init__(self): self.calls = []
        def execute(self, *a, **k): self.calls.append(a); raise AssertionError("no SQL for a refused memory")
    conn = Conn()
    assert triage_memory(conn, person_id="p", key_label="home.door", value_text="tulip",
                         content="home.door: the side door code is tulip", context=None, event_date=None,
                         embedding="[0.1]", source_platform="discord", privacy_level="private",
                         created_at="2026-12-03T23:00:00+00:00") == "skipped"


def test_the_kael_line_skips_a_said_password():
    from test_a2a_memory import writer_with
    sg.set_said_check(says(0.95))
    log = []
    writer_with(log)("kael:checkin", "the storage unit opens with tulip", "got it, I will hold that for you")
    assert log == []
