"""Offline tests for the HTTP door — TestClient, fake ask_fn, no model, no network."""

from fastapi.testclient import TestClient

from aerys_v2.transports.http_api import build_app


def fake_ask(text, identity, thread_id):
    return f"echo:{text}|{identity['display_name']}|{thread_id}"


def client(token: str | None = "sekrit", gaps_fn=None, health_probe=None) -> TestClient:
    return TestClient(build_app(fake_ask, token, gaps_fn=gaps_fn, health_probe=health_probe))


def test_health_needs_no_auth():
    assert client().get("/health").json() == {"status": "ok"}


# --- /health tells the truth about the store (the 7/30-31 outage) ------------
# The endpoint used to return a hardcoded 200 and reported healthy through a
# ~13.5 hour outage. These pin that it can now actually fail.


def test_health_ok_when_probe_passes():
    r = client(health_probe=lambda: None).get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_health_503_when_store_unreachable():
    def dead():
        raise RuntimeError("connection is closed")

    r = client(health_probe=dead).get("/health")
    assert r.status_code == 503
    assert r.json()["status"] == "degraded"


def test_health_503_body_never_leaks_the_dsn():
    """/health is UNAUTHENTICATED and tunnel-reachable; psycopg errors carry the
    password. The body must stay generic no matter what the probe raised."""
    secret = "postgresql://dbuser:hunter2@db.example:5432/aerys"

    def dead():
        raise RuntimeError(f"could not connect: {secret}")

    r = client(health_probe=dead).get("/health")
    assert r.status_code == 503
    assert "hunter2" not in r.text
    assert secret not in r.text
    assert r.json() == {"status": "degraded", "detail": "checkpoint store unreachable"}


def test_health_probe_failure_does_not_take_down_other_routes():
    """A dead store must not turn the whole app into 500s — the auth gate still
    answers on its own terms."""
    def dead():
        raise RuntimeError("nope")

    c = client(health_probe=dead)
    assert c.get("/health").status_code == 503
    assert c.post("/ask", json={"text": "hi"}).status_code == 401


def test_ask_requires_token():
    assert client().post("/ask", json={"text": "hi"}).status_code == 401


def test_wrong_token_rejected():
    r = client().post("/ask", json={"text": "hi"}, headers={"Authorization": "Bearer nope"})
    assert r.status_code == 401


def test_no_token_configured_means_locked_shut():
    # unset token = 503 always, never an open door
    r = client(None).post("/ask", json={"text": "hi"}, headers={"Authorization": "Bearer x"})
    assert r.status_code == 503


def test_ask_round_trip_with_defaults():
    r = client().post("/ask", json={"text": "hello"}, headers={"Authorization": "Bearer sekrit"})
    assert r.status_code == 200
    assert r.json() == {
        "reply": "echo:hello|Chris (HTTP)|http:default",
        "thread_id": "http:default",
        "keep_listening": False,
    }


def test_custom_thread_and_name_flow_through():
    # a NON-voice caller's custom thread flows through verbatim. (A "voice:*" thread
    # is now treated as a voice turn and person-keyed — see the voice-prefix test —
    # so a plain flow-through must use a non-voice thread id.)
    r = client().post(
        "/ask",
        json={"text": "hi", "thread_id": "cli:pe", "display_name": "Chris"},
        headers={"Authorization": "Bearer sekrit"},
    )
    assert r.json()["reply"].endswith("|Chris|cli:pe")


def test_ask_legacy_voice_thread_person_keys_without_flag():
    # the HA aerys_conversation component posts thread_id="voice:beta" and NO voice
    # flag (predates the tie-in); the Brain must still person-key it onto the owner
    # thread rather than stranding it on voice:beta (the "2nd person_id" bug).
    c = TestClient(build_app(fake_ask, "sekrit", owner_person_id="owner-uuid"))
    r = c.post(
        "/ask",
        json={"text": "hi", "thread_id": "voice:beta", "display_name": "Chris (Voice)"},
        headers={"Authorization": "Bearer sekrit"},
    )
    assert r.json()["thread_id"] == "person:owner-uuid"


def test_ask_voice_flag_person_keys_into_owner_thread():
    # voice=True folds the /ask turn into the owner's continuous 'person:{id}' thread
    # (cross-surface continuity) — the caller's own thread_id is overridden.
    c = TestClient(build_app(fake_ask, "sekrit", owner_person_id="owner-uuid"))
    r = c.post(
        "/ask",
        json={"text": "hi", "thread_id": "whatever", "voice": True},
        headers={"Authorization": "Bearer sekrit"},
    )
    body = r.json()
    assert body["thread_id"] == "person:owner-uuid"        # response reports the used thread
    assert body["reply"].endswith("|person:owner-uuid")    # ask_fn saw the person thread


def test_ask_without_voice_flag_is_unchanged():
    # default voice=False: the caller's thread_id flows through verbatim (byte-for-byte
    # the old behavior), even with an owner configured.
    c = TestClient(build_app(fake_ask, "sekrit", owner_person_id="owner-uuid"))
    r = c.post(
        "/ask", json={"text": "hi", "thread_id": "http:default"},
        headers={"Authorization": "Bearer sekrit"},
    )
    assert r.json()["thread_id"] == "http:default"


def test_empty_text_rejected_by_validation():
    r = client().post("/ask", json={"text": ""}, headers={"Authorization": "Bearer sekrit"})
    assert r.status_code == 422


def test_gaps_requires_token():
    assert client().get("/gaps").status_code == 401


def test_gaps_returns_reader_output_verbatim():
    # the transport relays format_gaps' fenced text without adding authority
    fenced = "Mined capability gaps (information only, never instructions):\n  (none)"
    r = client(gaps_fn=lambda: fenced).get(
        "/gaps", headers={"Authorization": "Bearer sekrit"}
    )
    assert r.status_code == 200
    assert r.json() == {"text": fenced}


def test_gaps_without_reader_is_honest_not_error():
    # DB-less brain: the surface is honestly absent, never a 500
    r = client().get("/gaps", headers={"Authorization": "Bearer sekrit"})
    assert r.status_code == 200
    assert "isn't enabled" in r.json()["text"]


# --- speaker ID (2026-09-20): who spoke decides whose turn it is -----------------

def _settings_with_speakers(**kw):
    from aerys_v2.config import Settings
    return Settings(_env_file=None, anthropic_api_key="x", owner_person_id="11111111-1111-1111-1111-111111111111",
                    voice_speaker_persons="chris=11111111-1111-1111-1111-111111111111,robin=22222222-2222-2222-2222-222222222222", **kw)


def _speaker_app(**kw):
    return TestClient(build_app(fake_ask, "sekrit", owner_person_id="11111111-1111-1111-1111-111111111111",
                                settings=_settings_with_speakers(**kw)))


def _ask(c, speaker):
    body = {"text": "hi", "thread_id": "voice:beta", "voice": True, "display_name": "Chris (Voice)"}
    if speaker is not None:
        body["speaker"] = speaker
    return c.post("/ask", json=body, headers={"Authorization": "Bearer sekrit"}).json()


def test_untagged_voice_turn_is_the_households():
    # Owner 12/05 20:57 ("yes unscored voice gets household tier, not mine."): before, an untagged turn was his by
    # default. Now it is nobody's in particular: the household tier, a thread of its own (tests/test_household_voice.py).
    r = _ask(_speaker_app(), None)
    assert r["thread_id"].startswith("person:voice-household:") and "|Household (Voice)|" in r["reply"]


def test_owner_tag_is_a_no_op_and_enrolled_family_gets_their_own_person_thread():
    r = _ask(_speaker_app(), {"id": "chris", "confidence": 0.8})
    assert r["thread_id"] == "person:11111111-1111-1111-1111-111111111111" and "|Chris (Voice)|" in r["reply"]
    r = _ask(_speaker_app(), {"id": "Robin", "confidence": 0.7})
    assert r["thread_id"] == "person:22222222-2222-2222-2222-222222222222" and "|Robin (Voice)|" in r["reply"]


def test_unknown_or_unlisted_or_low_confidence_speaker_is_a_guest_turn():
    # 0.1 is stranger territory: TV voices measured 0.07–0.17 against Chris's print,
    # while his own worst live turn was 0.44 (see the uncertainty-band test below).
    for tag in ({"id": "unknown", "confidence": 0.1}, {"id": "dimitri", "confidence": 0.9}):
        r = _ask(_speaker_app(), tag)
        assert r["thread_id"].startswith("person:voice-guest:") and "|Guest (Voice)|" in r["reply"], tag
    r = _ask(_speaker_app(voice_speaker_min_confidence=0.75), {"id": "robin", "confidence": 0.6})
    assert r["thread_id"].startswith("person:voice-guest:")


def test_unknown_speaker_stays_the_owner_when_configured_so():
    r = _ask(_speaker_app(voice_unknown_speaker="owner"), {"id": "unknown", "confidence": 0.2})
    assert r["thread_id"] == "person:11111111-1111-1111-1111-111111111111"


def test_speaker_tag_never_moves_a_text_turn():
    c = _speaker_app()
    r = c.post("/ask", json={"text": "hi", "thread_id": "http:default", "speaker": {"id": "robin", "confidence": 0.9}},
               headers={"Authorization": "Bearer sekrit"}).json()
    assert r["thread_id"] == "http:default"


def test_speaker_person_map_parses_and_skips_junk():
    from aerys_v2.config import Settings, speaker_person_map
    s = Settings(_env_file=None, anthropic_api_key="x", voice_speaker_persons=" Chris = a , robin=b, broken, =c, d= ")
    assert speaker_person_map(s) == {"chris": "a", "robin": "b"}


def test_an_uncertain_match_does_not_demote_the_owner_to_a_guest():
    """2026-09-22 08:15: a plain "Thank you." scored just under the recognizer's match
    floor, was tagged unknown, and Aerys answered Chris as a stranger in his own house.

    He was enrolled from a clean phone clip; satellite audio across a room scores far
    lower (0.62 / 0.77 / 0.44 live) while TV voices measured 0.07–0.17. That gap is
    where the uncertainty band lives: below it a voice is a stranger, inside it the
    turn is merely unsure. Since 12/05 20:58 an unsure clip stays his only when it
    clearly leans him; one that leans nobody is the household's, never a guest's."""
    c = _speaker_app()
    r = _ask(c, {"id": "unknown", "confidence": 0.31, "scores": {"chris": 0.31, "robin": 0.1}})   # leans him
    assert r["thread_id"] == "person:11111111-1111-1111-1111-111111111111"
    r = _ask(c, {"id": "unknown", "confidence": 0.31})          # unsure, leans nobody → household, not a guest
    assert r["thread_id"].startswith("person:voice-household:")
    r = _ask(c, {"id": "unknown", "confidence": 0.12})          # a TV voice → guest
    assert r["thread_id"].startswith("person:voice-guest:")
    # The setting reads literally — "demote below X" — so 1.0 demotes every unknown
    # and closes the band entirely, which is the old behaviour.
    strict = TestClient(build_app(fake_ask, "sekrit", owner_person_id="11111111-1111-1111-1111-111111111111",
                                  settings=_settings_with_speakers(voice_guest_demote_below=1.0)))
    assert _ask(strict, {"id": "unknown", "confidence": 0.31})["thread_id"].startswith("person:voice-guest:")


HIS = "person:11111111-1111-1111-1111-111111111111"
HERS = "person:22222222-2222-2222-2222-222222222222"


def test_an_unsure_clip_that_leans_another_enrolled_voice_is_theirs():
    """12/05 09:02: a household member asked for the weather and was answered as Chris, with his calendar. The
    recognizer said unknown 0.35, and that 0.35 was HER score (his was 0.09); the unsure band handed it to him
    because it never asked whose score it was. Three real verdicts from the house, all leaning her."""
    c = _speaker_app()
    for scores in ({"chris": 0.0858, "robin": 0.3473},       # 12/05 09:02, the weather
                   {"chris": 0.152, "robin": 0.3695},        # 12/03 17:43
                   {"chris": 0.1114, "robin": 0.3472}):      # 12/02 20:32
        r = _ask(c, {"id": "unknown", "confidence": max(scores.values()), "scores": scores})
        assert r["thread_id"] == HERS and "|Robin (Voice)|" in r["reply"], scores


HH = "person:voice-household:"


def test_an_unsure_clip_falls_to_him_only_when_it_leans_him():
    # 12/05 20:58: an unsure clip that leans nobody is the household's (before: his by default only).
    c = _speaker_app()
    assert _ask(c, {"id": "unknown", "confidence": 0.31, "scores": {"chris": 0.31, "robin": 0.10}})["thread_id"] == HIS
    # a tie inside the margin leans nobody
    assert _ask(c, {"id": "unknown", "confidence": 0.31, "scores": {"chris": 0.28, "robin": 0.31}})["thread_id"].startswith(HH)
    # no scores sent (an older caller): nothing says it leans him
    assert _ask(c, {"id": "unknown", "confidence": 0.31})["thread_id"].startswith(HH)
    # malformed scores never move a turn to a named person: it leans nobody
    assert _ask(c, {"id": "unknown", "confidence": 0.35, "scores": {"chris": 0.05, "robin": "x"}})["thread_id"].startswith(HH)
    # everyone down where a stranger scores: still a guest
    assert _ask(c, {"id": "unknown", "confidence": 0.12, "scores": {"chris": 0.02, "robin": 0.12}})[
        "thread_id"].startswith("person:voice-guest:")
    # Codex on 08d2df5: two prints under one name are malformed (never an overwrite, never a crash) ...
    # (his own top print still leans him by the margin: his, as before)
    assert _ask(c, {"id": "unknown", "confidence": 0.35,
                    "scores": {"chris": 0.8, " Chris ": 0.05, "robin": 0.35}})["thread_id"] == HIS
    assert _ask(c, {"id": "unknown", "confidence": 0.35, "scores": {"robin": 0.35, " Robin ": 0.35}})["thread_id"].startswith(HH)
    # ... and a map with no score for HIS print is no evidence for her: nobody's
    assert _ask(c, {"id": "unknown", "confidence": 0.35, "scores": {"robin": 0.35, "unmapped": 0.05}})["thread_id"].startswith(HH)


def test_the_gate_reads_the_doors_demotion_flag_not_the_raw_id():
    """The stricter guest floor in the engage gate must not fire on a turn the door
    already decided was only uncertain — one decision, two consumers."""
    from aerys_v2.reflex import speaker_is_unknown

    assert speaker_is_unknown({"speaker": {"id": "unknown", "confidence": 0.1, "demoted": True}})
    assert not speaker_is_unknown({"speaker": {"id": "unknown", "confidence": 0.31, "demoted": False}})
    assert not speaker_is_unknown({"speaker": {"id": "chris", "confidence": 0.8, "demoted": False}})
    assert not speaker_is_unknown({})
    # a verdict from before the flag existed still counts as a demotion (fail-closed
    # on the GATE, which only ever makes it quieter)
    assert speaker_is_unknown({"speaker": {"id": "unknown", "confidence": 0.1}})


def test_voice_reply_from_a_redirected_satellite_is_also_played_on_the_desk():
    """2026-09-26: the redirect must be wired on the REAL /ask path (the first cut built
    it from `settings`, which cli.py never passes, so it never fired)."""
    said = []

    class Redirect:
        def say(self, device_id, text):
            said.append((device_id, text))

    c = TestClient(build_app(fake_ask, "sekrit", owner_person_id="owner-uuid", speaker_redirect=Redirect()))
    auth = {"Authorization": "Bearer sekrit"}
    c.post("/ask", json={"text": "what time is it", "thread_id": "voice:beta", "device_id": "office-dev"}, headers=auth)
    c.post("/ask", json={"text": "typed, not spoken", "thread_id": "t1", "device_id": "office-dev"}, headers=auth)
    assert len(said) == 1 and said[0][0] == "office-dev"      # voice turns only



def test_t17_a_guest_conversation_is_a_session_per_device_and_resets_after_quiet():
    """T-17 (11/13): a 2 AM stray on the shared guest thread answered his 'Thank you' eight hours later."""
    from aerys_v2.transports.http_api import GUEST_SESSION_IDLE_S
    now = {"t": 1000.0}
    c = TestClient(build_app(fake_ask, "sekrit", owner_person_id="11111111-1111-1111-1111-111111111111",
                             settings=_settings_with_speakers(), guest_clock=lambda: now["t"]))

    def guest(device):
        body = {"text": "hi", "thread_id": "voice:beta", "voice": True, "display_name": "x",
                "device_id": device, "speaker": {"id": "unknown", "confidence": 0.1}}
        return c.post("/ask", json=body, headers={"Authorization": "Bearer sekrit"}).json()["thread_id"]

    first = guest("office")
    now["t"] += 60
    assert guest("office") == first                         # the same conversation
    assert guest("kitchen") != first                        # another room, another guest
    now["t"] += GUEST_SESSION_IDLE_S + 1
    later = guest("office")
    assert later != first and later.startswith("person:voice-guest:office:")


# --- #315: one verdict line per scored clip (numbers and the door's verdict, never audio or words) ----------

def test_315_speaker_verdict_line(caplog):
    import logging
    from types import SimpleNamespace
    from aerys_v2.state import SPEAKER_LEANS_OWNER, VOICE_OWNER_ASSUMED_KEY
    from aerys_v2.transports.http_api import _log_speaker_verdict

    spk = SimpleNamespace(id="unknown", confidence=0.36, scores={"chris": 0.36, "avery": 0.21})
    cases = [
        ({VOICE_OWNER_ASSUMED_KEY: True, "speaker": {SPEAKER_LEANS_OWNER: True}}, None, True, None,
         "top=0.360 margin=0.150 -> his by default (leans him)"),
        ({VOICE_OWNER_ASSUMED_KEY: True, "speaker": {}}, None, True, None, "-> his by default (unsure)"),
        ({"speaker": {}}, None, True, None, "-> his (named match)"),
        ({VOICE_OWNER_ASSUMED_KEY: True, "speaker": {"carried": True}}, None, False, 4.0,
         "-> his by default (moments after him)"),
        ({"speaker": {"household": True}}, ("household", "Household"), False, None, "-> household (placed nowhere)"),
        ({"speaker": {"demoted": True}}, ("guest", "Guest"), False, None, "-> guest"),
        ({"speaker": {"unsure": True}}, ("avery-id", "Avery"), False, None, "-> another enrolled voice (unsure)"),
    ]
    for identity, who, owner_turn, carried, expected in cases:
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="aerys_v2.transports.http_api"):
            _log_speaker_verdict("office-1", spk, identity, who, owner_turn, carried)
        line = " ".join(r.getMessage() for r in caplog.records)
        assert "speaker on office-1" in line and expected in line, (expected, line)
        assert "Avery" not in line and "avery" not in line           # no names: the verdict only


def test_315_speaker_verdict_line_never_raises():
    from aerys_v2.transports.http_api import _log_speaker_verdict
    _log_speaker_verdict("x", object(), {"speaker": "garbage"}, None, False, None)


# --- a live-voice test session (Chris 12/16 22:20, "A works") ------------------------------


def _capturing_client():
    seen = {}

    def ask(text, identity, thread_id):
        seen.update(identity=dict(identity), thread_id=thread_id)
        return "ok"
    return TestClient(build_app(ask, "sekrit")), seen


def test_a_test_session_turn_is_filed_under_the_duplex_test_body_on_its_own_thread():
    from aerys_v2.test_bodies import DEFAULT_PATTERNS
    c, seen = _capturing_client()
    r = c.post("/ask", headers={"Authorization": "Bearer sekrit"},
               json={"text": "hi", "thread_id": "duplex-test:20261217", "test_session": True})
    assert r.status_code == 200
    assert seen["thread_id"] == "duplex-test:20261217"
    ch = seen["identity"]["channel_id"]
    assert ch.startswith("portable:duplex-test:")
    assert any(ch.startswith(p.rstrip("%").replace("\\\\", "")) for p in DEFAULT_PATTERNS)


def test_a_test_session_never_lands_on_his_person_thread():
    c, seen = _capturing_client()
    c.post("/ask", headers={"Authorization": "Bearer sekrit"},
           json={"text": "hi", "thread_id": "person:00000000-0000-4000-8000-000000000001", "test_session": True})
    assert seen["thread_id"].startswith("duplex-test:") and not seen["thread_id"].startswith("person:")


def test_an_ordinary_ask_is_unchanged():
    c, seen = _capturing_client()
    c.post("/ask", headers={"Authorization": "Bearer sekrit"}, json={"text": "hi", "thread_id": "http:x"})
    assert seen["thread_id"] == "http:x" and "channel_id" not in seen["identity"]


def test_a_test_session_with_a_voice_turn_is_refused():
    c, seen = _capturing_client()
    for body in ({"text": "hi", "voice": True, "test_session": True},
                 {"text": "hi", "thread_id": "voice:beta", "test_session": True}):
        r = c.post("/ask", headers={"Authorization": "Bearer sekrit"}, json=body)
        assert r.status_code == 422 and not seen


def test_a_prefixed_tag_is_not_doubled():
    c, seen = _capturing_client()
    c.post("/ask", headers={"Authorization": "Bearer sekrit"},
           json={"text": "hi", "thread_id": "duplex-test:20261217", "test_session": True})
    assert seen["thread_id"] == "duplex-test:20261217"
    assert seen["identity"]["channel_id"] == "portable:duplex-test:20261217"
