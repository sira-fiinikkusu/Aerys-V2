"""What the read-through of 12/24 found at the Discord and Telegram doors."""
import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from aerys_v2.transports import discord_gateway as dg, telegram_gateway as tg
from aerys_v2.transports.resolver import db_resolver

ME = SimpleNamespace(id=1, name="Aerys - Something", display_name="Aerys", bot=True)
SAM = SimpleNamespace(id=2, name="sam", display_name="Sam", bot=False)
T0 = datetime(2026, 12, 24, 7, 0, tzinfo=timezone.utc)


class Room:
    def __init__(self, id_, fail=0, landed=False):
        self.id, self.said, self.fail, self.landed, self.past, self.name = id_, [], fail, landed, [], "general"
        self.nonces = set()

    async def send(self, text, nonce=None):
        if nonce is not None and nonce in self.nonces:
            return                          # Discord's enforce_nonce: the same message, not a second one
        if self.fail:
            self.fail -= 1
            if self.landed:
                self.nonces.add(nonce)
                self.said.append(text)
                self.past.insert(0, msg(self, text, ME, 900 + len(self.said)))
            raise OSError("dns")
        self.said.append(text)
        self.past.insert(0, msg(self, text, ME, 900 + len(self.said)))

    def history(self, limit=50, **kw):
        async def walk():
            for m in list(self.past)[:limit]:
                yield m
        return walk()

    def typing(self):
        class Typing:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False
        return Typing()


def msg(room, text="", author=SAM, id_=10, **kw):
    base = dict(id=id_, content=text, author=author, channel=room, guild=None, mentions=[], role_mentions=[], attachments=[], stickers=[],
                reference=None, message_snapshots=[], created_at=T0)
    return SimpleNamespace(**{**base, **kw})


def client(room, asked, **kw):
    c = dg.AerysDiscordClient.__new__(dg.AerysDiscordClient)
    c.__dict__.update(_ask=lambda text, identity, thread: asked.append(text) or "Here you go.", _resolve=lambda e: {"user_id": "p1"},
                      _resolving=asyncio.Lock(), _guild_id=None, _channel_ids=frozenset(), _open_ids=frozenset(), _sealed_ids=frozenset(),
                      _sealed_dms={}, _known_dm_ids=lambda: [2], _undelivered=None, _answered=None, _taken=set(), _catching_up=asyncio.Lock())
    c.__dict__.update(kw)
    c._connection = SimpleNamespace(user=ME, get_user=lambda i: SimpleNamespace(dm_channel=room))
    return c


def run(coro_of, monkeypatch=None):
    async def go():
        return await coro_of(asyncio.get_running_loop())
    return asyncio.run(go())


def test_a_dm_written_while_she_restarted_is_answered_once():
    room, asked = Room(5), []
    room.past = [msg(room, "still there?", id_=12), msg(room, "did you send it?", id_=11), msg(room, "All good.", ME, 10), msg(room, "old one", id_=9)]

    async def go(loop):
        c = client(room, asked)
        c.loop = loop
        first = await c.catch_up()
        await c.on_message(msg(room, "still there?", id_=12))        # the live copy of the same message
        return first, await c.catch_up()
    first, again = run(go)
    assert first == 2 and again == 0
    assert [a.splitlines()[-1] for a in asked] == ["did you send it?", "still there?"] and "check whether I already did it" in asked[0]


def test_a_brief_posted_while_the_door_was_closed_never_hides_his_message():
    """12/24 review: her brief and cards go to the same DM while the door is closed, and stood for "I answered that"."""
    room, asked, looked = Room(5), [], []
    room.past = [msg(room, "Good morning! Here is your day.", ME, 13), msg(room, "remind me tomorrow at 9", id_=12),
                 msg(room, "All good.", ME, 11), msg(room, "all set?", id_=10)]

    def answered(person, words, at):
        looked.append((person, words, at))
        return "all set?" in words

    async def go(loop):
        c = client(room, asked, _answered=answered)
        c.loop = loop
        return await c.catch_up()
    assert run(go) == 1 and len(asked) == 1 and asked[0].endswith("\nremind me tomorrow at 9")
    assert "came Thursday Dec 24 at 02:00" in asked[0] and "counts from then" in asked[0]
    assert ("p1", ["all set?", "all set?"], T0) in looked

    async def down(loop):
        c = client(room, asked, _answered=lambda *a: 1 / 0)
        c.loop = loop
        return await c.catch_up()
    assert run(down) == 0, "a record that can't be read: as before, by what stands after it"


def test_a_late_message_is_a_turn_said_when_it_was_written():
    from aerys_v2.services import said_when
    room, seen = Room(5), []
    room.past = [msg(room, "remind me tomorrow at 9")]

    def ask(text, identity, thread):
        said_when.turn_begins()
        seen.append(said_when.TURN_SAID_AT.get())
        return "ok"

    async def go(loop):
        c = client(room, [], _ask=ask)
        c.loop = loop
        await c.catch_up()
        await c.on_message(msg(room, "hi", id_=99))
    run(go)
    assert seen[0] == "2026-12-24T07:00:00+00:00" and seen[1] != seen[0]


def test_the_same_words_twice_are_both_sent(monkeypatch):
    """12/24 review: an earlier "Done." in the room counted as the arrival of a "Done." that failed."""
    monkeypatch.setattr(dg, "DISCORD_SEND_RETRY_WAIT_MS", 0)
    room = Room(5)

    async def go(loop):
        c = client(room, [])
        c.loop = loop
        await c.on_message(msg(room, "hi"))
        room.fail = 1
        await c.on_message(msg(room, "again", id_=11))
    run(go)
    assert room.said == ["Here you go."] * 2


def test_telegram_sends_again_only_what_surely_never_left(monkeypatch):
    from aiogram.exceptions import TelegramNetworkError

    async def no_wait(_s):
        pass
    monkeypatch.setattr(tg.asyncio, "sleep", no_wait)
    for why, want in (("Request timeout error", 1), ("ServerDisconnectedError: gone", 1),
                      ("ClientConnectorError: Cannot connect", 3), ("ClientConnectorDNSError: no dns", 3)):
        tries = []

        async def answer(text):
            tries.append(text)
            raise TelegramNetworkError(method=None, message=why)
        c = tg.AerysTelegramClient.__new__(tg.AerysTelegramClient)
        assert asyncio.run(c._send(SimpleNamespace(answer=answer), "hello")) is (want == 1) and len(tries) == want, why


def test_a_reply_survives_a_hiccup_and_is_never_said_twice(monkeypatch):
    monkeypatch.setattr(dg, "DISCORD_SEND_RETRY_WAIT_MS", 0)
    for room, want in ((Room(5, fail=2), 1), (Room(5, fail=1, landed=True), 1)):
        async def go(loop):
            c = client(room, [])
            c.loop = loop
            await c.on_message(msg(room, "hi"))
        run(go)
        assert room.said == ["Here you go."] * want


def test_a_reply_that_never_goes_out_is_brought_another_way(monkeypatch):
    monkeypatch.setattr(dg, "DISCORD_SEND_RETRY_WAIT_MS", 0)
    room, kept = Room(5, fail=99), []

    async def go(loop):
        c = client(room, [], _undelivered=lambda who, words: kept.append((who["user_id"], words)) or True)
        c.loop = loop
        await c.on_message(msg(room, "hi"))
    run(go)
    assert kept == [("p1", "Here you go.")]


def test_a_telegram_reply_that_never_goes_out_is_brought_another_way_too(monkeypatch):
    """Stitch Loop 12/29: it was only logged there. What did arrive isn't brought again, and a group's never goes to his desk."""
    from contextlib import AsyncExitStack

    monkeypatch.setattr(tg.ChatActionSender, "typing", lambda **kw: AsyncExitStack())
    monkeypatch.setattr(tg, "TELEGRAM_MESSAGE_LIMIT", 12)
    for kind, want in (("private", [("p1", "second part")]), ("group", [])):
        said, kept = [], []

        async def answer(text):
            if said:
                raise RuntimeError("bot was blocked")
            said.append(text)
        c = tg.AerysTelegramClient(ask_fn=lambda *a: "first part\nsecond part", resolve_fn=lambda e: {"user_id": "p1"},
                                   allowed_chat_ids=frozenset({5}), bot_username="her",
                                   undelivered=lambda who, words: kept.append((who["user_id"], words)) or True)
        m = SimpleNamespace(from_user=SimpleNamespace(id=2, is_bot=False, full_name="Sam", username="sam"), text="@her hi", caption=None,
                            chat=SimpleNamespace(id=5, type=kind, title=None), answer=answer, photo=None, media_group_id=None,
                            reply_to_message=None, message_id=1, date=T0)
        asyncio.run(c._on_message(m, SimpleNamespace(id=1)))
        assert said == ["first part"] and kept == want


def test_forwards_replies_and_stickers_reach_her():
    room = Room(5)
    fwd = msg(room, message_snapshots=[SimpleNamespace(content="Dinner is at 7", attachments=[SimpleNamespace(url="https://x/y.png")])])
    out = dg.normalize(fwd, self_id=1).text
    assert "somebody else's words" in out and "Dinner is at 7" in out and "https://x/y.png" in out
    hers = msg(room, "Shall I order it?", ME, 3)
    out = dg.normalize(msg(room, "yes, do that one", reference=SimpleNamespace(resolved=hers, cached_message=None)), self_id=1).text
    assert out == '[replying to your own message: "Shall I order it?"]\nyes, do that one'
    assert "a sticker: wave" in dg.normalize(msg(room, stickers=[SimpleNamespace(name="wave")]), self_id=1).text
    assert dg.normalize(msg(room, "plain"), self_id=1).text == "plain"


def test_her_role_counts_as_her_name():
    room = Room(5)
    role = SimpleNamespace(id=77, tags=SimpleNamespace(bot_id=1))
    m = msg(room, "<@&77> are you there", role_mentions=[role], guild=SimpleNamespace(id=1))
    assert dg.names_her(m, me=ME) and dg.normalize(m, self_id=1).text == "are you there"
    assert not dg.names_her(msg(room, "x", role_mentions=[SimpleNamespace(id=8, tags=None)]), me=ME)


def tmsg(**kw):
    base = dict(chat=SimpleNamespace(type="private", id=9), text=None, caption=None, photo=None, reply_to_message=None,
                from_user=SimpleNamespace(id=3, full_name="Sam", username="sam", is_bot=False))
    return SimpleNamespace(**{**base, **kw})


def test_telegram_names_what_it_cant_open():
    assert "a voice note" in tg.normalize(tmsg(voice=SimpleNamespace(file_id="x")), bot_username="b").text
    out = tg.normalize(tmsg(caption="look", document=SimpleNamespace(file_name="quote.pdf")), bot_username="b").text
    assert out.startswith("look") and "called quote.pdf" in out
    was = tmsg(text="Shall I?", from_user=SimpleNamespace(id=1, full_name="Aerys", is_bot=True))
    assert tg.normalize(tmsg(text="yes", reply_to_message=was), bot_username="b").text == '[replying to your own message: "Shall I?"]\nyes'
    assert tg.normalize(tmsg(text="hey"), bot_username="b").text == "hey"


def test_a_stall_in_the_people_database_keeps_him_himself():
    state = {"up": True}

    class Conn:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False
    import aerys_v2.transports.resolver as r

    def connect(url):
        if not state["up"]:
            raise OSError("away")
        return Conn()
    seen = []

    def fake_identity(conn, platform, account):
        return ("row", account) if account == "2" else None
    event = SimpleNamespace(platform="discord", platform_user_id="2")
    stranger = SimpleNamespace(platform="discord", platform_user_id="3")
    old = r.resolve_identity, r.identity_from_lookup
    r.resolve_identity, r.identity_from_lookup = fake_identity, lambda row, e: seen.append(row) or {"user_id": row}
    try:
        resolve = db_resolver("x", connect=connect)
        resolve(event), resolve(stranger)
        state["up"] = False
        resolve(event), resolve(stranger)
    finally:
        r.resolve_identity, r.identity_from_lookup = old
    assert seen == [("row", "2"), None, ("row", "2"), None]


def test_only_recent_messages_are_looked_at():
    assert timedelta(hours=1) < dg.CATCH_UP <= timedelta(hours=24)
