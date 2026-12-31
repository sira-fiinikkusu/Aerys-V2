"""Telegram gateway transport — the aiogram v3 mirror of discord_gateway (1c spike, cont'd).

n8n mapping: replaces workflow 02-02 Telegram Adapter (K1jR1tpKZTOiid8N). That
adapter was a webhook wired straight into the (retiring) n8n Core Agent; this
gateway session absorbs it the same way discord_gateway absorbed BOTH Discord
adapters — normalize → resolve → ask() → chunked reply, no n8n in the loop.

Design split for testability (identical shape to discord_gateway.py):
  - `should_handle()` and `normalize()` are PURE —
    every gating decision and field mapping is unit-tested offline with
    SimpleNamespace fakes (see tests/test_telegram_transport.py).
  - `AerysTelegramClient` is the thin I/O shell around them; it is exercised
    live, not in CI. Built tonight with no bot token in hand — nothing here is
    wired into cli.py or activated; it awaits BotFather.

NOTE: NormalizedEvent is imported from discord_gateway rather than redefined —
both platforms produce the identical transport-neutral shape. A future refactor
may hoist NormalizedEvent (and this per-platform thread_key's shared
DM-follows-person / room-follows-channel rationale) into a shared base module
once a third transport needs the same contract.
"""

import asyncio
import io
import logging
import re

from aiogram import Bot, Dispatcher
from aiogram.exceptions import TelegramNetworkError, TelegramRetryAfter
from aiogram.types import Message
from aiogram.utils.chat_action import ChatActionSender

from aerys_v2.channels.own_words import forwarded, has_forward, quote_line
from aerys_v2.channels.splitter import split_message
from aerys_v2.images import MAX_BYTES, PHOTO_MARKER, media_type_of, with_turn_images
from aerys_v2.state import Identity
from aerys_v2.transports.discord_gateway import (
    EMPTY_PING,
    NormalizedEvent,
    keep_unsent,
    person_thread_key,
)

log = logging.getLogger(__name__)

# Telegram's hard per-message limit — NOT Discord's 2000 (splitter.DISCORD_LIMIT).
TELEGRAM_MESSAGE_LIMIT = 4096
#: Photos sent together arrive as separate messages with one media_group_id: the album is whole when none has come for this long.
ALBUM_WAIT_S = 1.0

_LINK = re.compile(r"/link(?:@\w+)?(?:\s+(\S+))?\s*", re.I)


def link_command(text: str | None) -> str | None:
    """The code in a "/link CODE" message, "" for a bare "/link", None for anything else (12/24: Discord's /link told people
    to send this here, and it reached her as talk)."""
    m = _LINK.fullmatch((text or "").strip())
    return None if m is None else (m.group(1) or "")


def should_handle(
    *,
    is_bot: bool,
    is_dm: bool,
    chat_id: int,
    allowed_chat_ids: frozenset[int],
    mentions_me: bool,
) -> bool:
    """Every drop/accept rule in one pure function.

    Mirrors discord's drop_reason FAIL-CLOSED group posture: bots never get to
    summon Aerys (the same rule that keeps Kael and Aerys from looping each
    other), DMs always in, and a group is served only when its chat_id is in an
    EXPLICIT allowlist AND the message mentions her. An empty allowed_chat_ids
    means "serve NO groups" — the direct analogue of discord requiring
    DISCORD_GUILD_ID before any guild is served (discord_gateway.drop_reason:
    `allowed_guild_id is None → return False`). Telegram has no separate
    guild-id gate, so the chat-id allowlist IS that primary gate; leaving it
    empty must DENY every group, not open every group the bot is @mentioned in
    (otherwise anyone who knows the @username could add the bot to any group and
    burn the owner's model budget). Telegram has no self-message problem the way
    Discord does (long-polling never redelivers the bot's own sends), so there's
    no author_is_self check here.
    """
    if is_bot:
        return False
    if is_dm:
        return True
    if not allowed_chat_ids or chat_id not in allowed_chat_ids:
        return False
    return mentions_me


def _unread(message: object) -> list[str]:
    """What came with the message that this door can't open: named, so she can say so (12/24: a voice note alone reached her
    as "no message")."""
    out = []
    for kind, words in (("voice", "a voice note"), ("audio", "an audio file"), ("video", "a video"), ("video_note", "a video note"),
                        ("animation", "a GIF"), ("document", "a file"), ("sticker", "a sticker"), ("location", "a location"),
                        ("contact", "a contact card")):
        what = getattr(message, kind, None)
        if what is None or (kind == "document" and getattr(message, "animation", None) is not None):
            continue
        name = getattr(what, "file_name", None) or getattr(what, "emoji", None)
        note = "" if kind == "sticker" else "; I can't open it on Telegram yet"
        out.append(f"[they sent {words}{f' called {name}' if isinstance(name, str) else ''}{note}]")
    return out


def _quoted(message: object) -> str:
    was = getattr(message, "reply_to_message", None)
    if was is None or getattr(was, "from_user", None) is None:
        return ""
    words = getattr(was, "text", None) or getattr(was, "caption", None) or ""
    who = "your own message" if getattr(was.from_user, "is_bot", False) else f"{was.from_user.full_name}'s message"
    return quote_line(who, words)


def normalize(message: object, *, bot_username: str) -> NormalizedEvent:
    """Map an aiogram Message to the neutral event (pure — fakes in tests).

    Strips every `@{bot_username}` occurrence from group text the way discord's
    normalize strips `<@id>`/`<@!id>`, so the model sees "what's up" not
    "@aerys_bot what's up". display_name prefers from_user.full_name, falling
    back to from_user.username (a bare display name can be blank; a username
    can't, but both are optional on the wire so we guard both).
    """
    is_dm = message.chat.type == "private"
    channel_kind = "dm" if is_dm else "group"
    # A photo's words are its caption (dropped until 2026-09-29), and the photo itself
    # rides as PHOTO_MARKER: its bytes reach the chat turn through TURN_IMAGES, never a
    # file URL (a Telegram file URL carries the bot token).
    text = (message.text or getattr(message, "caption", None) or "").replace(f"@{bot_username}", "")
    if getattr(message, "photo", None):
        text = f"{PHOTO_MARKER} {text}"
    if getattr(message, "forward_origin", None) is not None:
        # Telegram puts a forwarded message's words where his own would be.
        text = "\n".join(filter(None, [PHOTO_MARKER if getattr(message, "photo", None) else "", *_unread(message),
                                       forwarded(text.replace(PHOTO_MARKER, "", 1))]))
    text = "\n".join(filter(None, [_quoted(message), text.strip(), *(
        [] if has_forward(text) else _unread(message))]))
    user = message.from_user
    platform_user_id = str(user.id)
    channel_id = str(message.chat.id)
    return NormalizedEvent(
        platform="telegram",
        platform_user_id=platform_user_id,
        display_name=user.full_name or user.username or "",
        channel_kind=channel_kind,
        channel_id=channel_id,
        text=text.strip(),
    )


class AerysTelegramClient:
    """The I/O shell: aiogram polling session in, ask() out, chunked replies back.

    Same injected seams as AerysDiscordClient: ask_fn and resolve_fn are the
    only things this class knows about the outside world — never models,
    souls, or checkpointers. Unlike discord.py's Client subclass, aiogram v3
    favors composition over inheritance (Bot = credentials/HTTP, Dispatcher =
    routing), so this class owns a Dispatcher rather than being one.
    """

    def __init__(
        self,
        *,
        ask_fn,
        resolve_fn,
        allowed_chat_ids: frozenset[int] = frozenset(),
        bot_username: str | None = None,
        link_fn=None,
        undelivered=None,
    ) -> None:
        self._ask = ask_fn
        self._link = link_fn          # (platform_user_id, name, code) -> her answer (discord_link.link_door); None: no database
        self._undelivered = undelivered      # (identity, words) -> kept for her desk to bring (reach.unheard_for); None: no desk
        self._albums: dict[tuple, list] = {}
        self._resolve = resolve_fn
        self._resolving = asyncio.Lock()
        self._chat_ids = allowed_chat_ids
        self._bot_username = bot_username
        self._dp = Dispatcher()
        # aiogram v3 injects handler params by name from its per-update context
        # dict (bot, event_chat, ...) — `bot: Bot` below arrives that way, not
        # via a manual lookup.
        self._dp.message.register(self._on_message)

    def _mentions_me(self, message: Message, *, bot_id: int) -> bool:  # pragma: no cover - live only
        """An @mention OR a reply to one of our own messages counts as a summon.

        Kept simple and correct rather than clever: aiogram exposes message
        entities that could locate an exact @mention span, but a substring
        check on `@{bot_username}` makes the same string-match trade discord's
        mention-strip already makes, and reply-to-bot needs no entity parsing
        at all — just comparing the replied-to message's author id.
        """
        text = message.text or message.caption or ""
        if self._bot_username and f"@{self._bot_username}" in text:
            return True
        reply = message.reply_to_message
        return bool(reply is not None and reply.from_user is not None and reply.from_user.id == bot_id)

    async def _album(self, message: Message) -> list[Message] | None:
        """The messages of this turn: [message], or a whole album for its first one (None for the rest: they went with it)."""
        group = getattr(message, "media_group_id", None)
        if not group:
            return [message]
        key = (message.chat.id, group)
        if key in self._albums:
            self._albums[key].append(message)
            return None
        got = self._albums[key] = [message]
        seen = 0
        while len(got) > seen:
            seen = len(got)
            await asyncio.sleep(ALBUM_WAIT_S)
        del self._albums[key]
        return sorted(got, key=lambda m: m.message_id)

    async def _link_reply(self, message: Message, user, code: str) -> str:
        if message.chat.type != "private":
            burn = getattr(self._link, "burn", None)
            if code and burn is not None:
                try:
                    await asyncio.to_thread(burn, code)
                    return "That code was visible to everyone here, so it no longer works. Get a new one and use it in our private chat."
                except Exception:
                    log.warning("telegram: a code shown in a group couldn't be withdrawn", exc_info=True)
            return "Send me /link in our private chat instead: whoever sees a code can use it."
        if self._link is None:
            return "I can't link accounts right now: the database that knows people isn't connected here."
        try:
            reply = await asyncio.to_thread(self._link, str(user.id), user.full_name or user.username or str(user.id), code or None)
        except Exception:
            log.exception("telegram: /link failed")
            return "Sorry, something broke on my end while linking, and nothing was changed. Try again in a moment?"
        return reply.replace("**", "").replace("`", "")       # Telegram shows these marks as they are

    async def _on_message(self, message: Message, bot: Bot) -> None:
        user = message.from_user
        if user is None:
            return  # channel posts / anonymous-admin sends have no from_user — nothing to resolve
        batch = await self._album(message)
        if batch is None:
            return
        if not should_handle(
            is_bot=user.is_bot,
            is_dm=message.chat.type == "private",
            chat_id=message.chat.id,
            allowed_chat_ids=self._chat_ids,
            mentions_me=any(self._mentions_me(m, bot_id=bot.id) for m in batch),
        ):
            return
        code = link_command(message.text) if getattr(message, "forward_origin", None) is None else None
        if code is not None:
            await self._send(message, await self._link_reply(message, user, code))
            return
        event = normalize(message, bot_username=self._bot_username or "")
        async with self._resolving:       # off the loop, in order (parity with discord_gateway, #350)
            identity: Identity = await asyncio.to_thread(self._resolve, event)
        if any(getattr(m, "forward_origin", None) is not None for m in batch):
            identity = {**identity, "forwarded": True}         # outside text came with it (outside_guard)
        # Person-keyed threading (parity with discord_gateway): the checkpointer key
        # is derived from the RESOLVED identity, so a Telegram DM/group joins the SAME
        # 'person:{id}' thread as his Discord surfaces (cross-surface continuity).
        thread_id = person_thread_key(identity["user_id"])
        # Empty text (bare @mention, sticker-only) rides the model via EMPTY_PING so
        # the acknowledgement is contextual, not a fixed string (parity with discord).
        turn_text = event.text.strip() or EMPTY_PING
        # ask() is sync (same seam and same caveat as discord_gateway: fine for
        # a one-user spike, the soak test will tell us whether it needs more);
        # run_in_executor keeps a slow LLM turn from blocking aiogram's loop.
        loop = asyncio.get_running_loop()
        try:
            async with ChatActionSender.typing(bot=bot, chat_id=message.chat.id):      # "typing…", as on Discord
                images = await self._photos(batch, bot)
                if len(batch) > 1:
                    turn_text = self._together(batch, len(images))
                reply = await loop.run_in_executor(
                    None, lambda: with_turn_images(images, self._ask, turn_text, identity, thread_id)
                )
        except Exception:
            # Any failure inside the turn becomes a short apology, never dead air.
            log.exception("ask() failed for thread %s", thread_id)
            await self._send(message, "Sorry — something broke on my end handling that. Try me again in a moment?")
            return
        # Telegram's hard limit is 4096 chars — NOT Discord's 2000.
        chunks = split_message(reply, TELEGRAM_MESSAGE_LIMIT)
        for i, chunk in enumerate(chunks):
            if not await self._send(message, chunk):
                await keep_unsent("telegram", self._undelivered if message.chat.type == "private" else None, identity, chunks, i)
                return

    def _together(self, batch: list, loaded: int) -> str:
        """An album as ONE turn: its photos, then the words that came with any of them (12/24: four photos and one question
        were four turns)."""
        words = [normalize(m, bot_username=self._bot_username or "").text.removeprefix(PHOTO_MARKER).strip() for m in batch]
        photos = sum(bool(m.photo) for m in batch)
        missing = f"; {photos - loaded} of them didn't load" if loaded < photos else ""
        head = [f"{PHOTO_MARKER} [{photos} photos sent together{missing}]"] if photos else []
        return "\n".join([*head, *filter(None, words)])

    async def _send(self, message: Message, text: str) -> bool:
        """One message out, tried three times (parity with discord_gateway, 12/24). A flood limit is waited out. Only a
        connection that was never made is tried again: after a broken or slow answer it may be there, and Telegram has no
        way to ask, so a second copy is the likelier harm."""
        for n in range(3):
            try:
                await message.answer(text)
                return True
            except TelegramRetryAfter as e:
                await asyncio.sleep(min(60, e.retry_after))
            except TelegramNetworkError as e:
                if not str(getattr(e, "message", e)).startswith(("ClientConnector", "ClientProxyConnection")):
                    log.warning("telegram: a send got no answer (%s); it may have arrived, not sent again", e)
                    return True
                log.warning("telegram: a send failed (%s), try %d of 3", type(e).__name__, n + 1)
                await asyncio.sleep(2)
            except Exception:
                log.warning("telegram: a send was refused", exc_info=True)
                return False
        return False

    async def _photos(self, batch: list[Message], bot: Bot) -> list[tuple[str, bytes]]:
        """The photos of a turn, side by side and in their order: one that hangs costs its own 20 seconds, not everybody's
        after it (Stitch Loop, 12/26)."""
        return [p for got in await asyncio.gather(*(self._photo(m, bot) for m in batch)) for p in got]

    async def _photo(self, message: Message, bot: Bot) -> list[tuple[str, bytes]]:  # pragma: no cover - live only
        """The message's photo as [(media_type, bytes)], or [] (no photo, or it would not
        load: the chat turn then says so). The largest size within MAX_BYTES, fetched in
        memory; nothing is written to disk and no file URL leaves this function."""
        # An unknown size is tried: Telegram photos are compressed and getFile serves at
        # most 20 MB, and the bytes are checked against MAX_BYTES after the download.
        sizes = [p for p in (message.photo or []) if (p.file_size or 0) <= MAX_BYTES]
        if not sizes:
            return []
        try:
            buffer = await bot.download(sizes[-1].file_id, destination=io.BytesIO(), timeout=20)
        except Exception as exc:  # noqa: BLE001 -- a failed download becomes "didn't load"
            log.warning("telegram photo download failed (%s)", type(exc).__name__)
            return []
        data = buffer.getvalue() if buffer is not None else b""
        kind = media_type_of(data)
        return [(kind, data)] if kind and len(data) <= MAX_BYTES else []

    async def run(self, token: str) -> None:  # pragma: no cover - live only
        """Starts long-polling. No webhook — matches discord_gateway's gateway-session
        model (one persistent connection, no adapter-IPC race to watchdog around).

        bot_username is resolved from Telegram itself (getMe) when not supplied
        at construction, so the constructor never has to guess it.
        """
        bot = Bot(token=token)
        if self._bot_username is None:
            me = await bot.get_me()
            self._bot_username = me.username
        print(f"telegram polling up as @{self._bot_username}")
        await self._dp.start_polling(bot)
