"""Discord gateway transport (1c spike) — ONE client for guild + DMs.

n8n mapping: replaces BOTH adapter workflows (02-01 guild pmwONooCIEPQrlbJ and
03-03 DM 0UH3pW7AWwkG1HOs). Those had to be two workflows because katerlol's IPC
is last-one-activated-wins — one listener at a time, hence the watchdog and the
sacred DM-first/guild-last activation liturgy. discord.py holds one gateway
session that receives everything; that entire failure class is deleted, not fixed.

Design split for testability:
  - `drop_reason()` + `normalize()` are PURE — every gating decision and field
    mapping is unit-tested offline with fakes (see tests/test_discord_transport.py).
  - `AerysDiscordClient` is the thin I/O shell around them; it is exercised live,
    not in CI (the spike's reconnect soak happens on real hardware).
"""

import asyncio
import logging
import re
import secrets
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import aiohttp
import discord

from aerys_v2.channels.own_words import LATE_START, forwarded, has_forward, own_words, quote_line
from aerys_v2.channels.splitter import DISCORD_SEND_MAX_TRIES, DISCORD_SEND_RETRY_WAIT_MS, split_message
from aerys_v2.services.said_when import said_then
from aerys_v2.state import Identity

log = logging.getLogger(__name__)

# A bare @mention / sticker-only message normalizes to empty text. Rather than a
# canned reply, we hand the model this sentinel as the turn so the answer rides the
# checkpointer and is contextual ("Yes Chris?" mid-thread, "I'm here?" cold).
EMPTY_PING = "(no message — they just got your attention)"


@dataclass(frozen=True)
class NormalizedEvent:
    """The transport-neutral shape every adapter produces (the Normalize Message node)."""

    platform: str            # "discord"
    platform_user_id: str    # snowflake as string
    display_name: str
    channel_kind: str        # "dm" | "guild"
    channel_id: str
    text: str
    channel_name: str = ""   # human room label for guild channels ("" for DMs) — feeds the "where" line


def person_thread_key(user_id: str) -> str:
    """The checkpointer key: one continuous thread PER PERSON, across every surface.

    n8n mapping: V1 keyed n8n_chat_histories.session_id = person_id already, but only
    within a channel; here his DM, a public guild channel, and Telegram all resolve to
    the SAME 'person:{person_id}' thread, so his conversation follows him wherever he
    speaks (the cross-surface continuity requirement).

    Computed from the RESOLVED identity's user_id — a real persons.id (UUID) for a
    known account, or a cold '{platform}:{id}' handle for a stranger (who gets their
    own inert thread). This is exactly why the key is built AFTER _resolve(), not in
    normalize(): the platform account is not the person. Identity still rides per-call
    config and NEVER lands in checkpointed state, so even though a guild channel is no
    longer a shared thread, the session-contamination guard is unchanged (defense in
    depth — person-keying removes the shared thread that made contamination possible
    at all, and the config-only identity rule stays as the belt).
    """
    return f"person:{user_id}"


def drop_reason(
    *,
    author_is_self: bool,
    author_is_bot: bool,
    is_dm: bool,
    guild_id: int | None,
    allowed_guild_id: int | None,
    channel_id: int,
    allowed_channel_ids: frozenset[int],
    mentions_me: bool,
    open_channel_ids: frozenset[int] = frozenset(),
) -> str | None:
    """Why this message is dropped, or None when it is hers: every drop/accept rule in one pure function, so a drop
    can be SAID rather than only done.

    Never self, never bots (bots don't get to summon Aerys: the same rule that keeps Kael and Aerys from looping each
    other), DMs always in, guild only in the configured guild (+channel allowlist when set), and guild messages must
    mention her unless the channel is an OPEN one (Chris, 2026-10-22: "open channel is fine"), where people talk to her
    without tagging her. Self and bots stay out there too, so nothing she posts in an open channel can set her off.

    On 2026-09-11 someone asked her a direct question in a guild channel and
    nothing happened: no turn, no reply, no log line, because on_message returns
    on a False gate without a word. Chris reasonably read the silence as her
    declining. Dropping is often right; dropping invisibly never is.
    """
    if author_is_self:
        return 'self'
    if author_is_bot:
        return 'bot'
    if is_dm:
        return None
    if allowed_guild_id is None or guild_id != allowed_guild_id:
        return 'other-guild'
    if allowed_channel_ids and channel_id not in allowed_channel_ids:
        return 'channel-not-allowed'
    return None if mentions_me or channel_id in open_channel_ids else 'no-mention'


def sealed_room_for(
    channel_id: int, sealed_channel_ids: frozenset[int], parent_id: int | None = None
) -> str:
    """The room id to stamp on identity when this channel is SEALED, else ''.

    A sealed channel is private by membership: what is said there never shows in any
    other shared room (content_privacy.redact_sealed_history). A thread or forum post
    has its OWN channel id, so it inherits the seal of its parent and records the
    parent: the seal belongs to the room people were let into. DMs never pass
    through here; they are already private.
    """
    if channel_id in sealed_channel_ids:
        return str(channel_id)
    if parent_id is not None and parent_id in sealed_channel_ids:
        return str(parent_id)
    return ""


def parse_sealed_dm_users(raw: str) -> dict[int, str]:
    """`user_id:room_id, ...` -> {user_id: room_id}. Malformed entries are skipped
    (logged), never guessed at: a half-read entry must not seal the wrong person."""
    out: dict[int, str] = {}
    for part in (raw or "").split(","):
        part = part.strip()
        if not part:
            continue
        user, _, room = part.partition(":")
        if user.strip().isdigit() and room.strip().isdigit():
            if int(user) in out:
                log.warning("sealed DM users: %s listed twice; the last entry wins", user.strip())
            out[int(user)] = room.strip()
        else:
            log.warning("sealed DM users: skipped malformed entry %r", part)
    return out


def sealed_room_for_dm(author_id: int, sealed_dm_users: dict[int, str]) -> str:
    """The sealed room a listed person's DMs belong to, else ''.

    A sealed room keeps what is said IN it, but the same person may DM her about the
    same thing, and two ordinary DM rules would then carry it out: an everyday DM turn
    is relaxed to 'public' by the content judge, and a DM memory about, say, a job
    comes out public. A listed person's DMs are sealed to their room instead: seen in
    their DMs and in that room, nowhere else. Keyed on the ACCOUNT id, never a display
    name, which anyone can set.
    """
    return sealed_dm_users.get(author_id, "")


def looks_like_a_summon(text: str, *, names: tuple[str, ...]) -> bool:
    """Does this text name her, even though Discord sent us no mention?

    The likeliest cause of a vanished summon is a name typed by hand instead of
    picked from autocomplete: it reads as a mention to a human and arrives as
    plain text to us. Worth one loud log line so the next one is diagnosable.
    """
    lowered = (text or '').casefold()
    return any(name.casefold() in lowered for name in names if name)


def without_self_mention(reply: str, self_id: int) -> str:
    """Her reply with her own mention taken out: she never pings herself.

    Chris, 2026-10-03: "She tagged herself." The room block (live_room) now shows
    mentions as names, so she should not see her own token at all; this is the
    belt-and-braces on the way OUT, for any other path a raw `<@id>` reaches her by.
    """
    if not reply:
        return reply
    cleaned = re.sub(rf'<@!?{int(self_id)}>[ \t]?', '', reply)
    return cleaned if cleaned.strip() else reply


#: How far back she looks for messages nobody answered while this door was closed (a deploy, a crash).
CATCH_UP = timedelta(hours=12)


def _quoted(message: object, *, self_id: int) -> str:
    """The message this one replies to, as a line in front of it (12/24: "yes, do that one" reached her alone)."""
    ref = getattr(message, "reference", None)
    was = getattr(ref, "resolved", None) or getattr(ref, "cached_message", None)
    if was is None or not hasattr(was, "author") or getattr(message, "message_snapshots", None):
        return ""
    who = "your own message" if getattr(was.author, "id", None) == self_id else (
        "their own message" if getattr(was.author, "id", None) == message.author.id
        else f"{getattr(was.author, 'display_name', None) or was.author.name}'s message")
    return quote_line(who, " ".join(filter(None, [str(was.content or ""), *(
        a.url for a in (getattr(was, "attachments", None) or []) if getattr(a, "url", ""))])))


def _forwarded(message: object) -> list[str]:
    """Forwarded messages: their words sit in message_snapshots, and the message itself is empty (12/24)."""
    out = []
    for snap in getattr(message, "message_snapshots", None) or []:
        words = "\n".join(filter(None, [str(getattr(snap, "content", "") or "").strip(),
                                        *(a.url for a in (getattr(snap, "attachments", None) or []) if getattr(a, "url", ""))]))
        out.append(forwarded(words))
    return out


def names_her(message: object, *, me: object) -> bool:
    """A tag of her, or of the role Discord made for her: the same autocomplete offers both (12/24)."""
    if me in (getattr(message, "mentions", None) or []):
        return True
    return any(getattr(getattr(r, "tags", None), "bot_id", None) == getattr(me, "id", object())
               for r in (getattr(message, "role_mentions", None) or []))


def normalize(message: object, *, self_id: int) -> NormalizedEvent:
    """Map a discord.py Message to the neutral event (pure — fakes in tests).

    Strips the leading bot-mention from guild text the way the guild adapter's
    Normalize node did, so the model sees "what's the weather" not "<@123> what's
    the weather".

    Attachments ride out-of-band on message.attachments, never in .content. The
    media router keys off the CDN URL appearing IN THE TEXT (analyze_image /
    read_document), so each signed URL is appended — full querystring intact (the
    ?ex=&is=&hm= signature is load-bearing; stripping it 403s the fetch). This
    also gives an image-only message (empty caption) non-empty text — the URL —
    so it no longer trips ask()'s empty-text guard. Mirrors v1's Core Agent
    handing the bare CDN URL string to the media tool.
    """
    is_dm = message.guild is None
    text = message.content or ""
    mention_tokens = (f"<@{self_id}>", f"<@!{self_id}>")
    for tok in mention_tokens:
        text = text.replace(tok, "")
    for role in getattr(message, "role_mentions", None) or []:
        if getattr(getattr(role, "tags", None), "bot_id", None) == self_id:
            text = text.replace(f"<@&{role.id}>", "")
    text = text.strip()
    urls = [
        a.url
        for a in (getattr(message, "attachments", None) or [])
        if getattr(a, "url", "")
    ]
    if urls:
        text = "\n".join(filter(None, [text, *urls]))
    stickers = [f"[a sticker: {s.name}]" for s in (getattr(message, "stickers", None) or []) if getattr(s, "name", "")]
    text = "\n".join(filter(None, [_quoted(message, self_id=self_id), text, *stickers, *_forwarded(message)]))
    return NormalizedEvent(
        platform="discord",
        platform_user_id=str(message.author.id),
        display_name=getattr(message.author, "display_name", None)
        or message.author.name,
        channel_kind="dm" if is_dm else "guild",
        channel_id=str(message.channel.id),
        text=text,
        channel_name="" if is_dm else (getattr(message.channel, "name", "") or ""),
    )


async def keep_unsent(where: str, undelivered: Callable[[dict, str], bool] | None, identity: dict, chunks: list[str],
                      gone: int) -> None:
    """The rest of a reply that couldn't be sent, from part GONE on, kept so her desk brings it later. UNDELIVERED:
    reach.unheard_for, or None where nobody may bring it (a shared room, no desk)."""
    kept = False
    if undelivered is not None:
        try:
            kept = await asyncio.to_thread(undelivered, identity, "\n".join(chunks[gone:]))
        except Exception:
            log.warning("%s: the unsent reply couldn't be kept for later", where, exc_info=True)
    log.warning("%s: a reply didn't go out (%d of %d parts left); %s", where, len(chunks) - gone, len(chunks),
                "her desk brings it" if kept else "nobody brings it")


class AerysDiscordClient(discord.Client):
    """The I/O shell: gateway session in, ask() out, chunked replies back.

    ask_fn is injected (same seam as everywhere else) so this class never knows
    about models, souls, or checkpointers. resolve_fn turns a platform user into
    an Identity — the DB-backed resolver when configured, display-name passthrough
    when not (the spike runs fine with no database).
    """

    def __init__(
        self,
        *,
        ask_fn,
        resolve_fn,
        allowed_guild_id: int | None,
        allowed_channel_ids: frozenset[int] = frozenset(),
        sealed_channel_ids: frozenset[int] = frozenset(),
        sealed_dm_users: dict[int, str] | None = None,
        open_channel_ids: frozenset[int] = frozenset(),
        known_dm_ids: "Callable[[], list[int]] | None" = None,
        undelivered: "Callable[[dict, str], bool] | None" = None,
        answered: "Callable[[str, list[str], datetime], bool] | None" = None,
    ) -> None:
        intents = discord.Intents.default()
        intents.message_content = True  # privileged — enabled on the dev bot app page
        super().__init__(intents=intents)
        self._ask = ask_fn
        self._resolve = resolve_fn
        self._resolving = asyncio.Lock()
        self._guild_id = allowed_guild_id
        self._channel_ids = allowed_channel_ids
        self._open_ids = open_channel_ids
        self._known_dm_ids, self._undelivered = known_dm_ids, undelivered
        self._answered = answered            # (person, the words, when) -> is there a turn of hers for it on record?
        self._taken: set[int] = set()        # message ids this process has taken on, so a catch-up never answers twice
        self._catching_up = asyncio.Lock()
        self._sealed_ids = sealed_channel_ids
        self._sealed_dms = dict(sealed_dm_users or {})
        for user_id, room in self._sealed_dms.items():
            if int(room) not in sealed_channel_ids:
                # Fail-closed, not open: an unsealed room never counts as the current
                # sealed room, so these DMs show in no shared room at all. Still a
                # misconfiguration worth saying out loud.
                log.warning("sealed DM user %s is mapped to room %s, which is not a sealed "
                            "channel; their DMs will show in no shared room", user_id, room)

    async def on_ready(self) -> None:  # pragma: no cover - live only
        print(f"gateway up as {self.user} (guild={self._guild_id})")
        try:
            await self.catch_up()
        except Exception:
            log.warning("discord: looking for unanswered messages failed", exc_info=True)

    async def catch_up(self) -> int:
        """Answer what was written to her while this door was closed (12/24: Discord never hands a new session the messages
        in between, so a DM sent during a deploy was simply never answered). Looks at the DMs of people she knows and the
        rooms she serves, for a message that passes the usual gate and that she never took a turn on. Something of hers after
        it proves nothing by itself: her briefs and cards are posted to the same DM while this door is closed."""
        if self._catching_up.locked():
            return 0
        async with self._catching_up:
            rooms: list = []
            for person in await asyncio.to_thread(self._known_dm_ids) if self._known_dm_ids is not None else []:
                try:
                    user = self.get_user(int(person)) or await self.fetch_user(int(person))
                    rooms.append(user.dm_channel or await user.create_dm())
                except Exception as e:
                    log.info("discord catch-up: no DM with %s (%s)", person, type(e).__name__)
            for channel_id in sorted(self._channel_ids | self._open_ids):
                channel = self.get_channel(channel_id)
                if channel is not None:
                    rooms.append(channel)
            missed: list = []
            for room in rooms:
                try:
                    waiting, hers = [], False
                    async for m in room.history(limit=50, after=datetime.now(timezone.utc) - CATCH_UP, oldest_first=False):
                        if m.author.id == self.user.id:
                            hers = True
                        elif m.id not in self._taken and self._why_not(m) is None:
                            waiting.append((m, hers))
                    for m, passed in waiting:
                        if not await self._was_answered(m, passed):
                            missed.append(m)
                except Exception as e:
                    log.info("discord catch-up: couldn't read %s (%s)", getattr(room, "id", "?"), type(e).__name__)
            for m in sorted(missed, key=lambda m: m.id):
                log.info("discord catch-up: answering message %s from %s", m.id, m.created_at)
                await self._answer(m, late=True)
            return len(missed)

    async def _was_answered(self, message, passed: bool) -> bool:
        """Did she take a turn on it? Her own record says; without one, something of hers after it (PASSED) counts as yes."""
        if self._answered is None:
            return passed
        event = normalize(message, self_id=self.user.id)
        try:
            identity = await asyncio.to_thread(self._resolve, event)
            words = event.text.strip() or EMPTY_PING
            return await asyncio.to_thread(self._answered, str(identity["user_id"]), [words, own_words(words)], message.created_at)
        except Exception:
            log.info("discord catch-up: her record couldn't be read; going by what stands after the message", exc_info=True)
            return passed

    def _why_not(self, message) -> str | None:
        return drop_reason(
            author_is_self=(message.author.id == self.user.id),
            author_is_bot=message.author.bot,
            is_dm=message.guild is None,
            guild_id=message.guild.id if message.guild else None,
            allowed_guild_id=self._guild_id,
            channel_id=message.channel.id,
            allowed_channel_ids=self._channel_ids,
            mentions_me=names_her(message, me=self.user),
            open_channel_ids=self._open_ids,
        )

    async def on_message(self, message: discord.Message) -> None:  # pragma: no cover - live only
        reason = self._why_not(message)
        if reason is not None:
            # Say every drop. 'self' and 'bot' are constant background, so they stay
            # at debug; anything else in her own guild is a human she did not answer.
            names = tuple(n for n in ('Aerys', getattr(self.user, 'name', ''),
                                      getattr(self.user, 'display_name', '')) if n)
            named = looks_like_a_summon(getattr(message, 'content', ''), names=names)
            log.log(
                logging.INFO if (reason not in ('self', 'bot') or named) else logging.DEBUG,
                'discord: dropped a message (%s)%s from %s in channel %s',
                reason,
                ' THAT NAMES HER — a summon Discord did not mark as a mention' if named
                and reason == 'no-mention' else '',
                getattr(message.author, 'id', '?'),
                message.channel.id,
            )
            return
        await self._answer(message)

    async def _answer(self, message: discord.Message, *, late: bool = False) -> None:
        if message.id in self._taken:
            return
        self._taken.add(message.id)
        event = normalize(message, self_id=self.user.id)
        async with self._resolving:       # off the loop, so a slow database never freezes her Discord; in order (#350)
            identity: Identity = await asyncio.to_thread(self._resolve, event)
        if message.guild is not None:
            sealed = sealed_room_for(message.channel.id, self._sealed_ids,
                                     getattr(message.channel, "parent_id", None))
        else:
            sealed = sealed_room_for_dm(message.author.id, self._sealed_dms)
        if sealed:
            identity = {**identity, "sealed_room": sealed}
        if has_forward(event.text):
            identity = {**identity, "forwarded": True}         # outside text came with it (outside_guard)
        # Person-keyed threading: the checkpointer key is built from the RESOLVED
        # identity, AFTER _resolve — so his DM, this guild channel, and Telegram all
        # share one 'person:{id}' thread (cross-surface continuity). The room's channel_id
        # rides on identity (resolver) for the room block.
        thread_id = person_thread_key(identity["user_id"])
        # Empty text (bare @mention, sticker-only) rides the model via EMPTY_PING so
        # the acknowledgement is contextual and varied, not a fixed string.
        turn_text = event.text.strip() or EMPTY_PING
        if late:
            sent = message.created_at.astimezone(ZoneInfo("America/New_York")).strftime("%A %b %-d at %H:%M")
            turn_text = (f"{LATE_START}{sent}, while I was restarting: a day in it (today, tomorrow) counts from then. If it "
                         f"asks for something to be done, I first check whether I already did it]\n{turn_text}")
        said_at = message.created_at.astimezone(timezone.utc).isoformat(timespec="seconds") if late else None
        try:
            async with message.channel.typing():
                # ask() is sync (fine for a one-user spike); the soak test will tell
                # us whether it needs a thread executor before this leaves spike-hood.
                reply = await self.loop.run_in_executor(
                    None, lambda: said_then(said_at, self._ask, turn_text, identity, thread_id)
                )
        except Exception:
            # Never leave a summon on read: any failure inside the turn (model,
            # memory, tool) becomes a short apology, not a typing-then-nothing.
            log.exception("ask() failed for thread %s", thread_id)
            await self._send(message.channel, "Sorry — something broke on my end handling that. Try me again in a moment?")
            return
        reply = without_self_mention(reply, self.user.id)
        chunks = split_message(reply, 2000)
        for i, chunk in enumerate(chunks):
            if not await self._send(message.channel, chunk):
                await keep_unsent("discord", self._undelivered if message.guild is None else None, identity, chunks, i)
                return

    async def _send(self, channel, text: str) -> bool:
        """One message out, with the tries splitter.py always asked for (12/24: one hiccup lost a finished reply). Every try
        carries the same nonce, so Discord itself answers a repeat with the message that did arrive after all."""
        nonce = secrets.randbits(63)
        for n in range(1, DISCORD_SEND_MAX_TRIES + 1):
            try:
                await channel.send(text, nonce=nonce)
                return True
            except (OSError, asyncio.TimeoutError, aiohttp.ClientError, discord.DiscordServerError) as e:
                log.warning("discord: a send failed (%s), try %d of %d", type(e).__name__, n, DISCORD_SEND_MAX_TRIES)
            except discord.HTTPException:
                log.warning("discord: a send was refused", exc_info=True)
                return False
            await asyncio.sleep(DISCORD_SEND_RETRY_WAIT_MS / 1000)
        return False
