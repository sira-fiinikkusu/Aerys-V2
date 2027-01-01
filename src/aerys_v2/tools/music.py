"""music — Spotify playback through Music Assistant, on the room that asked.

n8n mapping: this is workflow 07-01 "HA Action: Play Music (owner-gated)"
reborn as a native brain tool — the workflow died with the n8n retirement
(2026-07-11) and the owner asked for it back on LangGraph.

The owner spec (2026-07-18): "play on the device that heard me unless I
otherwise specify." The originating satellite's device_id rides the per-call
identity (state.Identity.device_id — the same seam the timer tool and the
voice follow-ups use), and a config map turns it into that room's Music
Assistant player entity. A caller naming a room instead ("play it in the
living room") fuzzy-matches against the same map. The map IS the write
allowlist: a target outside it is refused honestly, so this tool can never
drive a speaker the owner didn't explicitly wire up.

Playback is search-then-play on purpose: `music_assistant.play_media` accepts
a bare name, but resolving through `music_assistant.search` first means the
confirmation can say WHAT actually got queued ("Playing Discovery by Daft
Punk") instead of parroting the request — the same claims-follow-facts rule
as everywhere else. Honest-failure contract matches home_control: every
refusal/failure is a plain string back to the model, never a raise (an
exception inside a ToolNode kills the whole action turn).

Successful writes return WRITE_OK_PREFIX. Voice confirmations for music-only
successful turns are capped in service.py; reads and failures remain informative.
"""

from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
import re
import threading
import time
from threading import Lock
import logging

import httpx
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from aerys_v2.state import identity_from_config, is_voice_turn
from aerys_v2.tools.home_control import (
    CLOCK_SLACK, LOOK_TIMEOUT_S, MAY_HAVE_GONE, NOOP_OK_PREFIX, WRITE_OK_PREFIX, may_have_gone,
)

log = logging.getLogger(__name__)

# Category preference when the caller didn't say what kind of thing to play:
# a named track beats an artist beats an album beats a playlist — "play one
# more time" should queue the song, not an artist page. Keys are the plural
# category names music_assistant.search responds with; values are the singular
# media_type play_media expects.
_CATEGORY_ORDER = (
    ("tracks", "track"),
    ("artists", "artist"),
    ("albums", "album"),
    ("playlists", "playlist"),
    ("radio", "radio"),
    ("audiobooks", "audiobook"),
    ("podcasts", "podcast"),
)
_TYPE_TO_CATEGORY = {singular: plural for plural, singular in _CATEGORY_ORDER}

# media_player service per operation (the plain HA half — pause/skip/etc. are
# ordinary media_player calls, only play routes through Music Assistant).
_TRANSPORT_OPS = {
    "pause": "media_pause",
    "resume": "media_play",
    "stop": "media_stop",
    "next": "media_next_track",
    "previous": "media_previous_track",
}

# What his phone's media session accepts (the Home Assistant phone app's media command). It
# controls whatever app is already playing there; it cannot start a chosen song.
_PHONE_OPS = {"pause": "pause", "resume": "play", "stop": "stop", "next": "next", "previous": "previous",
              "jump_back": "rewind", "jump_ahead": "fast_forward"}        # 1/1: "go back a bit" in an audiobook
_PHONE_STATE_KEY = "playback_state_"
# What Spotify can start on his phone, and the media type Home Assistant's Spotify player wants for it.
_PHONE_PLAY_TYPES = {"track": "music", "artist": "artist", "album": "album", "playlist": "playlist"}
_SPOTIFY_URI = re.compile(r"spotify[^:/]*://(track|artist|album|playlist)/([A-Za-z0-9]{22})")   # a Spotify id: 22 base62
# After a pause, resume or stop on the phone, the phone's own media reading is read again until it shows the
# change (11/28, board #273: "sent" was all she was told, and a stale reading once had her say music was
# back on while the phone sat paused). What that app's state must be for the change to count as seen:
_PHONE_SETTLED = {"pause": ("Paused", "Stopped", "None"), "stop": ("Stopped", "Paused", "None"),
                  "resume": ("Playing", "Buffering")}
_PHONE_SEEN_TRIES = 6
_PHONE_SEEN_STEP_S = 0.5
_PHONE_SEEN_BUDGET_S = 5.0          # the whole wait, slow reads included; one read never takes more than 1.5 s
#: How a command that went out but could not be confirmed begins. NOT WRITE_OK_PREFIX on purpose (Gemini review
#: 11/28): everything downstream reads "Done:" as a finished act: the voice path cuts her reply to "Done." or stays
#: silent, and the honesty judge backs "I paused it". With this prefix she speaks, and the judge is told the
#: command was sent and that its effect is not confirmed (service._ONE_LOOP_MUSIC_SENT, honesty_judge.this_turn).
SENT_UNCONFIRMED_PREFIX = "Sent, not confirmed:"
#: How an answer begins when his library couldn't be read, so what plays came from the public catalogue (12/24). It
#: comes before "Done:", so she says it out loud; service._ONE_LOOP_MUSIC_DONE knows it.
NO_LIBRARY = "His library couldn't be read, so this came from the public catalogue."
#: What a room's speaker must show for each act to count as done, and the waits before each look at it (12/24). A play
#: takes a moment to start sounding; 4.3 s in all stays under the 6 s a quiet voice turn has.
_SPEAKER_WAITS_S = {"play": (0.0, 0.5, 0.8, 1.2, 1.8), "resume": (0.0, 0.5, 0.8, 1.2),
                    "pause": (0.0, 0.5, 1.0), "stop": (0.0, 0.5, 1.0)}
_SOUNDING = ("playing", "buffering")
_SPEAKER_LOOKS_S = 6.0           # all the looks after one act together, slow answers included
#: A speaker that went quiet this shortly before a stop was the one he meant: hearing him say it can already pause it.
_JUST_QUIET = timedelta(seconds=60)
#: A reading older than this is said to be old, in minutes, whenever she refuses on the strength of it.
_PHONE_READING_OLD_S = 120.0
_PHONE_CONFIRM_TRIES = 5
_PHONE_CONFIRM_S = 10.0          # the whole wait for Spotify to say it started, slow reads included
#: Where a tool call's `library` argument rides (only the tool people with their own account get has one).
_LIBRARY_KEY = "music_library"
#: What the tool says about people with their own Spotify, added to its description only where someone has one.
_OWN_ACCOUNTS_NOTE = """

        Some people at home have their own Spotify here, and the tool knows who is asking: their play, play_next,
        add_to_queue, more_like_this, my_playlists and my_taste use THEIR library and never fall back to his by
        themselves. "Something I like" from them: look at my_playlists or my_taste first, then play from that.
        library: leave empty. Only when the tool said their own Spotify didn't work AND they said yes to his
            instead (or they ask for his music in so many words): library="house" plays from his, as for anyone
            at home. The answer then says it came from Chris's library: say that too.
        """
#: The words `library` may carry, whatever small words are around them ("chris's library", "the house").
_HOUSE_WORDS = frozenset({"house", "his", "chris", "owner"})
_OWN_WORDS = frozenset({"", "own", "mine", "my", "your", "yours", "their", "theirs", "her", "hers"})
_LIBRARY_FILLER = frozenset({"the", "s", "library", "spotify", "account", "music", "own"})
#: How what plays from his library for someone who has their own begins, ahead of "Done:", so it is said out loud
#: (as NO_LIBRARY is); service._ONE_LOOP_MUSIC_DONE knows both.
FROM_HOUSE = {"play": "Playing from Chris's library:", "queue": "Queued from Chris's library:"}
#: What she is told when someone's own Spotify can't be used: his library is offered, never played by itself.
_ASK_HOUSE = ("Ask whether to play it from Chris's library instead; only on a yes, ask again with "
              'library="house".')
_NOT_PLAYED = f"Nothing was played. Say that plainly in a few words. {_ASK_HOUSE}"
_PACKAGE = re.compile(r"[A-Za-z][A-Za-z0-9_]*(\.[A-Za-z0-9_]+)+")

_SEARCH_LIMIT = 5
_LIBRARY_TTL = 300
_LIBRARY_PAGE_SIZE = 100
_SAVED_PAGE_SIZE = 500
_SAVED_TTL = 1800
_TASTE_TOP = 15
_TASTE_PLAYLISTS = 60
_MATCH_THRESHOLD = 0.80
_MATCH_MARGIN = 0.10


#: Words around a room's name that don't name one: "in the kitchen", "the bedroom speaker".
_ROOM_FILLER = frozenset("the in on my our speaker speakers satellite room".split())


def _name_key(value: str) -> str:
    return " ".join(re.findall(r"\w+", value.casefold()))


#: Streaming catalogs anyone can play: the household tier's search keeps hits from these only (an allowlist, so a
#: local share, Plex or a file provider never counts as public; stand-in review 12/06).
_PUBLIC_SCHEMES = frozenset({"spotify", "tidal", "qobuz", "deezer", "ytmusic", "apple_music", "soundcloud"})
#: Library copies the household may play when it named them exactly: artists only. A track or album line names its
#: artist too ("Hello by <whoever he saved>"), which the household never said (stand-in review r4); never his
#: playlists or radio favourites.
_HOUSEHOLD_LIBRARY_CATEGORIES = frozenset({"artists"})


def _public_hit(hit) -> bool:
    """A search hit a public streaming catalog returned (spotify://, ...), never one of his library's (library://),
    one marked as the library's, or one without a URI to tell by."""
    if not isinstance(hit, dict):
        return False
    uri = hit.get("uri")
    if not isinstance(uri, str) or "://" not in uri:
        return False
    # Music Assistant puts the provider instance in the scheme ("spotify--cWfubQyw://track/...", live 12/06), so the
    # catalog is the part before "--".
    scheme = uri.split("://", 1)[0].strip().lower().split("--", 1)[0]
    provider = str(hit.get("provider") or "").strip().lower()
    return scheme in _PUBLIC_SCHEMES and provider != "library"


def _household_hit(hit, category: str, asked: str) -> bool:
    """What the household tier may see and play from a search: a public hit, or the library copy of an artist whose
    name is exactly what was asked. Music Assistant hides the public copy of anything he has saved
    (live check 12/06: a saved artist comes back only as library://), so without this the house could not play an
    artist he follows. The name was said aloud, so playing it reveals nothing new; a near name is still dropped."""
    if _public_hit(hit):
        return True
    if category not in _HOUSEHOLD_LIBRARY_CATEGORIES or not isinstance(hit, dict):
        return False
    uri, want = hit.get("uri"), _name_key(asked)
    return (isinstance(uri, str) and uri.lower().startswith("library://") and bool(want)
            and _name_key(str(hit.get("name") or "")) == want)


def _library_match(query: str, playlists: list[dict]) -> dict | None:
    """Prefer exact names; fuzzy matches need both confidence and separation."""
    want = _name_key(query)
    usable = [p for p in playlists if p.get("uri") and p.get("name")]
    exact = [p for p in usable if _name_key(p["name"]) == want]
    if len(exact) == 1:
        return exact[0]
    if len(exact) > 1:
        return None
    aliases = ("liked songs", "my liked songs", "my favorites", "my favourites",
               "favorites", "favourites", "favorite songs", "favourite songs")
    if any(SequenceMatcher(None, want, alias).ratio() >= _MATCH_THRESHOLD for alias in aliases):
        liked = [p for p in usable if _name_key(p["name"]).startswith("liked songs")]
        if len(liked) == 1:
            return liked[0]
        if len(liked) > 1:
            return None
        fallback = [p for p in usable if _name_key(p["name"]) == "all favorited tracks"]
        return fallback[0] if len(fallback) == 1 else None
    ranked = sorted(((SequenceMatcher(None, want, _name_key(p["name"])).ratio(), i)
                     for i, p in enumerate(usable)), reverse=True)
    if not ranked or ranked[0][0] < _MATCH_THRESHOLD:
        return None
    if len(ranked) > 1 and ranked[0][0] - ranked[1][0] < _MATCH_MARGIN:
        return None
    return usable[ranked[0][1]]


def _close(want: str, key: str) -> float:
    """SequenceMatcher ratio, skipped (0.0) when its cheap upper bounds can't reach THRESHOLD - MARGIN:
    such a name can neither win nor block the winner, so ~2,800 saved names stay fast on the Jetson."""
    floor = _MATCH_THRESHOLD - _MATCH_MARGIN
    sm = SequenceMatcher(None, want, key)
    if sm.real_quick_ratio() < floor or sm.quick_ratio() < floor:
        return 0.0
    return sm.ratio()


def _play_norm(t: object) -> str:
    """The name rule for "is this result what he said": the play path's promotion and the near-name
    yield (D52) must agree, or a yield could drop his saved song for a result play then skips."""
    return " ".join(re.findall(r"\w+", str(t or "").casefold().replace("the ", " ")))


def _sound_key(value: object) -> str:
    """A name with only its SPELLING variants folded (ie/y/ey/ee/ea -> i, ph -> f, ck -> k, doubled
    letters, a silent final e). Vowels stay, so different-sounding words stay apart: "Heart"/"Hurt",
    "Dreams"/"Drums", "Imagine"/"Imagined". 11/14: a saved artist, asked for by VOICE, went to a different
    Spotify artist spelled the common way ("Charlie"/"Charli"); speech-to-text can't hear spelling.
    Codex 11/15: an earlier consonants-only key was too loose."""
    words = []
    for word in re.findall(r"[a-z0-9]+", str(value or "").casefold()):
        if not word.isdigit():
            word = re.sub(r"(ie|ey|y)$", "i", word)
            word = word.replace("ph", "f").replace("ck", "k").replace("ee", "i").replace("ea", "i")
            word = re.sub(r"(.)\1+", r"\1", word)
            if len(word) > 3 and word.endswith("e"):
                word = word[:-1]
        words.append(word)
    return " ".join(words)


def _saved_keys(item: dict) -> list[str]:
    """Names a saved track or artist answers to: its name, and name + artists."""
    name = str(item.get("name") or "")
    artists = " ".join(str(a.get("name")) for a in item.get("artists") or [] if isinstance(a, dict) and a.get("name"))
    return [_name_key(name)] + ([_name_key(f"{name} {artists}")] if artists else [])


def _saved_match(query: str, tracks: list[dict], artists: list[dict]) -> tuple[dict, str, str] | None:
    """(item, kind, how) from his saved songs and artists, or None; how is "exact", "sounds" (a near
    match spelled differently but sounding the same; only a VOICE ask may trust it) or "near". 11/14: a saved song whose title
    speech-to-text misheard (one word swapped for a near-sound, twice) lost to a Spotify-wide search
    both times. Same exact-then-fuzzy rule as playlists. A recording is its title AND artists: two saved copies of one song (single +
    album) are one choice; two different artists' songs with one title are rivals, never a guess."""
    want = _name_key(query)
    pool = [(t, "track") for t in tracks if t.get("uri") and t.get("name")] + \
           [(a, "artist") for a in artists if a.get("uri") and a.get("name")]

    def recording(item: dict) -> str:
        return _saved_keys(item)[-1]

    exact = [c for c in pool if want in _saved_keys(c[0])]
    if exact:
        if len({(kind, recording(item)) for item, kind in exact}) == 1:
            return exact[0][0], exact[0][1], "exact"
        songs = {recording(item) for item, kind in exact if kind == "track"}
        if len(songs) == 1:        # "X" is both an artist and one of his songs: the song he named
            item, kind = next(c for c in exact if c[1] == "track")
            return item, kind, "exact"
        return None
    ranked = sorted(((max(_close(want, key) for key in _saved_keys(item)), n)
                     for n, (item, _) in enumerate(pool)), key=lambda r: (-r[0], r[1]))
    if not ranked or ranked[0][0] < _MATCH_THRESHOLD:
        return None
    best = pool[ranked[0][1]]
    rival = next((score for score, n in ranked[1:]
                  if (pool[n][1], recording(pool[n][0])) != (best[1], recording(best[0]))), 0.0)
    if ranked[0][0] - rival < _MATCH_MARGIN:
        return None
    # A near match that sounds the same as what he said, only spelled differently.
    sounds_same = any(_sound_key(want) == _sound_key(key) for key in _saved_keys(best[0]))
    return best[0], best[1], "sounds" if sounds_same else "near"


def _artists_of(tracks: list[dict], artists: list[dict]) -> list[dict]:
    """The artists of his saved songs, as artist items, minus the ones already saved as artists. 11/16 (ticket
    T-21): "play Charli Morgan" (heard as "Charlie") found nothing of his, since she has 25+ saved songs but isn't a
    saved artist, and a Spotify search played a namesake. Her songs carry her library artist uri."""
    have = {_name_key(str(a.get("name") or "")) for a in artists}
    out, seen = [], set()
    for track in tracks:
        for a in track.get("artists") or []:
            if not isinstance(a, dict) or not a.get("uri") or not a.get("name"):
                continue
            key = _name_key(str(a["name"]))
            if key and key not in have and key not in seen:
                seen.add(key)
                out.append({"name": a["name"], "uri": a["uri"], "media_type": "artist"})
    return out


def _item_line(item: dict) -> tuple[str, str]:
    """(display name, uri) for a search result item — artist appended when known."""
    name = str(item.get("name") or "?")
    artists = item.get("artists") or []
    if artists:
        artist_names = ", ".join(str(a.get("name")) for a in artists if a.get("name"))
        if artist_names:
            name = f"{name} by {artist_names}"
    return name, str(item.get("uri") or "")


_PHONE_NAMES = {"phone", "cellphone", "cell phone", "smartphone", "smart phone", "mobile", "mobile phone", "cell"}
_PHONE_FILLER = {"on", "to", "my", "his", "the", "your", "their", "own"}


def is_phone_target(target: str) -> bool:
    """He named his phone as the place ("my phone", "on the phone"). Exactly that: a room that merely
    has "phone" in its name ("phone booth") is still a room."""
    words = [w for w in re.findall(r"[a-z]+", target.lower()) if w not in _PHONE_FILLER]
    return " ".join(words) in _PHONE_NAMES


def phone_session(attributes: dict, op: str) -> tuple[str, str] | str:
    """(app package, its title) for the one media session [op] should act on, else a plain refusal.

    The phone's sensor carries one `playback_state_<package>` per app with a session. Pause, stop and
    skips act on the app that is playing; resume on the one that is paused. More than one candidate is
    asked about, never guessed."""
    if not isinstance(attributes, dict):
        return "The phone's media reading wasn't in a shape I know, so nothing was sent."
    states = {k[len(_PHONE_STATE_KEY):]: str(v) for k, v in attributes.items()
              if isinstance(k, str) and k.startswith(_PHONE_STATE_KEY) and _PACKAGE.fullmatch(k[len(_PHONE_STATE_KEY):])}
    playing = sorted(p for p, s in states.items() if s in ("Playing", "Buffering"))
    paused = sorted(p for p, s in states.items() if s == "Paused")
    if op == "resume":
        pick = paused if paused else []
        if not pick:
            return ("It's already playing on the phone." if playing
                    else "Nothing is paused on the phone that I can resume.")
    elif op in ("next", "previous", "jump_back", "jump_ahead"):
        pick = playing or paused
        if not pick:
            return "Nothing is playing on the phone right now."
    else:
        pick = playing
        if not pick:
            return "Nothing is playing on the phone right now."
    if len(pick) > 1:
        return f"More than one app has media on the phone ({', '.join(_app_name(p) for p in pick)}); which one?"
    return pick[0], str(attributes.get(f"title_{pick[0]}") or "")


def _reading_age_note(state: dict, now: float | None = None) -> str:
    """' (That reading is N minutes old.)' when the phone's media reading is old, else ''."""
    # last_reported first: Home Assistant moves it whenever the phone reports, changed or not; last_updated only
    # moves when the reading changes, so a long song would look old while the phone is reporting every few seconds.
    stamp = state.get("last_reported") or state.get("last_updated") or state.get("last_changed")
    try:
        at = datetime.fromisoformat(str(stamp))
    except (TypeError, ValueError):
        return ""
    if at.tzinfo is None:
        at = at.replace(tzinfo=timezone.utc)
    age = (now if now is not None else time.time()) - at.timestamp()
    if age < _PHONE_READING_OLD_S:
        return ""
    return (f" (The phone's reading is {int(age // 60)} minutes old, so it may no longer be true: "
            "say what the reading said and how old it is, not what the phone is doing now.)")


def _app_name(package: str) -> str:
    """'com.spotify.music' -> 'spotify': enough to say which app, without a lookup table."""
    parts = [p for p in package.split(".") if p not in ("com", "org", "net", "android", "app", "apps", "music", "google")]
    return (parts[0] if parts else package).replace("_", " ")


def build_music_tool(
    *,
    base_url: str,
    token: str,
    config_entry_id: str,
    players: dict[str, str],
    default_player: str | None = None,
    client: httpx.Client | None = None,
    owner_person_id: str | None = None,
    dj_store=None,
    ma=None,
    phone_notify: str = "",
    phone_media_sensor: str = "",
    phone_spotify_player: str = "",
    phone_spotify_source: str = "",
    sleep=time.sleep,
    accounts: dict[str, tuple[str, str]] | None = None,
    room_of=None,
):
    """Close over the config and return the LangChain tool object.

    players: originating device_id -> that room's Music Assistant media_player
    entity (HA_MUSIC_PLAYERS, same csv format as HA_SATELLITE_MAP). ALSO the
    complete set of speakers this tool may ever drive. default_player catches
    callers with no device_id (text/DM/CLI) — None means those turns get an
    honest "name a speaker" instead of a guess.
    phone_notify / phone_media_sensor: the Home Assistant notify service and media-session sensor
    of his phone. Both set = she may pause, resume, stop and skip what is playing there (target
    "phone"), for him only. Either empty = the phone is not a place she can reach.
    phone_spotify_player / phone_spotify_source: Home Assistant's Spotify player entity and the name his
    phone has in its list of places to play. Both set = she may also START a song, artist, album or
    playlist there, while Spotify on the phone is reachable (it drops off a while after its last use).
    owner_person_id: whose library this is. Reading it back (my_playlists, my_taste) follows D47's
    rule for his own things: him, in a room only he reads. Playing music needs no such check.
    accounts: person_id -> (their Music Assistant username, their Spotify source's instance id). What such a person
    asks for is searched, read and played as that user; everyone else, him included, is untouched. Empty = the tool,
    its description, its arguments and everything it sends are what they were.
    room_of: device_id -> its room's name in Home Assistant, or None (#353: the kitchen speaker's entity id is
    "home_assistant_voice_0925b6_...", so she couldn't say which room it was in, nor find "the kitchen").
    """
    accounts = {str(p): a for p, a in (accounts or {}).items() if str(p) != str(owner_person_id or "")}
    base = base_url.rstrip("/")
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    http = client or httpx.Client(timeout=15.0)
    allowed = sorted(set(players.values()) | ({default_player} if default_player else set()))

    # One entry per kind of thing and per library: "" is his (the house's), else the username it was read as.
    library_cache: dict[tuple[str, str], tuple[float, list[dict]]] = {}
    # A lock for each list, held while it is downloaded: whoever wants the same list waits for that one download, and
    # nobody waits for somebody else's (12/24: one lock for all; a "play" could stand behind the DJ reading 2,200 saved songs).
    library_locks: dict[tuple[str, str], Lock] = {}
    library_locks_lock = Lock()

    def _library_lock(key: tuple[str, str]) -> Lock:
        with library_locks_lock:
            return library_locks.setdefault(key, Lock())

    def _read_again(key: tuple[str, str]) -> None:
        """Forget one list, a download of it that is still running included."""
        with _library_lock(key):
            library_cache.pop(key, None)

    def _own(config: RunnableConfig | None) -> tuple[str, str] | None:
        """(username, instance id) when the one asking has their own Spotify here; None = his library, as always."""
        return None if _from_house(config) else _account(config)

    def _account(config: RunnableConfig | None) -> tuple[str, str] | None:
        return accounts.get(str(identity_from_config(config).get("user_id") or "")) if accounts else None

    def _from_house(config: RunnableConfig | None) -> bool:
        """Someone with their own Spotify said yes to his library for this one."""
        return (((config or {}).get("configurable") or {}).get(_LIBRARY_KEY) == "house"
                and _account(config) is not None)

    def _as(own: tuple[str, str] | None) -> dict:
        """The part of a Music Assistant action that says whom it is for; nothing at all for his."""
        return {"username": own[0]} if own else {}

    def _library(media_type: str, page_size: int, ttl: float = _LIBRARY_TTL,
                 own: tuple[str, str] | None = None) -> list[dict]:
        key = (own[0] if own else "", media_type)
        with _library_lock(key):
            cached = library_cache.get(key)
            if cached is not None and time.monotonic() < cached[0]:
                return cached[1]
            items: list[dict] = []
            offset = 0
            while True:
                response = http.post(
                    f"{base}/api/services/music_assistant/get_library?return_response",
                    headers=headers,
                    json={"config_entry_id": config_entry_id, "media_type": media_type,
                          "limit": page_size, "offset": offset, "order_by": "name", **_as(own)},
                )
                response.raise_for_status()
                data = response.json()
                result = data.get("service_response") if isinstance(data, dict) else None
                page = result.get("items") if isinstance(result, dict) else None
                if not isinstance(page, list) or not all(isinstance(p, dict) for p in page):
                    raise ValueError("invalid library response")
                items.extend(page)
                if len(page) < page_size:
                    break
                offset += len(page)
                if offset >= 10000:
                    raise ValueError("library pagination limit reached")
            library_cache[key] = (time.monotonic() + ttl, items)
            return items

    def _playlists(own: tuple[str, str] | None = None) -> list[dict]:
        return _library("playlist", _LIBRARY_PAGE_SIZE, own=own)

    def _saved(media_type: str, own: tuple[str, str] | None = None) -> list[dict]:
        # ~2,200 saved songs live: five 0.2 s pages, so a longer cache than playlists.
        return _library(media_type, _SAVED_PAGE_SIZE, _SAVED_TTL, own)

    def _liked(playlist: dict) -> bool:
        return _name_key(str(playlist.get("name") or "")).startswith("liked songs")

    # The last comparison that could be made, per account: "" = kept apart, else why theirs can't be used.
    compared: dict[str, str] = {}

    def _own_trouble(own: tuple[str, str]) -> str:
        """"" when this person's own library is there and is theirs alone, else why not (said to them: "your").

        Home Assistant's answers never say which account a library item came from; Music Assistant keeps the two apart
        by who each source is shared with. Every Spotify account brings its own Liked Songs playlist, so a Liked Songs
        that both sides see means one account is open to the other's, and a list with nothing of its own means theirs
        isn't connected. Either way, what would play may be his."""
        try:
            mine = _playlists(own)
        except (httpx.HTTPError, ValueError) as e:
            if (isinstance(e, httpx.HTTPStatusError) and e.response.status_code == 400
                    and "username" in e.response.text.lower()):
                log.warning("music: Music Assistant doesn't know the user of someone's own account")
                return "your own Spotify isn't set up on the house speakers yet."
            log.warning("music: someone's own library couldn't be read (%s)", type(e).__name__)
            return "your own Spotify couldn't be read just now."
        try:
            house = _playlists()
        except (httpx.HTTPError, ValueError) as e:
            # His being down says nothing about theirs. The last comparison stands; without one, his music could be in
            # their list and nobody would know.
            log.warning("music: the house library couldn't be read, to compare someone's own (%s)", type(e).__name__)
            return compared.get(own[0], "Chris's library couldn't be read just now, so I couldn't check that yours "
                                        "is kept apart from it.")
        mine_all, house_all = ({p.get("uri") for p in side} for side in (mine, house))
        both_liked = {p.get("uri") for p in mine if _liked(p)} & house_all
        was = compared.get(own[0])
        if both_liked:
            compared[own[0]] = "your own Spotify isn't kept apart from Chris's on the house speakers yet."
            if was != compared[own[0]]:          # once, not at every ask
                log.error("music: MUSIC ACCOUNTS NOT KEPT APART: %d Liked Songs playlist(s) seen from both sides. Their "
                          "own requests are refused until each Spotify source in Music Assistant is shared only with the "
                          "people it is for (docs/operations/household-spotify.md). The owner's are left alone.",
                          len(both_liked))
        elif mine_all <= house_all:
            compared[own[0]] = "your own Spotify isn't connected to the house speakers yet."
        else:
            compared[own[0]] = ""
            return ""
        # Looked at again next time: connecting an account, or fixing who sees it, shows within a minute or two.
        for side in (own[0], ""):
            _read_again((side, "playlist"))
        return compared[own[0]]

    def _his_playlists() -> list[dict]:
        """His playlists to pick from by name. Someone's source left open to everyone puts theirs in his list, and two
        "Liked Songs" match neither; theirs step aside for his own of the same kind, as long as it can be told which
        is whose (his isn't in their list)."""
        lists = _playlists()
        if not accounts or sum(map(_liked, lists)) < 2:
            return lists
        try:
            theirs = {p.get("uri") for a in accounts.values() for p in _playlists(a)}
        except (httpx.HTTPError, ValueError):
            return lists
        his = [p for p in lists if p.get("uri") not in theirs]
        names = {_name_key(str(p.get("name") or "")) for p in his}
        if not any(_liked(p) for p in his):
            return lists
        return [p for p in lists if p.get("uri") not in theirs
                or not (_liked(p) or _name_key(str(p.get("name") or "")) in names)]

    def _no_play(trouble: str) -> str:
        # His library is no help when it is the one that can't be read.
        return (f"Not done: {trouble} Nothing was played. Say that plainly in a few words."
                + ("" if trouble.startswith("Chris's") else f" {_ASK_HOUSE}"))

    def _theirs(hit, own: tuple[str, str]) -> bool:
        """A search hit this person's account can answer for: never one another account of the same service returned."""
        scheme = str(hit.get("uri") or "").split("://", 1)[0] if isinstance(hit, dict) else ""
        return bool(scheme) and (scheme == own[1] or scheme.split("--", 1)[0] != own[1].split("--", 1)[0])

    def _signed_out(own: tuple[str, str]) -> bool:
        """Does their Spotify answer nothing at all? Asked only after something of theirs didn't work. The minute in
        the words keeps Music Assistant from answering out of its memory of an earlier look."""
        try:
            words = f"love songs {int(time.time() // 60) % 1000}"
            r = http.post(f"{base}/api/services/music_assistant/search?return_response", headers=headers,
                          json={"config_entry_id": config_entry_id, "name": words,
                                "media_type": ["playlist", "track"], "limit": 1, **_as(own)}, timeout=LOOK_TIMEOUT_S)
            r.raise_for_status()
            found = (r.json() or {}).get("service_response") or {}
            return not any(str(h.get("uri") or "").startswith(own[1] + "://")
                           for hits in found.values() if isinstance(hits, list) for h in hits if isinstance(h, dict))
        except (httpx.HTTPError, ValueError, AttributeError):
            return False                # no answer about it is not an answer

    _SIGNED_OUT = "your own Spotify isn't answering; it may need signing in again in Music Assistant."

    def _openable(uri: str, attrs: dict, own: tuple[str, str] | None) -> str:
        """The address of the song that is on, as the one asking can open it, or "" when it can't be found for them.

        A song someone else started carries THEIR account ("spotify--<theirs>://track/x") or their library. Music
        Assistant won't open that for anyone else, and Home Assistant then plays the first thing it finds for the
        address read as a name (source 2.11.1 / 2026.12.2), so it must never be sent. Track ids are the catalogue's,
        the same for everyone."""
        scheme, _, rest = uri.partition("://")
        domain = scheme.split("--", 1)[0]
        if not accounts:
            return uri
        if own and domain == own[1].split("--", 1)[0]:
            return f"{own[1]}://{rest}"
        if not own and scheme in {a[1] for a in accounts.values()}:
            return f"{domain}://{rest}"                 # the plain service: whichever account this user may use
        if scheme == "library":
            try:
                if uri in {t.get("uri") for t in _saved("track", own)}:
                    return uri
                if not own and not any(uri in {t.get("uri") for t in _saved("track", a)} for a in accounts.values()):
                    return uri                          # nobody else's either: as always
            except (httpx.HTTPError, ValueError):
                if not own:
                    return uri
        elif not own or scheme != "spotify_connect":
            return uri                                  # a radio station, a file: not an account's
        title, artist = str(attrs.get("media_title") or ""), f" {_name_key(str(attrs.get('media_artist') or ''))} "
        if not title or not artist.strip():
            return ""
        try:
            r = http.post(f"{base}/api/services/music_assistant/search?return_response", headers=headers,
                          json={"config_entry_id": config_entry_id, "name": f"{title} {artist.strip()}",
                                "media_type": ["track"], "limit": _SEARCH_LIMIT, **_as(own)})
            r.raise_for_status()
            hits = ((r.json() or {}).get("service_response") or {}).get("tracks")
        except (httpx.HTTPError, ValueError, AttributeError):
            return ""
        for hit in hits if isinstance(hits, list) else []:
            if (isinstance(hit, dict) and hit.get("uri") and _name_key(str(hit.get("name") or "")) == _name_key(title)
                    and any(f" {a} " in artist for a in _artist_keys(hit)) and (not own or _theirs(hit, own))):
                return str(hit["uri"])
        return ""

    if dj_store is not None:
        dj_store.saved_tracks = lambda: _saved("track")
        if accounts:
            dj_store.saved_tracks_for = lambda person: _saved("track", accounts[person]) if person in accounts else []

    def _listener(change: str, player: str, *args):
        """dj.py's note of whose music a speaker plays (someone's own is judged by their own saved songs, and what she
        says about it is kept in their thread, not his). None when nobody has an account, or it can't be reached."""
        if dj_store is None or not accounts:
            return None
        from aerys_v2 import dj
        try:
            return getattr(dj, change)(dj_store, player, *args)
        except Exception:
            log.warning("DJ listener unavailable")
            return None

    def _mark_listener(player: str, own: tuple[str, str] | None, config: RunnableConfig | None):
        """Only for what replaces the queue. add_to_queue and play_next leave the mark alone on purpose: a queue is
        whoever's started it, and so is every song put in it."""
        return _listener("set_listener", player, str(identity_from_config(config).get("user_id")) if own else "")

    def _did_not_start(player: str, before, state: dict | None) -> None:
        """The play isn't on: what is still on belongs to whom it did before; a quiet speaker is nobody's."""
        still_on = (state or {}).get("state") in (*_SOUNDING, "paused")
        _listener("put_back", player, before if still_on else None)

    def _mark_command(player):
        if dj_store is not None:
            try:
                dj_store.put("command:" + player, time.time())
            except Exception:
                log.warning("DJ command activity unavailable")

    def _library_read_refusal(config: RunnableConfig, own: tuple[str, str] | None = None) -> str | None:
        from aerys_v2.rooms import NOT_HIM, SHARED, his_private_read

        conf = (config or {}).get("configurable") or {}
        if own:
            # The rule for his, with them in his place: a voice she's sure of, a room only they read.
            verdict = his_private_read(conf.get("identity") or {}, str(conf.get("thread_id") or ""),
                                       str(identity_from_config(config).get("user_id")))
            if verdict is None:
                return None
            if verdict == SHARED:
                return ("Not here: your playlists and taste stay out of rooms others can read. "
                        "Ask me in a DM, or by voice.")
            return "Not done: I'm not sure who is asking, so that library stays private. Ask again, or in a DM."
        verdict = his_private_read(conf.get("identity") or {}, str(conf.get("thread_id") or ""),
                                   owner_person_id)
        if verdict is None:
            return None
        if verdict == SHARED:
            return ("Not here: his playlists and taste stay out of rooms others can read. "
                    "Ask me in a DM, or by voice.")
        if verdict == NOT_HIM:
            return "His library is his: only he can ask me what's in it."
        return "I'm not sure it's him asking, so his library stays private. Ask again, or in a DM."

    def _his_alone(config: RunnableConfig) -> str | None:
        """None when it is him asking; else "not_him" or "unsure". WHO asks is checked first and on its
        own; a shared room is fine for a write (a like reveals nothing). Codex 11/15: checking the room
        first let his id with an unknown voice through wherever the room wasn't private."""
        from aerys_v2.hands_gate import OWNER_ASK, OWNER_TEXT, OWNER_VOICE, asker
        from aerys_v2.rooms import on_his_face

        conf = (config or {}).get("configurable") or {}
        ident = conf.get("identity") or {}
        thread = str(conf.get("thread_id") or "")
        if (not owner_person_id or str(ident.get("user_id") or "") != str(owner_person_id)
                or thread.startswith("kael:")):
            return "not_him"
        who = asker(ident, thread, owner_person_id)
        if who in (OWNER_TEXT, OWNER_VOICE) or (who == OWNER_ASK and (
                on_his_face(ident) or str(ident.get("platform") or "") == "wake")):
            return None
        return "unsure"

    def _his_write_refusal(config: RunnableConfig) -> str | None:
        """D53 writes (likes, library, playlists, shuffle) are his alone."""
        if _own(config):
            return ("Not done: saving to your own Spotify isn't possible from here yet, and nothing went into Chris's. "
                    "The heart in your Spotify app does it.")
        verdict = _his_alone(config)
        if verdict is None:
            return None
        if verdict == "not_him":
            return "Only he can change his music library."
        return "I'm not sure it's him asking, so I didn't change his library. Ask again."

    ma_players: dict[str, str] = {}

    def _ma_player_id(player: str) -> str | None:
        """Music Assistant's id for one of her allowed speakers (MA and HA share the display name)."""
        if player in ma_players:
            return ma_players[player]
        from aerys_v2.tools.music_mcp import parse

        r = http.get(f"{base}/api/states/{player}", headers=headers)
        r.raise_for_status()
        want = _name_key(str((r.json().get("attributes") or {}).get("friendly_name") or ""))
        found = [p for p in parse(ma.call("players_list_players")) or []
                 if isinstance(p, dict) and _name_key(str(p.get("name") or "")) == want and want]
        if len(found) != 1:
            return None
        ma_players[player] = str(found[0].get("player_id") or "")
        return ma_players[player] or None

    def _song_line(item: dict) -> str:
        artists = item.get("artists") or []
        names = [a if isinstance(a, str) else str((a or {}).get("name") or "") for a in artists]
        names = [n for n in names if n]
        return f"{item.get('name') or '?'}" + (f" by {', '.join(names)}" if names else "")

    def _track(query: str, player: str | None) -> tuple[str, str] | str:
        """(uri, "Title by Artist") for the song he named, else the one playing now; or a plain refusal.
        Exact only: a title (or title + artist) that matches one song. Never a near guess, never a like on
        the wrong song."""
        from aerys_v2.tools.music_mcp import parse

        title, artist = query.strip(), ""
        if " by " in title.lower():                          # "Example Song by Example Band"
            cut = title.lower().rindex(" by ")
            title, artist = title[:cut].strip(), title[cut + 4:].strip()
        if not title:
            if player is None:
                return "Tell me which song."
            r = http.get(f"{base}/api/states/{player}", headers=headers)
            r.raise_for_status()
            state = r.json()
            attrs = state.get("attributes") or {}
            title, artist = str(attrs.get("media_title") or ""), str(attrs.get("media_artist") or "")
            uri = str(attrs.get("media_content_id") or "")
            if not title or state.get("state") not in ("playing", "paused"):
                # Codex 11/15: an idle player keeps its last title; "like this" must not like a leftover.
                return f"Nothing is playing on {_friendly(player)}, so tell me which song."
            if "://" in uri and not uri.startswith("spotify_connect://") and state.get("state") == "playing":
                return uri, f"{title}" + (f" by {artist}" if artist else "")
        hits = [h for h in parse(ma.call("library_search_tracks", query=f"{title} {artist}".strip(), limit=10)) or []
                if isinstance(h, dict) and h.get("uri") and str(h.get("uri")).count("://") == 1
                and "/track/" in str(h.get("uri"))]
        # Writes match every word (Codex 11/15: "River" is not "The River"), unlike play's looser rule.
        want = _name_key(title)
        same_title = [h for h in hits if _name_key(str(h.get("name") or "")) == want]
        if artist:
            # Known artist: it must match. Never fall back to another artist's song with the same title.
            same_title = [h for h in same_title
                          if _name_key(artist) in {_name_key(str(a)) for a in h.get("artists") or []}]
        if not same_title:
            who = f" by {artist}" if artist else ""
            return f"I couldn't find exactly \"{title}\"{who}" + ("." if artist else "; tell me the artist too.")
        if len({tuple(sorted(_name_key(str(a)) for a in h.get("artists") or [])) for h in same_title}) > 1:
            return f"There's more than one \"{title}\"; which artist?"
        return str(same_title[0]["uri"]), _song_line(same_title[0])

    def _queue_brief(player: str, items: int) -> dict | None:
        from aerys_v2.tools.music_mcp import parse

        pid = _ma_player_id(player)
        if not pid:
            from aerys_v2.tools.music_mcp import MusicAssistantError
            raise MusicAssistantError(f"couldn't match {_friendly(player)} to a Music Assistant player")
        brief = parse(ma.call("queue_get_active_queue", player_id=pid, include_items=items, items_from_current=True))
        return brief if isinstance(brief, dict) else None

    device_of = {entity: device for device, entity in players.items()}

    def _room(entity: str) -> str:
        """The speaker's room, '' when it isn't known. room_of remembers its answers."""
        return (room_of(device_of[entity]) or "") if room_of and entity in device_of else ""

    def _slug(entity: str) -> str:
        return entity.split(".", 1)[-1].replace("_", " ")

    def _friendly(entity: str) -> str:
        """What to call a speaker aloud: 'kitchen speaker'; its entity's own name when the room isn't known, or for the
        second one of a room ('media_player.office_satellite' -> 'office satellite')."""
        room = _room(entity)
        return f"{room} speaker" if room and _in_room(room)[0] == entity else _slug(entity)

    def _in_room(room: str) -> list[str]:
        """The speakers of a room, its own first: the one that stands first in the settings."""
        return [e for e in dict.fromkeys(players.values()) if _room(e) == room]

    def _rooms_speaker(words: list[str], config: RunnableConfig) -> str:
        """The speaker for "the kitchen", '' when that names no room. A room can hold two (12/31, a speaker and a screen): the
        one he is talking to when he is in that room, else the one that is playing, else the room's own. Never a question."""
        named = " ".join(w for w in words if w not in _ROOM_FILLER)
        there = _in_room(named) if named else []
        if len(there) > 1:
            here = players.get(identity_from_config(config).get("device_id") or "")
            if here in there:
                return here
            playing = [e for e in there if (_speaker(e) or {}).get("state") == "playing"]
            if len(playing) == 1:
                return playing[0]
        return there[0] if there else ""

    def _off_limits(entity: str) -> bool:
        """On his list of things she never changes on her own, under any of its names."""
        from aerys_v2.wakeups import autonomy_blocked

        return any(autonomy_blocked(name) for name in (entity, _slug(entity), _friendly(entity)))

    def _speaker(player: str) -> dict | None:
        """One quick look at a speaker: its state, or None when it can't be read or isn't there."""
        try:
            r = http.get(f"{base}/api/states/{player}", headers=headers, timeout=LOOK_TIMEOUT_S)
            r.raise_for_status()
            state = r.json()
        except (httpx.HTTPError, ValueError):
            return None
        if not isinstance(state, dict) or state.get("state") in (None, "unavailable", "unknown"):
            return None
        return state

    def _moved(state: dict, key: str, since: datetime) -> bool | None:
        """Did this reading change after `since`? None when it doesn't say."""
        try:
            return datetime.fromisoformat(str(state[key]).replace("Z", "+00:00")) >= since - CLOCK_SLACK
        except (KeyError, ValueError, TypeError):
            return None

    def _took(player: str, op: str, since: datetime, item: dict | None = None, kind: str = "") -> tuple[bool, dict | None]:
        """(does the speaker show it, its last reading): looked at after the act, until it shows it or the looks run
        out. For a play, "playing" alone is not enough: the song that was already on would pass for the new one."""
        state, give_up = None, time.monotonic() + _SPEAKER_LOOKS_S
        for wait in _SPEAKER_WAITS_S[op]:
            if time.monotonic() >= give_up:
                break
            if wait:
                sleep(wait)
            state = _speaker(player)
            if state is None or (state["state"] in _SOUNDING) != (op in ("play", "resume")):
                continue
            if op != "play":
                return True, state
            attrs = state.get("attributes") if isinstance(state.get("attributes"), dict) else {}
            title, want = _play_norm(attrs.get("media_title")), _play_norm((item or {}).get("name"))
            if kind == "track" and title and want:
                if want in title or title in want or attrs.get("media_content_id") == (item or {}).get("uri"):
                    return True, state
            elif _moved(state, "last_updated", since) is not False:
                return True, state
        return False, state

    def _shows(player: str, state: dict | None) -> str:
        """What a speaker is doing, in words, for an act it doesn't show."""
        if state is None:
            return f"{_friendly(player)} can't be read (it may be switched off or offline)"
        title = (state.get("attributes") or {}).get("media_title") if state["state"] == "playing" else None
        return f"{_friendly(player)} shows {state['state']}" + (f' "{title}"' if title else "")

    def _playing_now(besides: str = "") -> list[str]:
        """Which of the speakers she may work are playing."""
        return [e for e in allowed if e != besides and (_speaker(e) or {}).get("state") == "playing"]

    def _maybe(e: Exception, what: str) -> str:
        """An act that left and got no answer: never a failure, never a yes."""
        return (f"{MAY_HAVE_GONE} to Home Assistant broke ({type(e).__name__}) after {what} was sent, so it may or may "
                "not have happened. Say that, and don't send it again unasked.")

    def _failed(e: Exception, what: str) -> str:
        """The words turns.py records as a failure (12/24)."""
        who = "Home" if isinstance(e, httpx.HTTPError) else "Music"
        return f"{what[:1].upper()}{what[1:]} FAILED — {who} Assistant said: {e}."

    def _unread(e: Exception, what: str) -> str:
        return _failed(e, f"couldn't read {what}: that")

    def _not_done(e: Exception, what: str) -> str:
        """A write to Home Assistant that broke: a failure, or a maybe when it may have gone."""
        return _maybe(e, what) if may_have_gone(e) else _failed(e, what)

    def _resolve_target(target: str, config: RunnableConfig, quieting: bool = False) -> str:
        """Player entity for this turn, or an honest error string (callers
        distinguish by the 'media_player.' prefix)."""
        want = target.strip().lower()
        if want:
            # Named target: every word must appear in the entity id (slug match —
            # "living room" -> media_player.living_room_*). The map is the allowlist,
            # so an unknown name lists what exists instead of guessing.
            words = [w for w in want.replace(".", " ").split() if w]
            if room := _rooms_speaker(words, config):
                return room
            matches = [
                e for e in allowed
                if all(w in e.lower().replace("_", " ") for w in words)
            ]
            if not matches:         # no entity id says it: the room it stands in ("in the kitchen")
                named = [w for w in words if w not in _ROOM_FILLER]
                matches = [e for e in allowed if named and set(named) <= set(_room(e).split())]
            if len(matches) == 1:
                return matches[0]
            options = ", ".join(_friendly(e) for e in allowed) or "(none configured)"
            if not matches:
                return (
                    f"I don't have a speaker called '{target}'. "
                    f"Speakers I can play on: {options}."
                )
            return (
                f"'{target}' matches more than one speaker "
                f"({', '.join(_friendly(m) for m in matches)}) — which one?"
            )
        device_id = identity_from_config(config).get("device_id")
        if device_id and device_id in players:
            return players[device_id]
        if quieting:
            # No room to go by (a wake-up, a typed message): stop the one allowed speaker that is
            # actually playing. 11/15: the stop was meant for the bedroom satellite, not the default.
            playing = _playing_now()
            if len(playing) == 1:
                return playing[0]
            if len(playing) > 1:
                return ("Music is playing on more than one speaker "
                        f"({', '.join(_friendly(e) for e in playing)}); which one?")
        if default_player:
            return default_player
        options = ", ".join(_friendly(e) for e in allowed) or "(none configured)"
        return (
            "I can't tell which room you're in from here, and no default speaker "
            f"is configured — name one of: {options}."
        )

    def _what_to_play(query: str, media_type: str, config: RunnableConfig):
        """(what he asked for, the candidates to try in order, NO_LIBRARY or "") for a play request: his own library
        first, then search. A plain string when there is nothing to try (said to her as it is)."""
        what = query.strip()
        if not what:
            return "Tell me what to play — an artist, song, album, or playlist name."
        wanted = media_type.strip().lower()
        results = saved = None
        no_library = ""
        # The household tier (owner 12/05 20:57) plays from the public catalog only: a voice nobody could place never
        # reaches his library, not even by playing from it ("my favorites" would name and play his playlist).
        from aerys_v2.state import HOUSEHOLD_VOICE_ID

        library_ok = str(identity_from_config(config).get("user_id") or "") != HOUSEHOLD_VOICE_ID
        own = _own(config)
        if own and (trouble := _own_trouble(own)):
            return _no_play(trouble)
        try:
            # A library outage must not disable the existing global search.
            if not library_ok:
                pass
            elif wanted in {"", "playlist"}:
                hit = _library_match(what, _playlists(own) if own else _his_playlists())
                if hit:
                    results = {"playlists": [hit]}
            if library_ok and results is None and wanted in {"", "track", "artist"}:
                tracks = _saved("track", own)
                artists = _saved("artist", own) if wanted != "track" else []
                if wanted != "track":                     # an artist he only has songs of counts too (T-21)
                    artists = artists + _artists_of(tracks, artists)
                saved = _saved_match(what, tracks if wanted != "artist" else [], artists)
        except (httpx.HTTPError, ValueError) as e:
            if own:
                log.warning("music: someone's own library couldn't be read (%s)", type(e).__name__)
                return _no_play("your own Spotify couldn't be read just now.")
            log.warning("music: his library couldn't be read (%s); searching the public catalogue", type(e).__name__)
            results = saved = None
            no_library = NO_LIBRARY
        if saved:
            # Exact spelling is his; "sounds the same" is his only when he SAID it (voice can't spell).
            # A typed ask keeps its spelling: a near saved name still yields to an exact catalog one.
            conf = (config or {}).get("configurable") or {}
            voice = is_voice_turn(identity_from_config(config), conf.get("thread_id", ""))
            trusted = saved[2] == "exact" or (saved[2] == "sounds" and voice)
            saved = (saved[0], saved[1], trusted)
        if results is None and saved and saved[2]:
            results = {_TYPE_TO_CATEGORY[saved[1]]: [saved[0]]}
        if results is None:
            try:
                r = http.post(
                    f"{base}/api/services/music_assistant/search?return_response",
                    headers=headers,
                    json={
                        "config_entry_id": config_entry_id,
                        "name": what,
                        "limit": _SEARCH_LIMIT,
                        **_as(own),
                    },
                )
                r.raise_for_status()
                results = (r.json() or {}).get("service_response") or {}
            except (httpx.HTTPError, ValueError) as e:
                if not saved:
                    return f"Searching for music FAILED — Home Assistant said: {e}. Nothing was played."
                results = {}
        if own:
            results = {category: [hit for hit in hits if _theirs(hit, own)]
                       for category, hits in (results or {}).items() if isinstance(hits, list)}
        if not library_ok:
            # Music Assistant's search covers his library as well as the providers (Codex 12/05 r2): for the household
            # tier keep only hits a public catalog returned, by URI, plus the library copy of an artist, album or track
            # named exactly what was asked (_household_hit). Anything else from the library, or with no URI to tell by,
            # is dropped (fail closed), so neither its name nor its address reaches the reply or play_media.
            results = {category: [hit for hit in (hits or []) if _household_hit(hit, category, what)]
                       for category, hits in (results or {}).items() if isinstance(hits, list)}

        if wanted and wanted in _TYPE_TO_CATEGORY:
            order = ((_TYPE_TO_CATEGORY[wanted], wanted),)
        else:
            order = _CATEGORY_ORDER
        spotify_exact: list[tuple[dict, str]] = []
        if saved and not saved[2]:
            # A near name of his ("Imagined") yields to the exact name he said, if search has one it can
            # play ("Imagine": same categories, same name rule, any rank); otherwise his own saved song is
            # the better reading of a misheard ask.
            spotify_exact = [(hit, singular) for category, singular in order
                             for hit in (results.get(category) or [])
                             if isinstance(hit, dict) and _play_norm(hit.get("name")) == _play_norm(what)]
            if not spotify_exact:
                results = {_TYPE_TO_CATEGORY[saved[1]]: [saved[0]]}
        # Candidates in preference order. 2026-09-19 (bedroom, "play music from
        # Lilith Max"): the first TRACK hit won over the ARTIST the owner named,
        # radio mode asked Music Assistant for an "Endless Mix" the Spotify
        # provider could not fill, and the play failed with nothing to fall back
        # to. Two fixes: a result whose NAME is what the user said is promoted to
        # the front of the line whatever its category, and a failed play tries
        # the same item without radio mode, then the next candidate, before
        # giving up honestly.
        candidates: list[tuple[dict, str]] = []
        for category, singular in order:
            for hit in (results.get(category) or [])[:3]:
                candidates.append((hit, singular))
        exact = [c for c in candidates if _play_norm(c[0].get("name")) == _play_norm(what)]
        others = [c for c in candidates if c not in exact]
        # A yield (D52) puts the exact names first, then his near saved song, then the usual line,
        # so a failed exact play still falls through like any other ask.
        first = spotify_exact + ([(saved[0], saved[1])] if spotify_exact and saved else [])
        candidates = first + [c for c in exact + others if c not in first]
        if not candidates and own and _signed_out(own):
            return _no_play(_SIGNED_OUT)
        if not candidates:
            return (f"I couldn't find anything matching '{what}' on Spotify."
                    + (" His library couldn't be read just now, so it wasn't looked for there." if no_library else ""))
        return what, candidates, no_library

    def _speaker_named(target: str) -> str | None:
        """The speaker whose whole name IS what he said (or its entity id), else None: 'headphones' or
        'phone booth' never takes a plain 'phone'."""
        said = " ".join(re.findall(r"[a-z0-9]+", target.lower().replace("media_player.", " ")))
        found = [e for e in allowed if said and said in (_slug(e).lower(), _friendly(e).lower())]
        return found[0] if len(found) == 1 else None

    def _artist_keys(item: dict) -> set:
        """The artists an item really names: non-empty strings only (a missing name matches nobody)."""
        out = set()
        for a in item.get("artists") or []:
            n = a.get("name") if isinstance(a, dict) else a
            if isinstance(n, str) and n.strip():
                out.add(_name_key(n))
        out.discard("")
        return out

    def _spotify_player(timeout: float | None = None) -> dict | None:
        r = http.get(f"{base}/api/states/{phone_spotify_player}", headers=headers,
                     **({"timeout": timeout} if timeout is not None else {}))
        r.raise_for_status()
        state = r.json()
        return state if isinstance(state, dict) else None

    def _within(fn, seconds: float):
        """fn()'s result if it comes within `seconds`, else None (a late or failed answer is dropped)."""
        box: dict = {}

        def work():
            try:
                box["out"] = fn()
            except Exception:
                pass

        worker = threading.Thread(target=work, daemon=True, name="phone-confirm")
        worker.start()
        worker.join(max(0.0, seconds))
        return box.get("out")

    def _spotify_link(item: dict, kind: str) -> str:
        """spotify:<kind>:<id> for something search found. One of his library items carries no Spotify id
        here, so it is looked up by its exact name (and, for a song, its artist): never a near match."""
        m = _SPOTIFY_URI.fullmatch(str(item.get("uri") or ""))
        if m and m.group(1) == kind:
            return f"spotify:{kind}:{m.group(2)}"
        if not str(item.get("uri") or "").startswith("library://") or kind not in ("track", "artist", "album"):
            return ""
        name = str(item.get("name") or "").strip()
        mine = _artist_keys(item)
        if not name or (kind != "artist" and not mine):
            return ""                     # without an artist to match, a same-titled song could be anyone's
        r = http.post(f"{base}/api/services/music_assistant/search?return_response", headers=headers,
                      json={"config_entry_id": config_entry_id, "name": name, "media_type": kind, "limit": _SEARCH_LIMIT})
        r.raise_for_status()
        data = r.json()
        found = data.get("service_response") if isinstance(data, dict) else None
        hits = found.get(_TYPE_TO_CATEGORY[kind]) if isinstance(found, dict) else None
        for hit in hits if isinstance(hits, list) else []:
            if not isinstance(hit, dict) or _name_key(str(hit.get("name") or "")) != _name_key(name):
                continue
            if kind != "artist" and not (mine & _artist_keys(hit)):
                continue
            m = _SPOTIFY_URI.fullmatch(str(hit.get("uri") or ""))
            if m and m.group(1) == kind:
                return f"spotify:{kind}:{m.group(2)}"
        return ""

    def _phone_play(query: str, media_type: str, config: RunnableConfig) -> str:
        """Start what he asked for on his phone through Spotify. Only while Spotify lists the phone as a place
        to play; otherwise she says so, and nothing is sent. Whatever comes back in a shape nobody expected
        ends as a plain sentence, never an exception (that would end her turn)."""
        sent: list = []            # names Home Assistant accepted a play for
        tried: list = []           # names a play was attempted for (accepted or not known)
        try:
            return _phone_play_inner(query, media_type, config, sent, tried)
        except Exception as e:
            log.warning("music: starting on the phone failed (%s)", type(e).__name__)
            if sent:
                return (f"{SENT_UNCONFIRMED_PREFIX} sent {sent[-1]} to his phone, but I couldn't check that it started "
                        f"({type(e).__name__}). Say it was sent, not that it's playing.")
            if tried:
                return _UNSURE.format(name=tried[-1], why=type(e).__name__)
            return f"Starting music on his phone didn't work ({type(e).__name__}). Nothing was sent."

    _UNSURE = ("I tried to start {name} on his phone, but couldn't tell whether it went through ({why}). "
               "Say that plainly; don't say it's playing, and don't say nothing happened.")

    def _phone_play_inner(query: str, media_type: str, config: RunnableConfig, sent: list, tried: list) -> str:
        try:
            player = _spotify_player()
        except (httpx.HTTPError, ValueError) as e:
            return _failed(e, "I couldn't reach Spotify's player, so nothing was sent: that")
        before = (player or {}).get("attributes") if isinstance((player or {}).get("attributes"), dict) else {}
        sources = before.get("source_list")
        # What Spotify had on before she asked, wherever it was and playing or not: picking the phone can
        # carry that old song over, and it must never pass for the new one.
        was = str(before.get("media_content_id") or "")
        if not isinstance(sources, list) or phone_spotify_source not in sources:
            return ("His phone isn't reachable for Spotify right now (it drops off a while after Spotify was "
                    "last used there). Ask him to open Spotify on his phone, then ask again. Nothing was sent.")
        found = _what_to_play(query, media_type, config)
        if isinstance(found, str):
            return found
        what, candidates, no_library = found
        lead = f"{no_library} " if no_library else ""
        last_error = ""
        for item, kind in candidates[:4]:
            if kind not in _PHONE_PLAY_TYPES or not isinstance(item, dict):
                continue
            name = str(item.get("name") or "?")
            artists = [n.strip() for n in ((a.get("name") if isinstance(a, dict) else a) for a in item.get("artists") or [])
                       if isinstance(n, str) and n.strip()]
            if artists:
                name += " by " + ", ".join(artists)
            try:
                link = _spotify_link(item, kind)
                if not link:
                    continue
                r = http.post(f"{base}/api/services/media_player/select_source", headers=headers,
                              json={"entity_id": phone_spotify_player, "source": phone_spotify_source})
                r.raise_for_status()
            except (httpx.HTTPError, ValueError) as e:
                last_error = str(e)
                continue
            tried.append(name)
            try:
                r = http.post(f"{base}/api/services/media_player/play_media", headers=headers,
                              json={"entity_id": phone_spotify_player, "media_content_id": link,
                                    "media_content_type": _PHONE_PLAY_TYPES[kind]})
            except httpx.HTTPError as e:
                # No answer at all: it may have gone through. Never a second song on top of a maybe.
                return _UNSURE.format(name=name, why=type(e).__name__)
            if r.status_code >= 500 or r.status_code < 200 or 300 <= r.status_code < 400:
                # A server error can come after Spotify already took it (a timeout upstream), and an answer
                # that is neither yes nor a refusal (a redirect) settles nothing: a maybe.
                return _UNSURE.format(name=name, why=f"HTTP {r.status_code}")
            if r.status_code >= 400:
                last_error = f"HTTP {r.status_code}"           # refused before anything ran: try the next
                tried.pop()
                continue
            sent.append(name)
            # Sent is not playing: Spotify itself has to say it started on the phone.
            give_up = time.monotonic() + _PHONE_CONFIRM_S
            for _ in range(_PHONE_CONFIRM_TRIES):
                left = give_up - time.monotonic()
                if left <= 0.5:
                    break
                sleep(min(1.0, left))
                left = give_up - time.monotonic()
                if left <= 0.2:
                    break
                now = _within(lambda: _spotify_player(timeout=min(3.0, left)), left)   # never past the budget
                if not isinstance(now, dict):
                    continue
                attrs = now.get("attributes") if isinstance(now.get("attributes"), dict) else {}
                on_now = str(attrs.get("media_content_id") or "")
                # Playing on the phone is not enough: it has to be THIS, not the song that was already on.
                this = on_now == link if kind == "track" else bool(on_now) and on_now != was
                if now.get("state") == "playing" and attrs.get("source") == phone_spotify_source and this:
                    return (f"{lead}{WRITE_OK_PREFIX} playing {name} on his phone. "
                            "Keep the confirmation to a few words; no explanation, offers or questions.")
            return (f"{SENT_UNCONFIRMED_PREFIX} sent {name} to his phone, but Spotify hasn't said it started yet. "
                    "Say it was sent, not that it's playing.")
        if last_error:
            return f"Starting music on his phone FAILED — Home Assistant said: {last_error}."
        return (f"I couldn't find '{what}' as something Spotify can start on his phone (a song, artist, album "
                "or a public playlist; his own playlists don't work there yet). Nothing was sent.")

    def _phone(op: str, config: RunnableConfig, query: str = "", media_type: str = "") -> str:
        """Pause/resume/stop/skip on his phone, whatever app is playing. His alone; never a guess."""
        if not (phone_notify and phone_media_sensor):
            return "I can't reach his phone's media from here."
        can_start = bool(phone_spotify_player and phone_spotify_source)
        if op not in _PHONE_OPS and not (op == "play" and can_start):
            return ("On the phone I can " + ("start music, and " if can_start else "") +
                    "pause, resume, stop and skip what's playing, and jump back or ahead a little. Nothing else works on the phone"
                    + ("." if can_start else ", and I can't start a song there."))
        ident = identity_from_config(config)
        if ident.get("unattended") or str(ident.get("platform") or "").strip().lower() == "wake":
            return "Not done: controlling his phone needs him asking."     # never on her own wake-up
        verdict = _his_alone(config)
        if verdict == "not_him":
            return "Only he can control his phone."
        if verdict is not None:
            return "I'm not sure it's him asking, so I left his phone alone. Ask again."
        if op == "play":
            return _phone_play(query, media_type, config)
        try:
            r = http.get(f"{base}/api/states/{phone_media_sensor}", headers=headers)
            r.raise_for_status()
            state = r.json()
        except (httpx.HTTPError, ValueError) as e:
            return _failed(e, "I couldn't read the phone's media, so nothing was sent: that")
        if not isinstance(state, dict) or state.get("state") in (None, "unavailable", "unknown"):
            return "I can't see anything playing on the phone right now, so nothing was sent."
        found = phone_session(state.get("attributes"), op)
        if isinstance(found, str):
            # She is about to do nothing because of what the phone's reading says. If that reading is old,
            # say so: it may no longer be true, and she must not pass it on as what is happening now.
            # (Not when the reading could not be understood at all: there is nothing to date.)
            return found + (_reading_age_note(state) if isinstance(state.get("attributes"), dict) else "")
        package, title = found
        try:
            r = http.post(
                f"{base}/api/services/notify/{phone_notify}",
                headers=headers,
                json={"message": "command_media",
                      "data": {"media_command": _PHONE_OPS[op], "media_package_name": package}},
            )
            r.raise_for_status()
        except httpx.HTTPError as e:
            return _not_done(e, f"the {op} on the phone")
        about = f" ({_app_name(package)}" + (f": {title}" if title and op in ("pause", "resume", "stop") else "") + ")"
        # A push to the phone: Home Assistant accepted it, the phone hasn't confirmed anything. For a pause,
        # resume or stop, read the phone again until its own reading shows the change, and say which it was.
        want = _PHONE_SETTLED.get(op)
        if want is None:                    # a skip: the reading has no before and after worth trusting
            return f"{WRITE_OK_PREFIX} {op} sent to his phone{about}. It usually lands in a second or two."
        seen = ""                           # what the LAST look showed; "" when the last look could not read it
        give_up = time.monotonic() + _PHONE_SEEN_BUDGET_S
        for _ in range(_PHONE_SEEN_TRIES):
            sleep(_PHONE_SEEN_STEP_S)
            left = give_up - time.monotonic()
            if left <= 0:
                break
            seen = ""
            try:
                r = http.get(f"{base}/api/states/{phone_media_sensor}", headers=headers, timeout=min(1.5, left))
                r.raise_for_status()
                now = r.json()
            except (httpx.HTTPError, ValueError):
                continue
            # A reading that has gone away (the phone off the network, the app reloading) says nothing about
            # what the phone is doing: it is not a confirmation, of a pause or a stop least of all.
            if (not isinstance(now, dict) or now.get("state") in (None, "unavailable", "unknown")
                    or not isinstance(now.get("attributes"), dict)):
                continue
            seen = str(now["attributes"].get(f"{_PHONE_STATE_KEY}{package}") or "None")
            if seen in want:
                return (f"{WRITE_OK_PREFIX} {op} sent to his phone{about}, and the phone's own reading now "
                        f"shows it: {_app_name(package)} is {seen.lower() if seen != 'None' else 'no longer in a session'}.")
        still = f"still shows {_app_name(package)} as {seen.lower()}" if seen else "could not be read"
        return (f"{SENT_UNCONFIRMED_PREFIX} {op} sent to his phone{about}, but a few seconds later the phone's "
                f"reading {still}. I can't confirm it took effect; say that, not that it worked.")

    @tool
    def music(
        operation: str,
        query: str = "",
        media_type: str = "",
        target: str = "",
        playlist: str = "",
        config: RunnableConfig = None,
    ) -> str:
        """Play and control music on the speaker that heard the request.

        CALL THIS TOOL whenever the user asks to play music, a song, an artist,
        an album, or a playlist ("play some daft punk", "put on my focus
        playlist", "play one more time"), or to pause/resume/skip/stop music or
        change the volume ("pause the music", "next song", "volume 40").

        play: his own library first (playlists, then saved songs and artists,
            forgiving of misheard words), then Spotify search. Pass just the name;
            drop "from my list" / "from my liked songs".
        dj: query on|off; owner only. Off lasts until 06:00 local.
        like: save a song to his favorites (query = the song; empty = the one playing).
        recently_played: what he's played lately (his private rooms only).
        queue: the songs coming up on this speaker (Music Assistant's queue).
        add_to_playlist: add a song (query; empty = the one playing) to the playlist named in playlist.
        Making a new playlist and adding a song to his library aren't possible through Music
            Assistant right now: say so; like and add_to_playlist (one he already has) do work.
        my_playlists: list library playlist names; optional query filters names.
        my_taste: read his library at a glance (top saved artists, playlists).
        play_next: resolve query like play and queue it next, without interrupting.
        add_to_queue: resolve query like play and append it to the queue.
        up_next: read the next item (HA exposes only one upcoming item).
        more_like_this: start similar-track radio from the track playing now.
        shuffle: query must be on or off.
        repeat: query must be off, one, or all.
        pause: pause playback.
        resume: resume playback.
        stop: stop playback.
        next: skip to the next track.
        previous: return to the previous track.
        volume: query is a level from 0 to 100.
        now_playing: read the current track and volume. When they ask what they're listening to
            without naming a speaker, also read their phone's media session sensor (search_entities
            'media session' for its id, then home_control get_state): the title, who it's by and which
            app. If nothing is playing anywhere, say that.
        His phone: target="phone" with pause, resume, stop, next or previous controls
            whatever app is playing there, an audiobook in Audible too (owner only): a book goes
            on with resume, never play, and jump_back or jump_ahead goes a little back or ahead in
            it ("go back a bit in my book"); play with target="phone" starts a song,
            artist or album there through Spotify. Nothing else works on the phone.

        Call for music requests. query is the user's name/artist/song/playlist.
        media_type optionally specifies track, artist, album, playlist, radio,
        audiobook or podcast for play/play_next/add_to_queue. Leave it empty
        unless explicit. target overrides the speaker ONLY if a room is named;
        otherwise leave empty and NEVER ask which speaker.
        "Play X then keep going with my liked songs": play X, then add_to_queue
        with query="my liked songs". Pick for a mood from my_playlists first.
        On the owner side only, use remember when the owner loves or hates a
        song, artist or kind of music, or skips the same thing twice. You may
        write your own DJ skill using the live skills tools as you learn.
        After music starts, name it in a few words of your own; vary the wording.
        At most one short sentence, no explaining, no offers, no questions;
        any question waits until the user asks. Never claim a change unless
        the tool reply confirms it. "Sent, not confirmed" and "MAY HAVE GONE" are
        said as they are, in as many words as that takes.
        """
        op = operation.strip().lower().replace(" ", "_")

        # His phone is decided first, before any other handler can read or change anything. A
        # configured speaker with that name stays a speaker.
        exact_speaker = None
        if is_phone_target(target):
            speaker = _speaker_named(target)
            if speaker is None:
                return _phone(op, config, query, media_type)
            exact_speaker = speaker            # already resolved: never looked up by name again

        if op == "dj":
            refusal = _library_read_refusal(config)
            if refusal:
                return refusal
            if identity_from_config(config).get("unattended"):
                return "Not done: DJ controls need the owner present."
            if query.strip().lower() not in {"on", "off"}:
                return "Use query on or off for DJ breaks."
            if dj_store is None:
                return "DJ controls are unavailable."
            from aerys_v2.dj import set_enabled
            try:
                return set_enabled(dj_store, query.strip().lower() == "on")
            except Exception:
                return "DJ control failed; the setting was not confirmed."

        own = _own(config)
        if own and op in ("recently_played", "queue"):
            # Music Assistant's own connection signs in as one user, his: it can only ever read back his listening.
            return ("Not done: what you've played, or a whole queue, can't be read back for you from here yet. "
                    "up_next reads the next song.")
        if op in ("my_playlists", "my_taste", "recently_played", "queue"):
            refusal = _library_read_refusal(config, own)
            if refusal:
                return refusal

        if op in ("like", "add_to_library", "recently_played", "queue", "new_playlist", "add_to_playlist") and ma is None:
            return "That needs Music Assistant's connection, which isn't set up."

        if op in ("like", "add_to_library", "new_playlist", "add_to_playlist"):
            refusal = _his_write_refusal(config)
            if refusal:
                return refusal

        if op == "recently_played":
            from aerys_v2.tools.music_mcp import MusicAssistantError, parse
            try:
                items = parse(ma.call("metadata_recently_played", limit=10)) or []
            except MusicAssistantError as e:
                return _unread(e, "what he's played lately")
            lines = [_song_line(i) for i in items if isinstance(i, dict) and "/track/" in str(i.get("uri") or "")]
            return "Recently played:\n" + "\n".join(lines) if lines else "Nothing played recently."

        if op == "new_playlist":
            from aerys_v2.tools.music_mcp import MusicAssistantError
            name = query.strip()
            if not name:
                return "Tell me what to call the playlist."
            try:
                ma.call("playlists_create_playlist", name=name)
            except MusicAssistantError as e:
                return f"Making the playlist FAILED — Music Assistant said: {e}."
            _read_again(("", "playlist"))    # so add_to_playlist finds it right away
            return f"{WRITE_OK_PREFIX} made the playlist {name}."

        if own and op in ("my_playlists", "my_taste") and (trouble := _own_trouble(own)):
            return f"Not done: {trouble} So there's nothing of yours to read back; say that plainly."
        if own and op == "more_like_this" and (trouble := _own_trouble(own)):
            return _no_play(trouble)

        if op == "my_playlists":
            try:
                items = _playlists(own)
            except (httpx.HTTPError, ValueError) as e:
                return _unread(e, "your playlists")
            names = [str(p.get("name") or "?") for p in items
                     if _name_key(query) in _name_key(str(p.get("name") or ""))]
            return "Your playlists:\n" + "\n".join(names) if names else "No matching library playlists."

        if op == "my_taste":
            try:
                tracks, playlists = _saved("track", own), _playlists(own)
            except (httpx.HTTPError, ValueError) as e:
                return _unread(e, "your library" if own else "his library")
            counts: dict[str, int] = {}
            for t in tracks:
                for a in t.get("artists") or []:
                    if a.get("name"):
                        counts[str(a["name"])] = counts.get(str(a["name"]), 0) + 1
            top = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:_TASTE_TOP]
            return (f"{'Your own' if own else 'His'} library: {len(tracks)} saved songs, {len(playlists)} playlists.\n"
                    "Most-saved artists: " + (", ".join(f"{n} ({c})" for n, c in top) or "none") + ".\n"
                    "Playlists: " + (", ".join(str(p.get("name")) for p in playlists[:_TASTE_PLAYLISTS]) or "none")
                    + (" …" if len(playlists) > _TASTE_PLAYLISTS else "") + ".")

        player = exact_speaker or _resolve_target(target, config, quieting=op in ("pause", "stop"))
        if not player.startswith("media_player."):
            return player  # honest resolution error, relayed as-is
        # D54 (Codex 11/15): a run he isn't in never changes a speaker on his autonomy blocklist, checked on
        # the speaker the target RESOLVED to (named, or picked because it was the one playing).
        from aerys_v2.wakeups import NOT_ON_ITS_OWN, autonomous, house_write

        if (autonomous(identity_from_config(config)) and house_write("music", {"operation": op})
                and _off_limits(player)):
            return NOT_ON_ITS_OWN

        if op in ("like", "add_to_library", "add_to_playlist"):
            from aerys_v2.tools.music_mcp import MusicAssistantError
            try:
                found = _track(query, player)
                if isinstance(found, str):
                    return found
                uri, song = found
                if op == "add_to_playlist":
                    # A write needs one EXACT playlist name (Codex 11/15: "Road Trip 2026" must never land
                    # in "Road Trip 2025"); play's forgiving match is for listening, not for changing.
                    named = [p for p in _playlists() if p.get("uri") and playlist.strip()
                             and _name_key(str(p.get("name") or "")) == _name_key(playlist)]
                    target_list = named[0] if len(named) == 1 else None
                    if not target_list:
                        return f"I couldn't find a playlist called \"{playlist}\" exactly."
                    ma.call("playlists_add_track", playlist_id=str(target_list["uri"]), track_uri=uri)
                    return f"{WRITE_OK_PREFIX} added {song} to {target_list.get('name')}."
                ma.call("media_add_to_favorites" if op == "like" else "media_add_to_library", uri=uri)
            except (MusicAssistantError, httpx.HTTPError, ValueError) as e:
                return _failed(e, "that didn't save: it")
            return f"{WRITE_OK_PREFIX} {'liked' if op == 'like' else 'added to his library:'} {song}."

        if op == "queue":
            from aerys_v2.tools.music_mcp import MusicAssistantError
            try:
                brief = _queue_brief(player, 10)
            except (MusicAssistantError, httpx.HTTPError, ValueError) as e:
                return _unread(e, "the queue")
            items = (brief or {}).get("items") or []
            names = [_song_line(i.get("media_item") or i) if isinstance(i, dict) else str(i) for i in items]
            if not names:
                return (f"Nothing is queued on {_friendly(player)} through Music Assistant "
                        "(music from the Spotify app plays outside her queue).")
            return f"Queue on {_friendly(player)}:\n" + "\n".join(names)

        # ---- transport controls (plain media_player services) ----------------
        if op in _TRANSPORT_OPS:
            named = bool(exact_speaker or target.strip())
            while True:
                if op in {"next", "previous", "resume"}:
                    _mark_command(player)
                since, no_answer = datetime.now(timezone.utc), None
                try:
                    r = http.post(
                        f"{base}/api/services/media_player/{_TRANSPORT_OPS[op]}",
                        headers=headers,
                        json={"entity_id": player},
                    )
                    r.raise_for_status()
                except httpx.HTTPError as e:
                    if op not in _SPEAKER_WAITS_S or not may_have_gone(e):
                        return _not_done(e, f"the {op} on {_friendly(player)}")
                    no_answer = e
                if op in {"next", "previous", "resume"}:
                    _mark_command(player)
                if op not in _SPEAKER_WAITS_S:
                    return f"{WRITE_OK_PREFIX} {op} sent to {_friendly(player)}."
                # 12/24: a 200 is not a stopped speaker; look at it.
                took, state = _took(player, op, since)
                if not took:
                    if no_answer is not None:
                        return _maybe(no_answer, f"the {op}") + f" Right now {_shows(player, state)}."
                    return (f"{SENT_UNCONFIRMED_PREFIX} {op} sent, but {_shows(player, state)}. Say that, not that it "
                            "worked.")
                if op == "resume" or _moved(state, "last_changed", since - _JUST_QUIET) is not False:
                    if op == "resume":
                        _listener("resume_listener", player)
                    return f"{WRITE_OK_PREFIX} {op} sent to {_friendly(player)}."
                # This speaker was quiet before the stop, so it stopped nothing: the music he hears is elsewhere
                # (the room that asked is a guess; a speaker he named is not).
                playing = [] if named else _playing_now(besides=player)
                if not playing:
                    return (f"{NOOP_OK_PREFIX} nothing was playing on {_friendly(player)}"
                            + ("." if named else " or any other speaker."))
                if len(playing) > 1:
                    return (f"Nothing was playing on {_friendly(player)}. Music is playing on more than one other speaker "
                            f"({', '.join(_friendly(e) for e in playing)}); which one?")
                player, named = playing[0], True
                if autonomous(identity_from_config(config)) and _off_limits(player):
                    return NOT_ON_ITS_OWN

        if op == "volume":
            raw = query.strip().rstrip("%")
            try:
                level = int(float(raw))
            except ValueError:
                return (
                    "For volume, pass the level 0-100 in query — e.g. "
                    'operation="volume", query="40".'
                )
            level = max(0, min(100, level))
            try:
                r = http.post(
                    f"{base}/api/services/media_player/volume_set",
                    headers=headers,
                    json={"entity_id": player, "volume_level": level / 100},
                )
                r.raise_for_status()
            except httpx.HTTPError as e:
                return _not_done(e, f"setting volume on {_friendly(player)}")
            return f"{WRITE_OK_PREFIX} volume on {_friendly(player)} set to {level}%."

        if op in {"shuffle", "repeat"}:
            value = query.strip().lower()
            valid = {"on", "off"} if op == "shuffle" else {"off", "one", "all"}
            if value not in valid:
                return f"For {op}, query must be {'|'.join(sorted(valid))}."
            if ma is not None:
                # 11/14: HA refuses media_player.shuffle_set on the office player; Music Assistant's own
                # queue control works. No queue (the Spotify app is playing) is said plainly.
                from aerys_v2.tools.music_mcp import MusicAssistantError
                try:
                    brief = _queue_brief(player, 0)
                    if not brief or not brief.get("queue_id"):
                        return (f"Nothing is playing through Music Assistant on {_friendly(player)}; "
                                f"if it's the Spotify app, {op} is in the app.")
                    if op == "shuffle":
                        ma.call("queue_set_shuffle", queue_id=str(brief["queue_id"]), enabled=value == "on")
                    else:
                        ma.call("queue_set_repeat", queue_id=str(brief["queue_id"]), repeat_mode=value)
                except (MusicAssistantError, httpx.HTTPError, ValueError) as e:
                    return _failed(e, f"setting {op}")
                return f"{WRITE_OK_PREFIX} {op} set to {value} on {_friendly(player)}."
            try:
                r = http.post(f"{base}/api/services/media_player/{op}_set", headers=headers,
                              json={"entity_id": player, op: value == "on" if op == "shuffle" else value})
                r.raise_for_status()
            except httpx.HTTPError as e:
                return _not_done(e, f"setting {op}")
            return f"{WRITE_OK_PREFIX} {op} set to {value} on {_friendly(player)}."

        if op == "up_next":
            try:
                r = http.post(f"{base}/api/services/music_assistant/get_queue?return_response",
                              headers=headers, json={"entity_id": player})
                r.raise_for_status()
                data = r.json()
                queue = data["service_response"][player]
                item = queue.get("next_item")
                if not item:
                    return f"No next item reported on {_friendly(player)}."
                name, _ = _item_line(item.get("media_item") or item)
            except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as e:
                return _unread(e, "the queue")
            return f"Up next: {name}. Home Assistant exposes only the next item, not the rest of the queue."

        if op == "more_like_this":
            try:
                r = http.get(f"{base}/api/states/{player}", headers=headers)
                r.raise_for_status()
                state = r.json()
                attrs = state.get("attributes") or {}
                uri = attrs.get("media_content_id") or attrs.get("uri")
                if state.get("state") != "playing" or not uri:
                    return "No current playing track with a usable URI; cannot start similar-track radio."
            except (httpx.HTTPError, ValueError, TypeError, AttributeError) as e:
                return _failed(e, "starting similar-track radio")
            uri = _openable(str(uri), attrs, own)
            if not uri:
                where = "your own Spotify" if own else "Chris's"
                return (f"Not done: the song that's on was started from someone else's library, and I couldn't find the "
                        f"same one on {where}, so nothing changed. Say that plainly.")
            try:
                r = http.post(f"{base}/api/services/music_assistant/play_media", headers=headers,
                              json={"entity_id": player, "media_id": uri, "media_type": "track", "radio_mode": True,
                                    **_as(own)})
                r.raise_for_status()
            except httpx.HTTPError as e:
                if may_have_gone(e):
                    _mark_listener(player, own, config)
                return _not_done(e, "starting similar-track radio")
            _mark_listener(player, own, config)
            lead = f"{FROM_HOUSE['play']} " if _from_house(config) else ""
            return f"{lead}{WRITE_OK_PREFIX} similar-track radio started on {_friendly(player)}. Keep the spoken confirmation to a few words."

        if op == "now_playing":
            try:
                r = http.get(f"{base}/api/states/{player}", headers=headers)
                r.raise_for_status()
                data = r.json()
            except (httpx.HTTPError, ValueError) as e:
                return _unread(e, _friendly(player))
            attrs = data.get("attributes") or {}
            state = data.get("state")
            if state != "playing":
                return f"Nothing is playing on {_friendly(player)} right now (state: {state})."
            title = attrs.get("media_title") or "something"
            artist = attrs.get("media_artist")
            vol = attrs.get("volume_level")
            note = f"Now playing on {_friendly(player)}: {title}"
            if artist:
                note += f" by {artist}"
            if vol is not None:
                note += f" (volume {int(vol * 100)}%)"
            return note + "."

        if op not in {"play", "play_next", "add_to_queue"}:
            return (
                f"Unknown operation '{operation}'. Valid operations: play, pause, "
                "resume, stop, next, previous, volume, now_playing, my_playlists, "
                "my_taste, play_next, add_to_queue, up_next, shuffle, repeat, more_like_this, dj, "
                "like, recently_played, queue, add_to_playlist."
            )

        # ---- play: search Music Assistant, then queue the top hit ------------
        found = _what_to_play(query, media_type, config)
        if isinstance(found, str):
            return found
        what, candidates, no_library = found
        lead = f"{no_library} " if no_library else ""
        whose = ""
        if _from_house(config):
            lead = f"{FROM_HOUSE['play' if op == 'play' else 'queue']} {lead}"
            whose = " It's from Chris's library: say that too."
        tried: list[str] = []
        last_error = ""
        for item, chosen_type in candidates[:4]:
            name, uri = _item_line(item)
            if not uri:
                continue
            attempts = [{"entity_id": player, "media_id": uri, "media_type": chosen_type, **_as(own)}]
            if op != "play":
                attempts[0]["enqueue"] = "next" if op == "play_next" else "add"
            one_song = chosen_type == "track" and op == "play"
            if one_song:
                # 11/14: a radio queue (the song + similar ones) is shuffled when the player's shuffle is
                # on, and this player can't turn shuffle off (HA refuses shuffle_set), so a radio pick
                # played instead of the song he named. The song goes in ALONE first (replace: nothing
                # to shuffle), then its radio after it, below.
                attempts[0]["enqueue"] = "replace"
            for payload in attempts:
                if op == "play":
                    _mark_command(player)
                since = datetime.now(timezone.utc)
                try:
                    r = http.post(
                        f"{base}/api/services/music_assistant/play_media",
                        headers=headers,
                        json=payload,
                    )
                    r.raise_for_status()
                except httpx.HTTPError as e:
                    if may_have_gone(e):
                        # 12/24: no answer is a maybe, and a maybe is never followed by a second song.
                        if op != "play":
                            return _maybe(e, f"{name} for the queue on {_friendly(player)}") + whose
                        before = _mark_listener(player, own, config)
                        took, state = _took(player, "play", since, item, chosen_type)
                        if not took:
                            _did_not_start(player, before, state)
                            return _maybe(e, name) + f" Right now {_shows(player, state)}." + whose
                        _mark_command(player)
                        return (f"{lead}{WRITE_OK_PREFIX} playing {name} on {_friendly(player)}. The answer was slow, so "
                                "only this was sent, nothing after it. Keep the spoken confirmation to a few words.")
                    last_error = str(e)
                    tried.append(f"{name} ({chosen_type}{', radio' if payload.get('radio_mode') else ''})")
                    continue
                if op == "play":
                    _mark_command(player)
                note = ""
                if one_song:
                    # Owner call (2026-07-18): asking for ONE song means "start music", not "play 3:44
                    # then silence": similar tracks follow it. If the provider can't build the radio,
                    # the song still plays.
                    try:
                        r = http.post(f"{base}/api/services/music_assistant/play_media", headers=headers,
                                      json={**payload, "enqueue": "add", "radio_mode": True})
                        r.raise_for_status()
                    except httpx.HTTPError as e:
                        note = (" (the similar tracks after it may or may not have been added)" if may_have_gone(e)
                                else " (just the song — similar-tracks radio wasn't available)")
                if op == "play":
                    before = _mark_listener(player, own, config)
                    # 12/24: a 200 is not music in the room (a speaker that is off answers 200 too).
                    took, state = _took(player, "play", since, item, chosen_type)
                    if not took:
                        _did_not_start(player, before, state)
                        # A speaker that is off or gone explains the silence by itself.
                        silent = state is not None and state["state"] not in ("off", "standby")
                        out = own and silent and _signed_out(own)
                        return (f"{SENT_UNCONFIRMED_PREFIX} {name} was sent, but {_shows(player, state)}. Say it was "
                                "sent and what the speaker shows, not that it's playing."
                                + (f" {no_library}" if no_library else "") + whose
                                + (f" Say why, too: {_SIGNED_OUT} {_ASK_HOUSE}" if out else ""))
                verb = "playing" if op == "play" else "queued next" if op == "play_next" else "queued"
                return (f"{lead}{WRITE_OK_PREFIX} {verb} {name} on {_friendly(player)}.{note} "
                        "Keep the spoken confirmation to a few words; no explanation, offers or questions.")
        return (
            f"Starting music on {_friendly(player)} FAILED — Home Assistant said: {last_error}. "
            f"Tried: {'; '.join(tried) or what}."
            + ((f" Say why, too: {_SIGNED_OUT}" if _signed_out(own) else "") + f" {_NOT_PLAYED}" if own else "")
        )

    if not accounts:
        return music

    # Someone here has their own Spotify: the same tool with one more argument, the only way back to his library.
    @tool("music", description=music.description + _OWN_ACCOUNTS_NOTE)
    def music_with_accounts(
        operation: str,
        query: str = "",
        media_type: str = "",
        target: str = "",
        playlist: str = "",
        library: str = "",
        config: RunnableConfig = None,
    ) -> str:
        """The music tool, for a house where someone has their own account."""
        conf = dict((config or {}).get("configurable") or {})
        said = {w for w in _name_key(library).split() if w not in _LIBRARY_FILLER}
        conf[_LIBRARY_KEY] = "house" if said and said <= _HOUSE_WORDS else ""
        if said and not said <= _HOUSE_WORDS and not said <= _OWN_WORDS and _account(config):
            return (f"Not done: '{library}' isn't a library I know. The values are: empty (their own Spotify) or "
                    '"house" (Chris\'s, only after they said yes to it).')
        return music.func(operation, query, media_type, target, playlist,
                          config={**(config or {}), "configurable": conf})

    return music_with_accounts
