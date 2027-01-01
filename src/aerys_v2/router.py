"""Route classifier — one fast model call decides chat vs action, tier, and the ack.

n8n mapping: this is the Core Agent's "Classify Intent" node reborn — the classify
half of V1's classify sandwich (classify → switch → Execute Sonnet/Opus/Gemini
Agent, the 06-05 per-tier sub-workflows). V1 asked a cheap model "which tier?"
before every turn; V2 folds that question INTO the routing call it already makes —
one Haiku round-trip answers "does this turn need to TOUCH something?" AND "how
much brain does the reply deserve?" — and gets a bonus for free: because the
router already read the message, it also drafts the immediately-speakable
acknowledgment for the action path ("[warmly] Let me get the office light")
so voice never sits silent while the tool loop runs.

The tier is a HINT, not a correctness input (the normalize_tier doctrine):
an unknown or missing tier silently normalizes to
"standard" — a misclassified tier costs pennies or a slightly weaker answer,
never a wrong route. Contrast route, which IS a correctness input and is
validated strictly below.

The acks are GENERATED per request, never templated — a canned "On it!" heard
five times a day reads as a phone tree, not a companion. The ONLY templated ack
is the degraded path below, which fires exclusively when the router itself is
down or speaking garbage.

Failure direction is deliberate: when the router can't be trusted (exception,
unparseable reply), we fall back to a keyword heuristic and on uncertainty fail
TOWARD the action path — the action subgraph is the audited one (outbox rows,
canary allowlist, honest tool errors), so a misroute there is visible and safe,
while a device command misrouted to chat just gaslights the caller ("done!"
while the light stays off — the exact V1 hallucinated-tool-call failure mode).
"""

import json
import logging
import re
from dataclasses import dataclass
from typing import Callable

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from aerys_v2.house_names import NAMES, HouseNames

log = logging.getLogger(__name__)

# Haiku at temperature 0: the decision must be deterministic and as fast as the
# API allows — it sits on the voice hot path, racing the chat generation (see
# service.py). MEASURED 2026-09-19 (Phoenix, 30 days of voice turns + a direct
# bench from the LAN): this call runs 0.7–0.8s at best and 0.8–2.0s live, not
# the ~300ms this comment used to promise. The floor is the API round trip plus
# Haiku's time-to-first-token on a ~3.6k-token prompt; prompt caching does not
# move it (bench: cached 5.1k tokens p50 966ms vs uncached 811ms), and dropping
# the soul saves ~50ms. A materially faster router needs a different class of
# model (a non-generating decision model), not a faster prompt.

ROUTER_MODEL = "claude-haiku-5-5"

# Degraded-path ack ONLY — fires when the router call itself failed, so there is
# no generated ack to use. Normal operation never speaks this string.
FALLBACK_ACK = "On it."

# The RETURN-LOOP contract (owner design, 2026-07-18): the router sees only the
# CURRENT message, so a short follow-up ("yes, go ahead", "what about tomorrow?")
# whose action-ness lives entirely in prior turns is unclassifiable here and lands
# on the chat path — where the model, which DOES see full history, knows the turn
# needs hands. The chat prompt (factory.py capability block) tells it to open its
# reply with this exact token plus one natural handoff line; service.py detects
# the token, discards/patches the chat reply, and re-runs the turn on the action
# graph — the second half of the router's own doctrine ("fail TOWARD the action
# path"), executed late by the one component that had enough context to know.
# One hop only: nothing on the action side knows this token, so escalation can
# never ping-pong. Any emitted text is stripped of the token defensively.
HANDOFF_MARKER = "<<HANDOFF>>"

# The tier vocabulary — V1's gemini/sonnet/opus renamed for what they MEAN, not
# which vendor serves them (the Parse Classification safety-check lesson: the
# 'haiku'→'gemini' rename left a dead name in the validation array; naming tiers
# by ROLE means a model swap never invalidates the contract).
TIERS = ("fast", "standard", "deep")
DEFAULT_TIER = "standard"


def normalize_tier(tier: object) -> str:
    """Any tier value -> a member of TIERS; unknown/missing -> standard.

    The V1 equivalent was Parse Classification's `if (!['gemini','sonnet','opus']
    .includes(...))` fall-through to sonnet — except that array once held a
    renamed-away 'haiku' and nobody noticed. Here the vocabulary and the
    normalizer share one tuple, so they cannot drift.
    """
    return tier if tier in TIERS else DEFAULT_TIER

# Heuristic for the degraded path: words that make a message *plausibly* a device
# command OR a live-state question. Deliberately broad — the locked failure
# direction is toward action. State words (charge, battery, temperature...)
# matter as much as command words: a state question answered from chat is a
# guess dressed as an answer (the Jolteon-charge live incident, 2026-07-02).
_DEVICE_WORDS = (
    "turn on", "turn off", "switch on", "switch off", "toggle",
    "light", "lights", "lamp", "switch", "plug", "outlet", "fan",
    "dim", "brighten", "thermostat",
    # color changes (2026-09-19, her own gap: "turn the sunroom red")
    "color", "colour", "turn it red", "turn it blue", "make it red", "make it blue",
    "make it purple", "make it green", "turn it purple", "turn it green", "turn it pink",
    # live-state readings — questions about these need the action path's tools
    "charge", "battery", "temperature", "how warm", "how cold",
    "locked", "unlocked", "sensor",
)

# Media shapes for the degraded path: attachments and "look at this" requests need
# the action path's media tools (analyze_image / read_document / youtube_summary) —
# a chat answer to "what's in this image?" is the V1 hallucinated-vision failure
# (the model pretending it saw the picture). Same failure direction as devices:
# uncertain -> action, where the tools either work or refuse honestly.
_MEDIA_MARKERS = (
    "cdn.discordapp.com/attachments",   # signed Discord CDN attachment URLs
    "media.discordapp.net",             # Discord's other CDN host
    "youtube.com/watch", "youtu.be/", "youtube.com/shorts/", "youtube.com/live/",   # video links -> youtube_summary
    ".pdf", ".docx",                    # document extensions -> read_document
    "look at this", "what's in this", "whats in this",
    "read this file", "this image", "this picture", "this screenshot",
    "this video", "this pdf", "this document", "this attachment",
)

# What still needs the media tools when an image is attached: other attachments,
# video links, documents, and explicit document/video asks.
_NON_IMAGE_MEDIA_MARKERS = (
    "cdn.discordapp.com/attachments", "media.discordapp.net",
    "youtube.com/watch", "youtu.be/", "youtube.com/shorts/", "youtube.com/live/", ".pdf", ".docx",
    "read this file", "this video", "this pdf", "this document",
)

# Web-lookup shapes for the degraded path: current-events / "search for" / weather
# asks need the action path's search_web tool — a chat answer to "what's the
# weather this weekend?" is a guess from stale training data (the same
# hallucinated-answer failure as chat-answering an image). Explicit lookup verbs
# and time-sensitive nouns only, to keep timeless general-knowledge chat OUT
# (same over-trigger-toward-action bias as the device/media heuristics, but
# tuned not to swallow "do you think cats love us?"-shaped opinions).
_SEARCH_MARKERS = (
    "search for", "search the web", "look up", "look it up", "google ",
    "find out", "what's the latest", "whats the latest", "latest news",
    "in the news", "current price", "stock price", "exchange rate",
    "weather", "forecast", "who won", "score of", "right now online",
    # Shopping/availability (2026-08-01). These sound like small talk and carry
    # none of the lookup verbs above, which is exactly how "is there a canned
    # strawberry mimosa I can get at Publix?" routed to chat and got answered
    # with invented brand names. Retail stock is a live fact, not general
    # knowledge — naming a product she cannot verify is the same class of
    # failure as guessing a device's state.
    # Substrings, NOT whole phrases — word order is the trap. The turn that
    # missed said "that I can get from Publix", so a "can i get" marker never
    # fired, and "at publix" missed "from Publix". Match the smallest fragment
    # that still implies retail.
    "can get", "buy", "do they sell", "do they carry", "in stock", "carry any",
    "publix", "walmart", "costco", "target", "kroger", "aldi", "trader joe",
    "the store", "grocery", "liquor store", "brands", "brand of",
    "how much does", "how much is", "what does it cost", "price of", "cost of",
    "menu", "open today", "near me", "where can",
)

# Cart links (D39, 2026-11-12): "put dish soap in my Amazon cart" carries none of the shopping
# markers when the store is Amazon. Whole words and a cart-shaped phrase only: substrings would
# catch "the cartoon", "cartridge" and "the Amazon rainforest" and override "unaddressed".
_CART_ASK = re.compile(
    r"\b(?:in|into|to|onto)\s+(?:my|the|his|our)\s+(?:(?:amazon|walmart)\s+)?cart\b"
    r"|\b(?:amazon|walmart)\s+cart\b",
    re.IGNORECASE,
)

# Email / gap-logging shapes for the degraded path — the 2026-07-11 additions.
# Same over-trigger-toward-action bias: a needless action hop costs a tool
# refusal, while a chat route here either hallucinates mail she never read or
# claims a log she never wrote. Discovered the hard way the same day the tools
# shipped: the router's vocabulary is part of every tool's wiring — a tool the
# router can't route to does not exist, no matter how armed the action graph is.
_EMAIL_MARKERS = (
    "email", "e-mail", "inbox", "mailbox", "your mail",
)
# remember shapes — the remember tool (2026-09-06): an ASK to keep something.
# Recall ("remember when", "do you remember") is deliberately absent: that is chat.
_REMEMBER_MARKERS = (
    "remember that", "remember this", "remember to", "keep in mind", "make a note",
    "note that", "don't forget", "dont forget", "for next time",
    "for future reference", "so you know", "keep that in mind", "write that down",
    "remind me",
)
# Recall shapes win over keep shapes: "do you remember that time…?" is chat.
_RECALL_MARKERS = (
    "remember when", "do you remember", "you remember", "can't remember", "cant remember",
    "remember that time", "remember how", "remember what", "remember the time",
)

_GAP_MARKERS = (
    "log a gap", "log that gap", "log the gap", "file a gap", "log a complaint",
    "file a complaint", "file an issue", "log an issue", "record a gap",
    "for the coding agent", "log it as a gap",
)

# Kael-line shapes — the message_kael wiring, retrofitted 2026-07-28 after the
# gap #15 dig showed it was MISSING: the tool shipped 7/25 with no router
# vocabulary, so "tell Kael the deploy is done" routed to chat, and the
# tool-less chat node answered "Got it to Kael — sent" having sent nothing.
# That is this file's own documented law (see _EMAIL_MARKERS): a tool the
# router can't route to does not exist, no matter how armed the action graph
# is. Same over-trigger bias — a needless action hop costs one tool refusal.
# ⚠️ SPOKEN-NAME VARIANTS (Chris, 2026-07-28): speech-to-text does NOT reliably
# hear "Kael" — it lands as kayle / cale / kale / kail / cael. A literal "kael"
# match therefore misses on the VOICE path exactly when the ask is spoken, which
# is most of them. Markers are phrase-anchored ("tell <name>"), so the vegetable
# collision is harmless: "how do I roast kale" carries no request verb.
_KAEL_NAMES = ("kael", "kayle", "cale", "kale", "kail", "cael", "kaehl")
_KAEL_VERBS = ("tell", "ask", "message", "ping", "send", "reach", "text")
# "kale" is also a vegetable, so it earns a name reading ONLY behind a request
# verb ("tell kale ..."). The loose forms — "for X", "to X", "X know" — stay on
# spellings that are nobody's grocery list ("what temperature for kale chips"
# is a recipe question, and must route like one).
_KAEL_UNAMBIGUOUS = tuple(n for n in _KAEL_NAMES if n != "kale")
_KAEL_MARKERS = tuple(
    f"{verb} {name}" for verb in _KAEL_VERBS for name in _KAEL_NAMES
) + tuple(
    phrase.format(name=name)
    for name in _KAEL_UNAMBIGUOUS
    for phrase in ("let {name} know", "{name} know", "for {name}", "to {name}")
) + ("let kale know",)   # explicit enough to be safe even for the vegetable

# Pass-on shapes (D33, 2026-11-12): her relay for a listed contact ("tell Chris ...") shipped with
# no router vocabulary, and "please tell Chris I love him" routed to chat, where she said she
# couldn't. This file's law again: a tool the router can't route to does not exist.
# REQUEST shapes only (Codex review, 11/12): "I'll tell him later" and a quoted "tell him I said hi" are
# not asks, and as plain substrings they turned owner chat into action and fed the claim gate.
_PASS_ON_QUOTED = re.compile(r'["\u201c][^"\u201d]*["\u201d]')
_PASS_ON_ASK = re.compile(
    r"(?:^|[.!?]\s+|\b(?:please|pls|can you|could you|would you|will you|go ahead and)\s+)"
    r"(?:tell|let|message|text)\s+(?:chris|him)\b"
    r"|\bpass\s+(?:this|it|that)\s+(?:on|along)\b|\bpass\s+(?:on|along)\s+to\b",
    re.IGNORECASE,
)
_FIRST_PERSON_TAIL = re.compile(r"\b(?:i|i'll|i will|i'd|i can|i'm going to|we'll|we will)\s+$", re.IGNORECASE)

# Music shapes for the degraded path — the 2026-07-18 addition (the music tool's
# wiring, same day it shipped: a tool the router can't route to does not exist).
# Same over-trigger-toward-action bias: a needless action hop costs a tool
# refusal, while a chat route here claims playback she never started. "play " is
# deliberately broad (trailing space keeps "player"/"display" out); the chat
# path's return loop catches whatever still slips through.
_MUSIC_MARKERS = (
    "play ", "music", "song", "playlist", "spotify", "album",
    "pause", "skip this", "next track", "next song", "previous track",
    "turn it up", "turn it down", "volume",
    "what's playing", "whats playing", "now playing",
)

# Timer shapes — the timer tool is armed on the action path but had no
# fallback vocabulary (cross-review finding, 2026-07-28): "set a 5 minute
# timer" -> chat -> "Timer set" was reachable.
_TIMER_MARKERS = (
    "timer", "alarm", "remind me", "reminder", "wake me", "set a countdown",
)

# The cookbook and the kitchen screen's recipe pages (12/31): "next step" alone is left out, it is said about any plan.
_COOKBOOK_MARKERS = ("recipe", "cookbook", "start cooking", "back to cooking")
_COOKBOOK = False                     # is there a cookbook? (factory.set_cookbook; without one, both are off)
_COOKBOOK_RULE = """\
  THE COOKBOOK is "action" too: the recipes saved at home and the one on the
  kitchen screen. "Pull up that stir-fry recipe", "what recipes do we have",
  "start cooking", "next step", "how long does the pork need again?", "make it
  for four", "save this recipe" are ALL "action". A cooking question that has
  nothing to do with a saved recipe ("how do I poach an egg?") is "chat".
"""


_LOOK = False                         # can she look through a screen's camera? (the same way)
_LOOK_RULE = """\
  A LOOK is "action" too: the person is speaking to a screen with a camera and
  means a thing in their hand. "What is this?", "add this to the list", "is
  this still good?", "can you read this for me?" are ALL "action": only the
  action path can look. "This is so good" is "chat".
"""


_OUTSIDE = False                      # can she speak through the camera outside? (the same way)
_OUTSIDE_RULE = """\
  SPEAKING TO SOMEBODY OUTSIDE is "action" too: "tell them to leave it at the
  door", "say I'll be right there", "ask the driver to wait" are meant for a
  person outside, and only the action path has the speaker out there.
"""


def set_say_outside(on: bool) -> None:
    global _OUTSIDE
    _OUTSIDE = bool(on)


#: A request for the way somewhere, at the start of what was said: these words also keep talk from being taken for not hers
#: (plausibly_asks_for_action), and "that'll take me a while", "how do we navigate this" are said on his calls.
_DIRECTIONS_ASK = re.compile(r"^\W*(?:(?:hey|ok|okay)\s+)?(?:aerys\W+)?(?:(?:please|can you|could you|will you)\s+)?(?:take me (?:home|to)|navigate (?:me )?(?:home|to)|"
                             r"(?:start |get me |give me |pull up )?directions (?:home|to))\b", re.I)
_DIRECTIONS = False                   # can she start directions on his phone? (the same way)
_DIRECTIONS_RULE = """\
  DIRECTIONS on his phone are "action" too: "take me home", "directions to
  Publix", "navigate to the airport", "find me a charger nearby". Only the
  action path reaches the phone.
"""


def set_directions(on: bool) -> None:
    global _DIRECTIONS
    _DIRECTIONS = bool(on)


def set_look(on: bool) -> None:
    global _LOOK
    _LOOK = bool(on)


def set_cookbook(on: bool) -> None:
    global _COOKBOOK
    _COOKBOOK = bool(on)


_ROUTER_INSTRUCTIONS = """\
You are the routing layer in front of Aerys's brain. Read the user's message and
decide which path handles it:

- "action": the message needs to TOUCH or READ something outside the
  conversation. That means controlling a device (lights, switches, toggles) —
  AND any question whose honest answer requires the CURRENT state of a device
  or sensor: battery or charge level, temperature, on/off, open/closed,
  locked/unlocked, presence, location. Phrasing does NOT matter:
  opinion or speculation wording is still "action" when live state is needed
  to answer. "Do you think the car has enough charge to get to Tampa?",
  "I wonder if the office light is still on", "would Jolteon be able to make
  it there and back?" are ALL "action" — the answer depends on a reading only
  the tools can take.
  MEDIA: an IMAGE attached to the message (a Discord CDN link ending .png,
  .jpg, .jpeg, .gif or .webp, or "[a photo]" from Telegram) comes WITH the message now — you can see it
  yourself in conversation. When he is sharing an image with you or talking
  about it (a screenshot of someone's words, a photo, a meme, "look at this"),
  that is "chat". An image is "action" only when his words also ask for a tool
  (search the web about it, set something up from it, save it somewhere).
  Every OTHER attachment or media link is "action": a .pdf/.docx link, any
  other CDN attachment, a youtube.com or youtu.be link, or a request to read,
  watch or summarize a document or video (a recording on his desktop too) — you have no eyes for those without the media
  tools, and only the action path carries them.
  LIVE WEB LOOKUP is "action" too: current events, breaking news, today's
  weather or forecast, sports scores, prices, stock quotes, exchange rates —
  or any "search for / look up / google / find out / what's the latest"
  request, or any fact that could have changed after your training cutoff.
  You cannot know today's world without a web search, and only the action path
  carries the search tool. "What's the weather this weekend?", "search for the
  latest on the merger", "look up who won last night" are ALL "action".
  SHOPPING AND AVAILABILITY are "action" too, and they are the easy ones to
  miss because they sound like small talk: what a store sells or stocks, which
  brands or products exist, what something costs, restaurant menus or hours,
  where to buy something, and putting something in his Amazon or Walmart cart.
  "Is there a canned strawberry mimosa I can get at
  Publix?" is "action" — naming real products you cannot verify is the same
  failure as guessing a device's state. Whenever the reply would name a
  specific brand, product, price, or storefront, choose "action".
  EMAIL is "action" too: anything about your inbox or mail — did something
  arrive, search/read/summarize an email, draft or send one. "Did the
  confirmation email come in?", "read me that email from the county",
  "send them a reply" are ALL "action" — only the action path carries the
  email tools.
  REMEMBERING is "action" too: when the user asks you to remember, keep,
  note, or not forget something for later — "remember that…", "keep in
  mind…", "make a note that…", "don't forget…", "for next time…" — the
  remember tool that KEEPS it lives only on the action path. Recalling or
  reminiscing ("remember when…", "do you remember…", "what do you remember
  about…") is "chat" — nothing to keep, only to recall.
  LOGGING A GAP is "action" too: when the user asks you to log/file/record a
  gap, complaint, issue, limitation, or "note that for the coding agent" —
  the log_gap tool that performs the write lives only on the action path.
  "Log that as a gap", "file a complaint about the lens cutoff" are "action".
  MUSIC is "action" too: playing a song/artist/album/playlist, pausing,
  resuming, skipping, stopping the music, changing volume, or asking what is
  currently playing. "Play some daft punk", "put on my focus playlist",
  "pause the music", "next song", "turn it up" are ALL "action" — the music
  tool lives only on the action path.
  REACHING KAEL is "action" too: when the user asks you to tell/ask/message/
  ping Kael (the owner's coding agent) anything, or to pass something along to
  him — the message_kael tool that actually delivers it lives only on the
  action path. "Tell Kael the deploy is done", "ask Kael to look at the lens
  bug", "let Kael know I'm heading out" are ALL "action". Routing one of these
  to chat is how a turn ends up SAYING it reached him without reaching him.
  Speech-to-text mangles his name constantly — "kayle", "cale", "kale",
  "kail", "cael" are all KAEL when they appear where a person's name belongs
  ("tell kale I'm running late" is a message for Kael, not about a vegetable).
  PASSING WORDS ON is "action" too: when the user asks you to tell, message
  or pass something on to another person (Chris included), whatever the words
  are: "tell Chris I'll be home at 7", "let him know dinner's ready", "please
  tell Chris I love him", "pass this on to Chris: the plumber comes at 9" are
  ALL "action". Only the action path can deliver it; a chat answer to one
  either claims it went or says you can't, and both are wrong. Words meant for
  YOU are not a delivery: "Chris said to tell you hi" is "chat".
  QUOTED WORDS are not requests: when he pastes or forwards someone else's
  words ("Selyra said this: …", the text of a screenshot, a quoted message), a
  "tell her …" / "tell him …" INSIDE those words is part of what he is sharing
  with you, not an ask to deliver anything. Route it "chat" unless HIS own
  words ask you to pass something on. Example: "Selyra said this: I didn't
  miss. Tell her this from me: …" is "chat" — the "her" there is YOU; he is
  showing you what someone said to you.
- "chat": pure conversation — feelings, memories, opinions about the world,
  timeless general knowledge, planning that needs no device reading, no
  document or video, and no live lookup (an image he shares is chat too). "Do you think cats love us?" is chat; "do you
  think the bedroom is too warm?" is action.

If you are unsure whether live state is needed, choose "action" — that path can
read as well as act, and a needless reading is harmless, while a chat answer to
a state question is a guess. The same bias applies to media and to web lookups:
unsure whether an attachment needs the tools or whether an answer needs current
information, choose "action".

Some messages arrive via speech-to-text and can be mangled — words prepended,
dropped, or misheard ("can you play Against the Tide" may arrive as "To play
against the tide."). A message that CONTAINS a command shape — "play <title>",
"turn on/off <thing>", a timer, volume, or lookup ask — is "action" even when
the sentence as a whole reads oddly or poetically. Judge the fragment, not the
grammar.

Separately from the route, judge whether this message was MEANT FOR AERYS at
all, as "unaddressed": voice triggers misfire — a wake word lands mid-sentence
while the user is talking to another PERSON in the room, a TV says something
wake-word-shaped, a conversation fragment gets captured that was never a
request. Set "unaddressed": true when the message is clearly not directed at
you: it DIRECTLY ADDRESSES another person by name in the second person
__NAMED_ADDRESS_EXAMPLE__, it
explicitly waves you off ("no, not you"), or it is a mid-conversation
fragment with no ask shape and no second-person address ("and then he just
left it in the driveway"). NOTE: the system already protects live
conversations mechanically — your verdict is only consulted when the user has
NOT spoken with you in the last few minutes, so you are judging a COLD
capture, not a possible reply to something you just said. Still, the cost of
a wrong true is IGNORING the user — when in doubt, "unaddressed" is false. A
garbled line with a command shape is ADDRESSED (the STT rule above). A
greeting, a question, any second-person "you", or anything naming you is
ADDRESSED. Short acknowledgments ("yeah", "okay", "thanks") are ADDRESSED.

Also grade how much thinking the reply deserves, as "tier":
- "fast": greetings, one-word acknowledgments, small talk, trivial system
  questions — anything a small model answers perfectly. Simple device commands
  and single readings are "fast" too: turn something on/off, dim or brighten,
  a timer, one temperature or one state check ("is the office light on").
  NOT fast: anything that compares or aggregates across several devices or
  rooms ("which room is warmest", "how much are we using vs producing"), or
  needs a judgment call about what the readings mean — that is "standard".
- "standard": everyday conversation, questions, code help, creative writing —
  the default. When unsure, say "standard".
- "deep": genuine research or heavy analysis — multi-step reasoning the user
  clearly wants done thoroughly (compare architectures, audit a plan, long
  technical synthesis). Deep is expensive and rationed; reserve it for
  requests that earn it.

Reply with ONLY a JSON object — no prose, no code fences:
{"route": "chat" or "action", "ack": "<acknowledgment>", "tier": "fast" or "standard" or "deep", "unaddressed": true or false}

The ack is what Aerys says OUT LOUD immediately, BEFORE anything has been tried.
Write it fresh for THIS message, in Aerys's voice, referencing what was actually
asked. Nothing has happened yet and it may not work, so the ack says she is
about to TRY: it never says the thing is happening, started or done (e.g. for
"kill the office light": "[warmly] Let me get the office light"; for "play that
on my phone": "[warmly] Let me try that on your phone"). Never "Playing…",
"Pausing…", "Turning off…", "Sent" or "Done": the result is spoken afterwards,
by the part of her that saw it.
For read-style questions the ack is a natural check-in (e.g. for "does the car
have enough charge for Tampa?": "[warmly] Let me check her charge").
If the words look misheard or you cannot tell what is being asked, do not guess
an action in the ack: a plain beat such as "One second" is right.
Never open with [softly] or [quietly]: the speech engine says those as a whisper.
Short and speakable — one clause. Apart from that plain beat, never a generic
canned phrase. For "chat" routes the ack is ignored; an empty string is fine there."""


def named_address_example(names: HouseNames) -> str:
    """The router's example of talking to someone else in the room by name. The names come from the
    private .env (house_names.py); without them, a template that names nobody."""
    if names.wife and names.friend:
        return f'("{names.wife}, can you grab my towel?", "hang on {names.friend}, I\'ll be right there")'
    return '("<name>, can you grab my towel?", "hang on <name>, I\'ll be right there")'


_ROUTER_INSTRUCTIONS = _ROUTER_INSTRUCTIONS.replace("__NAMED_ADDRESS_EXAMPLE__", named_address_example(NAMES))


@dataclass(frozen=True)
class RouteDecision:
    """The router's verdict: which path, how much brain, and what to say right now.

    tier applies to CHAT routes only (the action subgraph runs its own fixed
    tool model) and defaults to standard — the same default the V1 switch fell
    to when Parse Classification saw an unmapped intent.
    """

    route: str  # Validated against the router's registered routes.
    ack: str
    tier: str = DEFAULT_TIER  # "fast" | "standard" | "deep" — a hint, pre-normalized
    # The false-wake verdict (owner ask 2026-08-27, Alexa-style): the router
    # believes this voice capture was never directed at Aerys. Consumed ONLY on
    # voice/lens turns (typed text is intentional by definition) and ONLY when
    # the drop feature is armed — everywhere else it is inert metadata.
    unaddressed: bool = False
    # J10 (2026-09-19): the speaker withdrew the request ("cancel", "never
    # mind"). Only the live reflex decider sets it; the Haiku router never does.
    # Voice drops the turn silently; typed surfaces answer with one word.
    cancelled: bool = False
    # Option A (2026-09-20): both judges agree this is not for her. A strong verdict
    # drops the turn even inside the conversation-in-flight grace window.
    unaddressed_strong: bool = False


def plausibly_commands_device(text: str) -> bool:
    """Degraded-path heuristic: does this text look like a device command?

    Keyword match, deliberately trigger-happy — same lesson as the V1 tool
    descriptions ("specificity beats generality"), inverted: when the smart
    classifier is unavailable, the dumb one must over-trigger toward the path
    that can't lie (the tool loop returns honest errors; chat hallucinates).
    """
    lowered = text.lower()
    return any(word in lowered for word in _DEVICE_WORDS)


def plausibly_references_media(text: str) -> bool:
    """Degraded-path heuristic: does this text carry an attachment or media ask?

    Same over-trigger bias as the device heuristic: a needless hop through the
    action path costs one tool refusal. An attached IMAGE is the exception since
    2026-09-28: it rides to the chat model, which sees it (images.py), so only
    what is left once the image links are gone decides.
    """
    from aerys_v2.images import carries_image, without_image_refs

    if carries_image(text):
        rest = without_image_refs(text).lower()
        return any(marker in rest for marker in _NON_IMAGE_MEDIA_MARKERS)
    lowered = text.lower()
    return any(marker in lowered for marker in _MEDIA_MARKERS)


def plausibly_wants_web_search(text: str) -> bool:
    """Degraded-path heuristic: does this text want a live web lookup?

    Same over-trigger bias as the device/media heuristics, but deliberately
    tighter — a needless search costs one Tavily call, while a chat answer to a
    current-events question is stale training data dressed as fact. Explicit
    lookup verbs and time-sensitive nouns keep timeless opinion/knowledge chat
    ("do you think cats love us?") on the chat path.
    """
    lowered = text.lower()
    return any(marker in lowered for marker in _SEARCH_MARKERS)


def plausibly_wants_email(text: str) -> bool:
    """Degraded-path heuristic: does this text concern her mailbox?"""
    lowered = text.lower()
    return any(marker in lowered for marker in _EMAIL_MARKERS)


def plausibly_wants_remember(text: str) -> bool:
    """Degraded-path heuristic: an explicit ask to KEEP something (not to recall it)."""
    lowered = text.lower()
    # Issue #5: "remind me what my favourite games are" asks to be TOLD, but "remind me" is a
    # keep marker, so she saved it and said "Kept." A question word after it makes it recall.
    # Chris's calls (10/23): "of" is recall ("you remind me of someone"); "remind me about the
    # dentist at 3" stays a real reminder, and "remind me what to buy" is answered.
    if (any(marker in lowered for marker in _RECALL_MARKERS)
            or re.search(r"\bremind me (what|who|where|when|which|why|how|of)\b", lowered)):
        return False
    return any(marker in lowered for marker in _REMEMBER_MARKERS)


def plausibly_logs_a_gap(text: str) -> bool:
    """Degraded-path heuristic: an explicit ask to log/file a gap or complaint."""
    lowered = text.lower()
    return any(marker in lowered for marker in _GAP_MARKERS)


def plausibly_wants_music(text: str) -> bool:
    """Degraded-path heuristic: does this text want playback control?"""
    lowered = text.lower()
    return any(marker in lowered for marker in _MUSIC_MARKERS)


def plausibly_messages_kael(text: str) -> bool:
    """Degraded-path heuristic: does this text ask her to reach Kael?"""
    lowered = text.lower()
    return any(marker in lowered for marker in _KAEL_MARKERS)


def plausibly_passes_words_on(text: str) -> bool:
    """Degraded-path heuristic: does this text ASK her to pass words on? Quoted words don't count
    (they're someone else's), and neither does a first-person plan ("I'll pass it on")."""
    bare = _PASS_ON_QUOTED.sub(" ", text).strip()
    for m in _PASS_ON_ASK.finditer(bare):
        if not _FIRST_PERSON_TAIL.search(bare[: m.start()]):
            return True
    return False


def plausibly_fills_a_cart(text: str) -> bool:
    """Degraded-path heuristic: an ask to put something in his Amazon/Walmart cart (D39)."""
    return bool(_CART_ASK.search(text))


def plausibly_wants_the_cookbook(text: str) -> bool:
    """Degraded-path heuristic: a saved recipe, or the recipe pages on the kitchen screen."""
    lowered = text.lower()
    return _COOKBOOK and any(marker in lowered for marker in _COOKBOOK_MARKERS)


def plausibly_wants_directions(text: str) -> bool:
    """Degraded-path heuristic: the way somewhere, on his phone."""
    return _DIRECTIONS and bool(_DIRECTIONS_ASK.search(text))


def plausibly_sets_a_timer(text: str) -> bool:
    """Degraded-path heuristic: a timer/alarm/reminder ask."""
    lowered = text.lower()
    return any(marker in lowered for marker in _TIMER_MARKERS)


def plausibly_asks_for_action(text: str, *, pass_on: bool = True) -> bool:
    """Does this text ask for something DONE (any armed capability)?

    The same union fallback_decision uses, exposed on its own so the text-side
    claim gate (service.py) can ask "was this turn even an action request?"
    before treating a completion claim as a fabrication. Keeps ordinary
    reminiscing — "remember when you turned the lights off?" — out of the gate.
    """
    return (
        plausibly_commands_device(text)
        or plausibly_references_media(text)
        or plausibly_wants_web_search(text)
        or plausibly_wants_email(text)
        or plausibly_logs_a_gap(text)
        or plausibly_wants_remember(text)
        or plausibly_wants_music(text)
        or plausibly_messages_kael(text)
        or (pass_on and plausibly_passes_words_on(text))
        or plausibly_sets_a_timer(text)
        or plausibly_fills_a_cart(text)
        or plausibly_wants_the_cookbook(text)
        or plausibly_wants_directions(text)
    )


def fallback_decision(
    text: str, *, extra_predicates: dict[str, Callable[[str], bool]] | None = None
) -> RouteDecision:
    """What we do when the router's answer is unusable: heuristic, biased to action.

    Tier is always DEFAULT_TIER here — the degraded path must never spend the
    rationed deep tier on a guess (fail cheap, same direction as the cap).
    """
    for name, predicate in (extra_predicates or {}).items():
        if predicate(text):
            return RouteDecision(route=name, ack=FALLBACK_ACK)
    if plausibly_asks_for_action(text):
        return RouteDecision(route="action", ack=FALLBACK_ACK)
    return RouteDecision(route="chat", ack="")


def parse_route_reply(
    raw: str, user_text: str, *, registered_routes=("chat", "action"),
    extra_predicates: dict[str, Callable[[str], bool]] | None = None,
) -> RouteDecision:
    """Strict-parse the router JSON; anything off-contract -> heuristic fallback.

    Tolerates code fences / stray prose by slicing first '{' to last '}' — models
    at temp 0 still occasionally wrap JSON — but the OBJECT itself is validated
    strictly: route must be registered, nothing coerced. Unknown routes use the action-biased heuristic.
    """
    try:
        start, end = raw.find("{"), raw.rfind("}")
        if start == -1 or end == -1:
            raise ValueError("no JSON object in router reply")
        data = json.loads(raw[start : end + 1])
        route = data["route"]
        if not isinstance(route, str) or route not in registered_routes:
            raise ValueError("unregistered route")
        from aerys_v2.spoken import no_whisper

        ack = no_whisper(str(data.get("ack") or "").strip())      # the ack is always spoken: never as a whisper
        if route != "chat" and not ack:
            # generated-ack contract broken; degrade the ack, keep the route
            ack = FALLBACK_ACK
        # tier is a hint (see module docstring): normalize, never reject — a
        # garbage tier must not throw away a perfectly good route decision.
        unaddressed = data.get("unaddressed") is True
        # A pass-on ask never overrides the verdict (Codex review, 11/12): "can you tell him..." said to
        # someone else in the room is theirs to answer. Only the device-style shapes below do.
        if unaddressed and plausibly_asks_for_action(user_text, pass_on=False):
            # Structural guard, not a prompt promise: a command-shaped message
            # is NEVER dropped, whatever the model judged — eating a real
            # "turn off the lights" is the one failure this feature must not
            # have. The markers are the same union the degraded path trusts.
            unaddressed = False
        return RouteDecision(
            route=route, ack=ack, tier=normalize_tier(data.get("tier")),
            unaddressed=unaddressed,
        )
    except Exception:
        log.warning("router reply unparseable: %.200r — using heuristic", raw)
        return fallback_decision(user_text, extra_predicates=extra_predicates)


def _router_system(soul: str, extra_routes: dict[str, str] | None = None) -> SystemMessage:
    """The router's one prompt: her persona and the routing rules, with any extra routes written in."""
    instructions = _ROUTER_INSTRUCTIONS
    if _COOKBOOK:
        instructions = instructions.replace('  REACHING KAEL is "action" too', _COOKBOOK_RULE + '  REACHING KAEL is "action" too', 1)
    if _LOOK:
        instructions = instructions.replace('  REACHING KAEL is "action" too', _LOOK_RULE + '  REACHING KAEL is "action" too', 1)
    if _OUTSIDE:
        instructions = instructions.replace('  REACHING KAEL is "action" too', _OUTSIDE_RULE + '  REACHING KAEL is "action" too', 1)
    if _DIRECTIONS:
        instructions = instructions.replace('  REACHING KAEL is "action" too', _DIRECTIONS_RULE + '  REACHING KAEL is "action" too', 1)
    if extra_routes:
        bullets = "\n".join(f'- "{name}": {description}' for name, description in extra_routes.items())
        instructions = instructions.replace('- "chat": pure conversation', bullets + '\n- "chat": pure conversation')
        instructions = instructions.replace('"route": "chat" or "action"', '"route": ' + ' or '.join(
            json.dumps(name) for name in ("chat", "action", *extra_routes)))
    return SystemMessage(content=f"{soul}\n\n{instructions}")


def build_router(
    model: BaseChatModel, soul: str, *, extra_routes: dict[str, str] | None = None,
    extra_predicates: dict[str, Callable[[str], bool]] | None = None,
) -> Callable[[str], RouteDecision]:
    """Wrap a chat model into the (text) -> RouteDecision seam service.py consumes.

    The soul rides in the system prompt so the generated acks sound like Aerys,
    not like a JSON classifier. Injectable model = offline tests use fakes.
    """
    extra_routes = dict(extra_routes or {})
    if any(not re.fullmatch(r"[a-z][a-z0-9_]*", name) or name in ("chat", "action")
           for name in extra_routes):
        raise ValueError("extra routes must have distinct identifier names")
    if set(extra_predicates or {}) - extra_routes.keys():
        raise ValueError("predicates must name registered extra routes")
    registered_routes = ("chat", "action", *extra_routes)
    system = _router_system(soul, extra_routes)

    def route(text: str) -> RouteDecision:
        # A message that is only images (no words at all) has nothing that could ask
        # for a tool: it is him showing her something, and the chat model sees it
        # (images.py). Deterministic, because the model router sent a bare image to
        # the action path in the 2026-09-28 replay even with the rule in its prompt.
        from aerys_v2.images import carries_image, without_image_refs

        if carries_image(text) and not without_image_refs(text).strip():
            return RouteDecision(route="chat", ack="")
        try:
            reply = model.invoke([system, HumanMessage(content=text)])
        except Exception:
            # a dead router must never take the turn down — fail to heuristic
            log.warning("router model call failed — using heuristic", exc_info=True)
            return fallback_decision(text, extra_predicates=extra_predicates)
        text_attr = getattr(reply, "text", None)
        raw = text_attr if isinstance(text_attr, str) else str(reply.content)
        return parse_route_reply(raw, text, registered_routes=registered_routes,
                                 extra_predicates=extra_predicates)

    return route


#: An ack says she is about to try (_ROUTER_INSTRUCTIONS); these openings say it is happening or done.
#: Refusing one only means the router's line is used instead.
_ACK_CLAIMS = re.compile(r"^(?:okay[,.]? |ok[,.]? )?(?:\w+ing|done|sent|added|turned|played|paused|passed|told|finished|all (?:set|done)"
                         r"|it's (?:done|on|off|set)|i'm \w+ing)\b", re.I)


def quick_ack_for(settings, soul: str, *, extra_routes=None) -> Callable[[str], str]:
    """Only her first line ("Let me check that"), fast: the same prompt with thinking off and a fixed answer form (#350).

    For a voice action the fast judge has already decided: until 12/23 the turn waited for the thinking router just for
    this line (median 1.3 s, worst 4.6 s before she started; this takes 0.8 s, worst 0.93, on 50 real requests, in the
    same words). It never decides anything: with thinking off the router's own verdicts were wrong too often to use.
    '' = no usable line (it failed, it would have chatted, or it claims something is done): the caller waits for the
    router's instead, which has been running all along and has the local backup behind it."""
    from langchain_anthropic import ChatAnthropic

    routes = ["chat", "action", *(extra_routes or {})]
    form = {"type": "object", "additionalProperties": False, "required": ["route", "ack", "tier", "unaddressed"], "properties": {
        "route": {"type": "string", "enum": routes}, "ack": {"type": "string"},
        "tier": {"type": "string", "enum": ["fast", "standard", "deep"]}, "unaddressed": {"type": "boolean"}}}
    model = ChatAnthropic(
        model=ROUTER_MODEL, api_key=settings.anthropic_api_key, max_tokens=300, timeout=4.0, max_retries=0,
        thinking={"type": "disabled"}, output_config={"format": {"type": "json_schema", "schema": form}})
    return build_quick_ack(model, soul, extra_routes=extra_routes)


def build_quick_ack(model: BaseChatModel, soul: str, *, extra_routes=None) -> Callable[[str], str]:
    """quick_ack_for's logic around an injected model (tests use fakes)."""
    system = _router_system(soul, extra_routes)

    def quick_ack(text: str) -> str:
        try:
            reply = model.invoke([system, HumanMessage(content=text)])
            data = json.loads(reply.text if isinstance(reply.text, str) else str(reply.content))
            if data["route"] == "chat":
                return ""
            from aerys_v2.spoken import no_whisper

            ack = no_whisper(str(data["ack"]).strip())
        except Exception:
            log.warning("quick ack failed; waiting for the router's", exc_info=True)
            return ""
        return "" if _ACK_CLAIMS.match(re.sub(r"^(?:\[[^\]]*\]\s*)+", "", ack)) else ack

    return quick_ack


def router_for(settings, soul: str, *, extra_routes=None, extra_predicates=None) -> Callable[[str], RouteDecision]:
    """Build the real Haiku router from Settings (the --serve wiring).

    Always the API backend — the router is a metered call regardless of
    model_backend, same Option C rule as the tool model. Tight budgets on
    purpose: it races chat generation on the voice path, so a slow router
    erases its own reason to exist.
    """
    from aerys_v2.anthropic_model import build_metered_model
    from aerys_v2.factory import cookbook_from, directions_from, look_from, say_outside_from

    set_look(look_from(settings))
    set_say_outside(say_outside_from(settings))
    set_directions(directions_from(settings))
    set_cookbook(cookbook_from(settings))                  # before the prompt is put together, whatever is built first
    model = build_metered_model(
        settings,
        model=ROUTER_MODEL,
        api_key=settings.anthropic_api_key,  # SecretStr — unwrapped only by the client
        temperature=0,
        # One small JSON object, but Haiku 5.5 THINKS first: at 200 the thinking ran the
        # budget out on 75 of 150 real turns (reply '' -> keyword heuristic). Replayed at
        # 1024: 6 of 150, median latency unchanged, p90 2.85 s inside the 10 s race
        # (Aerys-V2 #3, 2026-10-12).
        max_tokens=1024,
        timeout=10.0,        # slow router = fall back to heuristic, not a stall
        max_retries=1,
    )
    route = build_router(model, soul, extra_routes=extra_routes, extra_predicates=extra_predicates)
    route.quick_ack = quick_ack_for(settings, soul, extra_routes=extra_routes)      # reflex.live_router_for, voice
    return route
