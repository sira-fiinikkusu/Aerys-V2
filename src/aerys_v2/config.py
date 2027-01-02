import logging
import re
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

log = logging.getLogger(__name__)


class Settings(BaseSettings):
    # tells pydantic WHERE to read from (like pointing dotenv at a file)
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # a field with NO default = REQUIRED. missing -> ValidationError at startup.
    # SecretStr masks the value in logs/reprs (prints ****, not the key)
    # "api" = metered ChatAnthropic (needs anthropic_api_key). "oauth" = the Claude
    # Agent SDK on the Max subscription — zero API tokens for daily conversation.
    # "local" = an OpenAI-compatible server (Ollama/llama.cpp) at local_model_base_url;
    # every tier collapses onto it — local mode exists for staging twins and for
    # answering when the internet is gone, not for rationing spend.
    # The api key stays REQUIRED either way: evals/CI/fallback run on it.
    # "cli" (langchain-claude-cli, 2026-09-20) is refused at every entry point (factory.CLI_BLOCKED).
    model_backend: str = "api"
    # 2026-09-20: the SUBSCRIPTION path with tools is the extended oauth backend
    # (warm CLI process, FRESH session per turn, tool calls deferred to our graph,
    # results carried in the next prompt). Opt-in per path; voice stays metered
    # until the --serve warm soak passes. `cli` (langchain-claude-cli) is BLOCKED:
    # its session resume carried a previous turn's context into the next one.
    oauth_tool_backend: Literal["oauth", "api"] = "api"    # text action/tool turns on the plan
    oauth_voice_backend: Literal["oauth", "api"] = "api"   # voice on the plan (after the soak)
    oauth_deep_backend: Literal["oauth", "api"] = "api"    # the deep tier (Opus, still capped by the deep gate) on the plan (Chris 2026-09-28)
    # When the plan's sign-in fails or its usage limit is reached: answer on the API key instead, up to this many
    # dollars a month (Chris 2026-12-22; plan_key.py). 0 = off: straight to the local models, as before. Keep it
    # under the $100 monthly credit: her router and memory extraction draw on the same credit.
    plan_key_monthly_usd: float = Field(default=0.0, ge=0)
    plan_key_cycle_day: int = Field(default=7, ge=1, le=28)    # the day of the month the credit renews
    oauth_turn_timeout_s: float = Field(default=60.0, gt=0)  # a hung CLI turn fails here, no retry, client reset
    anthropic_api_key: SecretStr
    model: str = "claude-sonnet-5-5"   # daily driver; env MODEL overrides; opus returns via tier routing
    # The pinned observer earns evidence before any judgment can steer a turn.
    reflex_mode: Literal["off", "shadow", "live"] = "off"
    typesafe_api_key: SecretStr | None = None
    # 1/2/2027, the owner's yes: 1.16. On 882 of his own turns it told talking from doing right 85.0 % of the time (1.13: 81.7),
    # by voice 86.8 (82.8), and the plain device commands came out the same. Same price.
    reflex_model: str = "jev-1.16.0"
    reflex_timeout_s: float = Field(default=0.6, gt=0, allow_inf_nan=False)
    # Phase 2 (2026-09-19, Chris: "why are we hedging"): in live mode Jev decides
    # route/tier/unaddressed when its route confidence clears this bar; below it
    # the Haiku router decides exactly as before. Derived on 184 replayed turns:
    # 100% agreement with the live router at confidence >= 0.6.
    reflex_route_confidence: float = Field(default=0.6, ge=0, le=1)
    # The router's own doctrine, kept: uncertain leans TOWARD action (the audited
    # path). A confident "chat" with this much action probability still routes
    # to action.
    reflex_action_floor: float = Field(default=0.35, ge=0, le=1)
    # A wrong "unaddressed" IGNORES the user, so Jev must be much surer to say it.
    # Round 3 (2026-09-20, 124 real voice turns, full-state question): 0.75 catches 7/17
    # captures and silences 0/107 real asks alone; 0.70 = 8/17 and 1/107.
    reflex_unaddressed_floor: float = Field(default=0.85, ge=0, le=1)
    # Which Jev score gates voice: "ctx" = the fuller-picture question (background, last
    # two exchanges, timing, examples — round 2, 2026-09-20) when context exists, else
    # the plain one; "plain" = the single-fragment question only. Floor is Chris's knob:
    # measured on 124 real turns, ctx @0.6 catches 7/13 and wrongly silences 9/111;
    # @0.7 catches 2/13 and silences 3/111.
    reflex_unaddressed_source: Literal["addressee", "ctx", "plain"] = "addressee"
    # Option A ensemble on VOICE (Chris 2026-09-20 12:55): when Jev's unaddressed score
    # is at least join_floor, wait for Haiku; Haiku unaddressed + Jev >= agree_floor
    # drops; Haiku + Jev >= strong_floor drops even inside the grace window.
    # Haiku is the FALLBACK, not the classifier (Chris 13:13): only the uncertain band
    # [join_floor, floor) goes to it. Round 6 (2026-09-20): addressee Choice on a trimmed
    # state; floor 0.85 = 10/14 background caught, 4/110 real silenced on 124 real turns.
    reflex_unaddressed_join_floor: float = Field(default=0.6, ge=0, le=1)
    reflex_unaddressed_agree_floor: float = Field(default=0.6, ge=0, le=1)
    reflex_unaddressed_strong_floor: float = Field(default=0.9, ge=0, le=1)
    # Speaker ID: a capture whose voice matched NO enrolled print ("unknown") drops at
    # this lower floor, alone, no Haiku band — a TV voice is not the household. 20:04–
    # 20:16 on 9/20: four show captures scored 0.07–0.17 against Chris's print; two got
    # through at background 0.61 and 0.09. (His wife is 'unknown' until enrolled: her real
    # requests score ~0.1 background, far under this.)
    reflex_unaddressed_guest_floor: float = Field(default=0.5, ge=0, le=1)
    # J10 (2026-09-19, Chris: "silent on voice"): "cancel" / "never mind" drops
    # the turn — nothing spoken, nothing run, receipt row marked. Same reasoning
    # as unaddressed: a wrong "cancelled" ignores him, so the bar is higher still.
    reflex_cancel_floor: float = Field(default=0.9, ge=0, le=1)
    # Phase 3 SHADOW (2026-09-20): Jev answers the content-privacy question beside the
    # metered judge; both verdicts land in v2_privacy_shadow (no content). Evidence
    # only — the judge still decides. `python -m aerys_v2.workers privacy-report`.
    reflex_privacy_shadow: bool = True
    # Phase 3 VOTE (Chris 2026-10-03, option B on the held-out rescore): Jev's category
    # answer becomes a SECOND "private" vote. Judge private -> private, as before. Judge
    # public -> private when p(ordinary) is below this bar, or when Jev can't answer
    # (fail closed). Jev never makes public anything the judge called private. Held-out
    # week: judge caught 0/7 borderline turns; this vote 7/7 with 0 extra over-hides.
    # REFLEX_PRIVACY_VOTE_BELOW=0 is the kill switch (back to shadow only).
    reflex_privacy_vote_below: float = Field(default=0.3, ge=0, le=1)
    # Router sampling (Chris 2026-09-20 00:16, approved): in live mode the Haiku router
    # no longer runs beside Jev on EVERY turn. It runs when its output is needed —
    # voice (the spoken ack, J2) and any turn Jev is unsure about — plus this fraction
    # of the rest, so the agreement report keeps a sample. 1.0 = the old always-on.
    reflex_router_sample: float = Field(default=0.1, ge=0, le=1)
    # Phase 4 (2026-09-19, "go for it"): plain single-target device commands
    # skip the specialist's tool-picking call. Jev answers the device questions
    # in the SAME call that routes the turn; the write still goes through the
    # home_control tool (canary allowlist, outbox row, read-back), and her
    # confirmation is still the specialist's own sentence. REFLEX_DIRECT=false
    # keeps live routing but sends every action turn the old way.
    reflex_direct: bool = True
    # 0.85 was the first guess; his real voice commands scored 0.69 ("Turn off
    # the office, please."), 0.72 ("turn the office back on"), 0.79 ("Turn off
    # the sun room, please.") while non-commands scored <= 0.09 — 0.6 separates
    # them cleanly, and the compound / state-question gates still stand.
    reflex_direct_command_floor: float = Field(default=0.6, ge=0, le=1)
    reflex_direct_target_confidence: float = Field(default=0.7, ge=0, le=1)
    # Domains that may be written directly; anything else waits for the specialist.
    reflex_direct_domains: str = "light,switch,fan"
    # Substrings of entity ids that NEVER go direct (J3: lock, EV charging,
    # climate, alarm keep the specialist path and its confirmation semantics).
    # Codex review 2026-09-20 #3 widened the default: proxies of sensitive things
    # (a lock on a switch, a heater, a charger, a garage door) never go direct.
    # Whole-token match on the entity id (Codex #6): "door" no longer catches
    # switch.outdoor_lights. An explicit REFLEX_DIRECT_ALLOW overrides this list;
    # nothing overrides reflex_direct_deny_domains.
    reflex_direct_deny: str = ("lock,deadbolt,latch,bolt,alarm,siren,climate,thermostat,ev,charger,"
                               "charging,heater,heat,furnace,boiler,door,garage,gate,oven,stove,"
                               "cooktop,water,pump,valve,sprinkler,irrigation,cover,blind,shade")
    # J3, owner ruling: these DOMAINS never execute directly, allowlist or not.
    reflex_direct_deny_domains: str = "lock,alarm_control_panel,climate,cover,water_heater"
    # Optional explicit direct-safe allowlist (entity ids, comma-separated). Empty = the
    # domain rule above decides; set = ONLY these may go direct.
    reflex_direct_allow: str = ""
    # J8 (Chris 2026-09-19 17:51, watching it live): "the singular commands
    # don't need an ack — she is turning things on and off before she can even
    # speak her ack." When the plain-command verdict fires on a VOICE turn the
    # ack is empty: the write happens, a clean fast write stays silent under the
    # silent-success rule, and only a refusal/failure is spoken. Everything
    # else keeps the generated ack. REFLEX_DIRECT_SILENT_ACK=false restores it.
    reflex_direct_silent_ack: bool = True

    # ---- ACTION SPECIALIST (2026-09-04) --------------------------------------
    # The tool subgraph is a stateless SPECIALIST: it gets the request (plus a
    # few prior requests for reference resolution), the tools, and a short
    # charter — not the chat history and not the soul. Its model is its own
    # knob because the job is mechanical (resolve target -> call tool -> report):
    # a 28s sunroom dim traced to five Sonnet round-trips carrying a false
    # "I can't set brightness" belief from chat history.
    # "" (default) = the SUPERVISOR decides: an action turn the router graded
    # "fast" (device commands, single readings) runs on tier_fast_model; any
    # other action turn (summaries, searches, email) runs on `model`. Set
    # ACTION_MODEL to pin ONE model for every specialist turn (benching).
    # Voice conversation riding this graph is never affected: it stays on `model`.
    action_model: str = ""
    # First act pass is bound with tool_choice="any" (the model MUST call a tool
    # on a turn the router already decided needs one); later passes are free so
    # the loop can end. Env ACTION_FORCE_TOOL=false to bench without it.
    action_force_tool: bool = True
    # ACTION_LOOP remains accepted for live environment files; create_agent is the only engine.
    action_loop: Literal["agent"] = "agent"
    # TEXT_ONE_LOOP (D79, Chris 11/20: "its like im talking to twins"): a household DM's chat-shaped typed
    # turn runs on the tool-armed action graph as conversation, the way voice has since 2026-07-25. Off by
    # default. TEXT_ONE_LOOP_FILE, when set and the file says on/off, wins over the setting and is read on
    # every turn (service.text_one_loop_flag), so it can be flipped without recreating a container.
    text_one_loop: bool = False
    text_one_loop_file: str = ""
    # HISTORY_WINDOW_MESSAGES: maximum prior thread messages shown to the model
    # (chat includes the current human in this tail). The checkpointer keeps
    # everything; 0 disables the window. 2026-09-19: 824 messages cost 62,588 tokens.
    history_window_messages: int = 200
    # ACTION_CONTEXT (#182, Chris 11/10: "if her hands dont know the full conversation she will build
    # garbage"): what her hands see when she acts. full = the room-gated conversation, her replies
    # included, as far back as her chat sees (the last ACTION_CONTEXT_MESSAGES, by voice VOICE_ACTION_CONTEXT_MESSAGES).
    # They were 40 and 12 until 12/24: "send her the address I gave you at the start" had no address in it. Measured:
    # the same ask takes about 3 s with 12, 40 or 200 messages of talk. requests = the 9/04 seed (his last three requests, folded): the undo.
    action_context: Literal["full", "requests"] = "full"
    action_context_messages: int = 200
    voice_action_context_messages: int = 200
    # PROMPT_CONTEXT_TRAILING: where the per-turn context (clock, memories, room,
    # portable, family) sits. False = inside the system prompt ahead of the
    # history, exactly as before 2026-09-19. True = a trailing block on the
    # current message (cache-friendly). Live on 2026-09-19 16:55 the trailing
    # layout made her answer the context instead of the owner ("you explained
    # Jev; she answered about the sunroom"), so it is OFF until evaluated.
    # Since 12/20 the trailing context is its own labelled section between the
    # history and his line (history.prompt_with_context, oauth_model._flatten_parts),
    # never inside "User: ..."; still OFF until scripts/ab_context_layout.py says so.
    prompt_context_trailing: bool = False
    soul_file_path: Path = Path("config/soul.md")
    otlp_endpoint: str | None = None

    # Local model door (owner-gated by design: the alignment layer is the soul file,
    # not a vendor). base_url points at an OpenAI-compatible /v1; the placeholder
    # api key satisfies clients that require one.
    local_model_base_url: str = "http://127.0.0.1:11434/v1"
    local_model_name: str = "hermes3:8b"
    # CPU inference is slow by nature — a 7B writing a long reply can blow well
    # past the metered world's 60s assumption, and an aborted+retried generation
    # doubles the wait. The local door gets its own clock.
    local_model_timeout_s: float = 180.0
    # Dedicated tool-lane lifeboat: voice can keep Hermes while house control
    # uses a model that emits structured tool calls. None = local_model_name.
    local_tool_model_name: str | None = None
    # Set (e.g. to local_model_base_url) to arm metered->local failover: a chat
    # failure or tool-lane connection/5xx failure falls back locally instead of dying,
    # logs a WARNING, and stamps 'local_model_fallback' into v2_turns.degraded.
    # None = off (the pre-8/03 behavior, byte-for-byte).
    local_fallback_url: str | None = None

    # None = Discord transport OFF (the spike only arms when a token is present).
    # One gateway client covers guild AND DMs — the katerlol two-adapter IPC race
    # (and its watchdog liturgy) structurally cannot exist here.
    discord_bot_token: SecretStr | None = None
    discord_guild_id: int | None = None          # only this guild is served (None = DMs only)
    discord_reply_channel_ids: str = ""          # csv of guild channel ids to listen in ("" = all)
    # csv of SEALED guild channel ids: what is said in one never shows in any other
    # shared room, and its memories are always private ("" = none sealed).
    discord_sealed_channel_ids: str = ""
    # csv of `discord_user_id:sealed_room_id`: that person's DMs belong to their sealed
    # room (seen only in their DMs and that room; memories private). "" = none.
    discord_sealed_dm_users: str = ""
    # csv of OPEN guild channel ids: people talk to her there without tagging her (her own
    # messages and other bots' still never reach her). "" = none (Chris, 2026-10-22).
    discord_open_channel_ids: str = ""
    # The Aerys Admin role (guild role id) gating /admin-link + /admin-unlink.
    # None = admin slash commands always refuse (fail-closed, same posture as
    # every other optional credential). n8n mapping: 03-02's "Check Admin Role"
    # HTTP call — discord.py reads roles off the interaction, no API round-trip.
    discord_admin_role_id: int | None = None

    # None = Telegram transport OFF (same arming pattern as discord_bot_token — the
    # runner only wires up when a token is present). One aiogram long-polling
    # session covers DMs AND groups; n8n mapping is workflow 02-02 Telegram Adapter
    # (K1jR1tpKZTOiid8N), the webhook that fed the retiring Core Agent.
    telegram_bot_token: SecretStr | None = None
    telegram_chat_ids: str = ""                   # csv of group chat ids to serve ("" = DMs only; a group is fail-closed until its chat id is listed — mirrors discord_guild_id)

    # HTTP API (--serve). None = the /ask door stays locked shut; callers (HA voice
    # pipeline, future satellites) present this as a Bearer token. LAN-only surface.
    api_token: SecretStr | None = None
    api_port: int = 8300

    @field_validator("api_token", mode="after")
    @classmethod
    def _blank_api_token_is_none(cls, v: SecretStr | None) -> SecretStr | None:
        # An empty/whitespace API_TOKEN in .env parses to SecretStr('') — NOT None.
        # Coerce blank to None so the --serve gate + require_token refuse to start
        # (fail-closed); otherwise the Bearer credential becomes the literal
        # "Bearer " (empty token) — trivially guessable, and this repo is public.
        if v is not None and not v.get_secret_value().strip():
            return None
        return v

    # None = DB-backed services OFF. Tests and CI never need a live Postgres —
    # the services take an injected connection, and nothing connects unless this
    # is set. When set: postgresql://user:pass@localhost:5432/aerys_v2 — the
    # brain's OWN database on the NAS (checkpoints, outbox, model-usage cap).
    # MUST target `aerys_v2`, never prod `aerys` — run_boot_assertions() below
    # refuses to start otherwise (the two-database footgun, made unbootable).
    database_url: str | None = None
    her_skills: bool = False

    # ---- MEMORY-RETRIEVAL block (long-term context) --------------------------
    # None = memory context OFF. Points at the PROD aerys database (memories/
    # persons/platform_identities/audit_log). Retrieval treats its connections
    # as READ-ONLY; since the 7/5 cutover the WRITE doors on this URL are the
    # extraction worker (behind the v2_writer_lease memory_extraction lease)
    # and the owner-facing slash commands (/aerys-tell, -forget, -correct —
    # explicit user edits, audit-logged). Kept separate from database_url on
    # purpose — the checkpointer may live in its own DB, and "durable threads"
    # vs "prod memories" are different blast radii.
    memories_database_url: str | None = None

    # Channel-recent room context (cross-surface continuity, multi-person half):
    # how many recent turns of a PUBLIC channel to splice into the system prompt so
    # she holds the shared room on top of the caller's person-keyed thread. Read from
    # v2_turns (database_url); None database_url = the feature is off. Only public
    # turns ever query it — DMs never do.
    room_context_limit: int = 50
    # How many of HER portable turns the house body reads back (board #12). Chris,
    # on the stick's side of the same seam: "just dont make it short like... 10 turns
    # lmao". These are his own turns with her, not a whole room, so the count can be
    # generous; the door's own ceiling for the mirror direction is 100.
    portable_context_limit: int = 100
    # 12/20 (Chris 22:47, after hearing the block was the same ~18K tokens on every private turn because he rarely
    # uses a stick at home): only stick turns from the last N days are read back. 0 = no age limit (the old way).
    portable_context_max_age_days: int = 14
    # PORTABLE_TEST_BODIES (test_bodies.py, 11/09): bodies whose door turns are tests,
    # never his words (Kael's gate body, the home body's test jobs). Comma list; their
    # turns stay in v2_turns but never reach her portable block, her memory, the plan
    # miner, the gap miner or "his last surface / did he reply".
    portable_test_bodies: str = "ember,home,duplex-test"

    # The owner's persons.id (UUID string). HTTP callers can't prove who they
    # are beyond the Bearer token, so when this is set, voice + /ask identities
    # resolve to the owner — voice-Chris retrieves HIS memories instead of an
    # anonymous "http-caller" bucket that matches nothing in the database.
    owner_person_id: str | None = None

    # ---- HER BOARD ------------------------------------------------------------
    # Her own GitHub identity (aerys-resonantspan), used to put the gaps she files
    # on the board Chris and Kael actually work from. PRIVATE repo only — her gap
    # text is model-authored and the publisher refuses a public one outright.
    # Unset = the publisher does not run and nothing changes.
    board_repo: str | None = None
    board_token: str | None = None

    # Additional person_ids (CSV) granted ACTION/house-control access beyond the
    # owner. The owner is ALWAYS included implicitly (factory.action_allowlist_for).
    # Extending access = add a person_id here, no code change — this is where
    # His wife's person_id lands once her identity is solutioned (identical house
    # access to Chris). Empty = owner only.
    house_control_person_ids: str = ""
    # Speaker ID (2026-09-20): `name=person_uuid,...` — who each enrolled voice IS.
    # The owner's own name may be listed or not (it maps to owner_person_id). A voice
    # turn tagged with an unlisted or "unknown" speaker becomes a GUEST turn
    # (voice_unknown_speaker=guest): its own thread, no house control unless that
    # person is in house_control_person_ids. Untagged turns stay the owner's.
    voice_speaker_persons: str = ""
    voice_unknown_speaker: Literal["guest", "owner"] = "guest"
    voice_speaker_min_confidence: float = Field(default=0.0, ge=0, le=1)
    # #315 (owner 12/11 00:33, "C is fine and only loosen the office speaker"): on these voice devices (csv of
    # HA device ids), a voice the door marked as unsure but clearly leaning him (SPEAKER_LEANS_OWNER) may message
    # a contact he has already confirmed without his button. A first message to anyone still waits for it; every
    # other device keeps D28 #5 (an unsure voice counts as outside text). Default: the office satellite only.
    voice_lean_send_devices: str = "185bd720dd074d798a6094ad4f22e525"
    # 2026-09-22: an UNCERTAIN match must not demote the owner to a guest. Chris was
    # enrolled from a clean phone clip; satellite audio across a room scores far lower
    # (his live turns: 0.62 / 0.77 / 0.44 against a 0.40 cutoff), and on 9/22 08:15 a
    # plain "Thank you." dipped under and was answered as a stranger. Measured room to
    # work with: TV voices scored 0.07–0.17, his worst real turn 0.44. So a verdict of
    # "unknown" only becomes a GUEST below this; between here and the recognizer's own
    # match floor the turn is merely uncertain and stays the owner's — fail-open on
    # identity, the same posture the STT wrapper takes when the recognizer is down.
    voice_guest_demote_below: float = Field(default=0.25, ge=0, le=1)
    # 11/30 (owner ruling, once a second voice is enrolled): an unsure clip keeps the tools that are his
    # alone only when it still clearly leans him, i.e. his own print scores ahead of every other
    # enrolled voice by at least this much. The same size as the recognizer's own margin (0.10).
    voice_owner_lean_margin: float = Field(default=0.10, ge=0, le=1)
    # D43 (Chris 11/13, board #195): a short clip right after he spoke on the same speaker is his by default.
    # The week before, 3 of 9 clips answered as a guest came 16-30 s after him on the same satellite and all
    # three were him ("Thank you." is too short for the recognizer). An "unknown" verdict on a device that heard
    # him within this many seconds becomes the unsure band (his by default only); 0 turns it off.
    voice_owner_carry_s: int = Field(default=60, ge=0, le=300)
    # Chris 2026-09-22: "if the voice is me she should be able to recall what the room
    # said in general for the last number of turns... I dont want guests to be able to
    # poke her memory in that way." The room she LISTENS in, by satellite rather than by
    # thread — so a turn the recognizer misread (which lands on the guest thread) is
    # still in front of her on his next one. 0 turns = off.
    voice_room_context_turns: int = Field(default=8, ge=0, le=40)
    voice_room_context_minutes: int = Field(default=45, ge=1, le=1440)
    # #343 (Chris 12/21, "can voice be treated like a room?"): the house is one room, each satellite in
    # ha_satellite_map a place in it (house_room.py). On: every voice line is a place- and speaker-labelled room line;
    # a line voice ID did not place as him never goes into his thread as his words; and before she answers on a
    # satellite, who was heard near it in the last voice_house_shared_minutes decides private (only his verified
    # voice) or shared (the guild fence). Off (the default): everything exactly as before.
    voice_house_room: bool = False
    voice_house_room_turns: int = Field(default=12, ge=1, le=40)
    voice_house_room_minutes: int = Field(default=45, ge=1, le=1440)
    voice_house_shared_minutes: int = Field(default=10, ge=1, le=240)
    # #330 (12/23): how far back she sees a shared room, in the block she always has there and when she looks back
    # ("undo that"). Chris 12/23: "i think 3 hours is okay here". 0 = voice_house_shared_minutes. Who counts as being in
    # the room is still voice_house_shared_minutes, and so is what a voice nobody placed may read.
    voice_house_recap_minutes: int = Field(default=0, ge=0, le=720)
    # #344 (Chris 12/21 12:19): the household shelf (services/household.py). A fact about the shared home or its pets
    # (memories.scope = 'household', migration 043 on the aerys database, applied BEFORE this goes on) stays on its
    # author and may also be read by the other verified household members, on a private turn or in a household-only
    # room (every voice heard there lately a verified member). Never a guest, an unsure or carried voice, or a shared
    # room. Off (the default): no reader or writer names the column and everything is exactly as before.
    household_shelf: bool = False
    # The household's other members' person_ids (CSV). The owner is always on the roster; this adds the rest. Their
    # display names come from voice_speaker_persons. Empty = the owner alone (then the shelf only ever holds his rows).
    household_person_ids: str = ""

    # 2026-09-24: contact sensors whose hardware is gone read PERMANENTLY OPEN. Home
    # Assistant holds the one authoritative list (group.adt_retired_contacts) and the
    # tool reads it live; this is the SIGNAL's copy, used only to check afterwards that
    # she never presented one as a real opening. It mirrors that group and does not own
    # it — a replaced sensor is caught on the house side by the alive-again automation,
    # which is the backstop for this drifting. Friendly names, comma-separated, because
    # the check reads her prose rather than her entity ids.
    signal_retired_openings: str = Field(default="")

    # ---- TOOLS block (Option C hybrid, owner-ratified) -----------------------
    # Chat turns stay on whatever model_backend says (oauth = free daily driver);
    # TOOL turns always run on the metered API backend — the SDK backend is
    # chat-only. None ha_token = the home_control tool (and the whole action
    # path: router + subgraph) simply doesn't exist — same arming pattern as
    # discord_bot_token. n8n mapping: this is the 07-01 "HA Action" workflow's
    # credential check, done at construction time instead of per-execution.
    ha_base_url: str = "http://homeassistant.local:8123"   # HA Green on the LAN
    ha_token: SecretStr | None = None
    # csv of entity_ids the Brain may WRITE to during beta (reads unrestricted).
    # e.g. "light.office_lamp,switch.desk_fan". Empty = every write refused —
    # the tool exists but is read-only, which is a valid canary stage zero.
    ha_canary_entities: str = ""
    # HA_ROOM_ALIASES: owner-defined names for groups of allowlisted entities,
    # "name=entity,entity;name2=..." (2026-09-19, Chris by voice: "'office' means
    # the office lights AND the displays; 'office lights' means just the two
    # lights"). An alias wins over word-matching, so what a name means is wiring,
    # not something she has to remember turn by turn. Entities must still be on
    # the allowlist to be written.
    ha_room_aliases: str = ""
    # Her gap #101, passive half (Chris 2026-09-21 "3 is fine"): which rooms show
    # occupancy, as ambient context on the OWNER's private turns only. Ships DARK —
    # an always-on prompt block is a geometry change, and 2026-09-19 taught that those
    # get evaluated before they go live (the trailing-context regression). Presence
    # disclosure is an allowlisted surface, so presence_block gates it; this flag only
    # says whether the block exists at all.
    presence_context: bool = False
    presence_rooms: str = ""  # 'office=binary_sensor.x,...'; empty = presence.DEFAULT_ROOMS
    # #296 (Chris 2026-12-04 14:42 "both A and B"): her rooms' temperature, humidity and light. A = a short block on
    # the owner's private turns (his settled room + any room outside its own usual range), carried in presence's one
    # HA call and inside presence_block's fence, so it needs presence_context too. B = the watcher: one desk note when
    # a room stays clearly off for an hour, 07:00-22:00. Both ship dark; the go line turns them on.
    room_climate: bool = False
    room_climate_nudges: bool = False
    # SOMEBODY OUTSIDE, SAID OR WRITTEN (outside_watch.py; owner 12/31). outside_motion_entity is an input_datetime Home Assistant
    # sets when the detector beside the camera has found somebody, outside_seen_entity an input_text with what and where ("a
    # person, on the driveway side"), written just before it. One of them empty = off. outside_quiet_entity: one more time,
    # nothing is said until then ("pause the cameras"). outside_people: the household's person entities and the house's own
    # outer doors (csv): nothing is said for ten minutes after one of them changed, it is somebody's coming or going.
    outside_motion_entity: str = ""
    outside_seen_entity: str = ""
    outside_quiet_entity: str = ""
    outside_people: str = ""
    # WHAT THE HOUSE PUT ON HIS PHONE (phone_notes.py; owner 1/1): the sensor that keeps Home Assistant's last notifications to him
    # (attribute `notes`). She has the recent ones in front of her on his private turns. Empty = off.
    phone_notes_entity: str = ""
    # HER VOICE OUTSIDE (tools/say_outside.py; owner 12/31, step one: somebody at home asks her to tell them something).
    # The door beside the camera (garage-camera's say_door.py) and its key. One of them empty = the tool doesn't exist.
    say_outside_url: str = ""
    say_outside_key: SecretStr | None = None
    room_climate_rooms: str = ""  # 'office=sensor.emotion_air_office,...' (entity PREFIXES); empty = the defaults
    # Chris's whereabouts (approved 2026-10-03 after the BLE soak): his HA person and his
    # phone's settled room. Empty = no whereabouts line; read in presence's one HA call.
    presence_person_entity: str = "person.chris"
    presence_timezone_entity: str = ""  # Companion current-zone sensor; empty disables travel time.
    presence_geocoded_entity: str = ""  # Optional companion geocoded sensor; allowlisted fields only.
    # D92 (11/22): the welcome-home names his stops with Google Places nearby search (places.py). The key
    # lives in the rack environment only; unset = off (stops go as addresses, as in D85).
    google_places_api_key: SecretStr | None = None
    # Where the nearby tool reads GPS from (the HA person carries the phone's tracker). The
    # presence entity above may be a settled home/away sensor with no coordinates.
    presence_coords_entity: str = "person.chris"
    presence_settled_entity: str = "sensor.chris_settled_room"
    # The house alarm panel entity (e.g. "alarm_control_panel.panel"). Empty =
    # the control_alarm tool doesn't exist — same arming pattern as ha_token.
    # Owner-commissioned 2026-08-07; the tool itself carries the owner-only and
    # disarm-surface gates (see tools/alarm.py), this knob only turns it on.
    ha_alarm_entity: str = ""
    # The input_text helper the sticky_note tool writes (the household e-ink
    # note slot, e.g. "input_text.sticky_note_from_aerys"). Empty = the tool
    # doesn't exist. Owner-commissioned 2026-08-07, the night Sticky One woke.
    ha_sticky_note_entity: str = ""
    # name=entity csv of the household to-do lists the manage_list tool may
    # touch (e.g. "shopping=todo.shopping_list,tasks=todo.tasks"). Empty = the
    # tool doesn't exist. A closed map on purpose (owner requirement
    # 2026-08-08: she must be CONSISTENT about lists) — the tool refuses names
    # outside it, so items can't scatter into invented lists. A list called "fridge" or "freezer" also
    # keeps the day each thing went in (tools/todo_lists.py, DATED).
    ha_todo_lists: str = ""
    # name=entity csv of the per-person chore lists the chores tool may touch (owner ask 11/29,
    # the hallway planner's lists: "robin=todo.robin_chores,chris=todo.chris_chores"). Empty = the
    # tool doesn't exist. A closed map, like ha_todo_lists.
    ha_chore_lists: str = ""
    # The calendar the dinners tool reads and writes (owner ask 11/29, full set/change/clear allowed 11/30:
    # the hallway planner's "calendar.dinner", one all-day event per day). Empty = the tool doesn't exist.
    # One entity, never a list: no other calendar can be written.
    ha_dinner_calendar: str = ""
    # The household's cookbook (a Mealie server; owner 12/31): its address and an API token. Both set = the cookbook and
    # save_recipe tools exist. cookbook_screen_action is the Home Assistant action that works the recipe pages of a kitchen
    # screen ("esphome.<device>_aerys_cook"); empty = the cookbook without a screen.
    cookbook_url: str = ""
    cookbook_token: SecretStr | None = None
    cookbook_screen_action: str = ""
    # That screen's Home Assistant device id: a voice turn from it carries the page it shows. Empty = it doesn't.
    cookbook_screen_device: str = ""
    # The screens she can look through when somebody holds a thing up to one (owner 12/31, "camera yes"):
    # "device_id=camera.entity:esphome.<device>_aerys_look,...". Empty = the look_at_this tool doesn't exist.
    look_cameras: str = ""
    # The hallway planner's photo album as a Home Assistant media folder (#292, owner 12/07 20:43: "sending them to
    # Aerys to upload them is neat"): put_on_planner uploads a photo sent to her there, e.g.
    # "media-source://media_source/local/hallway_photos" (the env name keeps "fridge" from before his 12/08 rename). Empty = the tool doesn't exist. One folder, never a list.
    ha_fridge_album: str = ""
    # csv of calendar entities the calendar_events tool may read (gap #27,
    # owner-blessed 2026-08-07). Empty = the tool doesn't exist. An explicit
    # ALLOWLIST on purpose, never auto-discovery: the hub aggregates calendars
    # other integrations sync — including other people's shared calendars —
    # and reading those into replies would leak schedules the owner never
    # asked her to know. e.g. "calendar.personal,calendar.home".
    ha_calendar_entities: str = ""
    # csv of the calendars calendar_edit may ADD events to and change (fence audit item 4, owner 12/14:
    # "give her add and change"; removing an event stays his). Only his own calendars, and only ones also
    # in ha_calendar_entities (any other is left out). Home Assistant can't tell his own calendar from a
    # shared one he can write to, so the list is named, like the read list. Empty = the tool doesn't exist.
    ha_calendar_write_entities: str = ""
    # Optional generic `timer.*` helper entity for the timer tool's NO-DEVICE
    # fallback (text/DM/CLI turns carry no originating satellite, so there is no
    # native LED-wheel timer to start). None = no fallback: the tool honestly says
    # it can't set a device timer from a text channel instead of pretending. When
    # set (e.g. "timer.aerys_fallback"), it starts that non-visual helper as a
    # best-effort background timer and is honest it won't ring on a speaker. Arms
    # nothing on its own — the timer tool itself is gated on ha_token like the
    # rest of the home half.
    ha_timer_fallback_entity: str | None = None
    # A wall screen's copy of a room speaker's timers (owner ask 11/30: the kitchen speaker's timer
    # counting down on the hallway planner). The entity is one Home Assistant state she writes
    # (e.g. "sensor.kitchen_timers"); the devices are the csv of voice-device ids whose timers go
    # there. Both must be set or nothing is written. See tools/timer_mirror.py.
    ha_timer_mirror_entity: str | None = None
    ha_timer_mirror_devices: str = ""

    # ---- MUSIC (Music Assistant + Spotify, the 07-01 Play Music rebirth) -----
    # Natural track-change commentary; spoken volume defaults to the player setting.
    dj_breaks: bool = True
    # D53 (11/14): Music Assistant's own MCP server and its per-client token. Since #334 (12/18) that is MA's
    # BUILT-IN server, http://<MA host>:8095/mcp (not the community add-on at /mcp/v1). The token is the same
    # token, minted in MA and revocable there. Empty = no likes/library/playlists/queue reads; the
    # music tool's Home Assistant half works either way.
    ma_mcp_url: str = ""
    ma_mcp_token: SecretStr | None = None
    # D54 (11/15): his additions to what a wake-up never touches on its own (entity ids or words,
    # comma-separated), on top of the alarm, locks and the garage.
    autonomy_blocked: str = ""
    dj_cooldown_s: float = Field(default=900, ge=0)
    dj_announce_volume: int | None = Field(default=None, ge=1, le=100)
    # The Music Assistant CONFIG ENTRY id in HA (Settings → Devices & Services →
    # Music Assistant) — music_assistant.search requires it. Empty = the music
    # tool doesn't exist this boot, same arming pattern as every optional half.
    ha_music_config_entry: str = ""
    # csv of "device_id=media_player_entity" pairs mapping an originating
    # satellite's device_id to the Music Assistant player in THAT room — the
    # owner spec: music plays on the device that heard the request. Same CSV
    # convention as ha_satellite_map. This map is ALSO the complete allowlist of
    # speakers the tool may drive; named targets resolve against it and nothing
    # else.
    ha_music_players: str = ""
    # Where music goes for turns with no originating device (text/DM/CLI).
    # None = those callers are asked to name a speaker instead of guessing.
    ha_music_default_player: str | None = None
    # Whose music plays when someone else at home asks (owner 12/05: "her voice controls her spotify"): csv of
    # "person_id=username/instance_id". username is that person's own Music Assistant user, whom Home Assistant's
    # Music Assistant actions act as; instance_id is their Spotify source there ("spotify--AbCd1234"), used to check
    # that what came back is theirs. Only for people other than the owner. Empty = everyone at home plays from the
    # owner's library, exactly as before. Music Assistant keeps the libraries apart, not the brain: the owner's source
    # must not be shared with that user, nor theirs with anyone else.
    music_accounts: str = ""
    # His phone's media (board #264): the Home Assistant notify service name (no "notify." prefix)
    # and the phone app's media-session sensor entity. Both set = she can pause/resume/stop/skip what
    # is playing on his phone when he asks. Empty (the default) = no reach to the phone.
    ha_phone_notify: str = ""
    ha_phone_media_sensor: str = ""
    # Starting music on his phone (#264): Home Assistant's Spotify player entity, and the name his phone
    # has in that player's list of places to play. Both set = she may start a song there while Spotify
    # on the phone is reachable. Empty (the default) = she can only control what is already playing.
    ha_phone_spotify_player: str = ""
    ha_phone_spotify_source: str = ""

    # The house's weather entity — get_weather reads current conditions and
    # forecasts from it (weather.get_forecasts). Local weather must come from
    # HERE, not web search (the town-in-Switzerland incident, 2026-07-19).
    ha_weather_entity: str = "weather.forecast_home"

    # ---- KAEL DESK LINE (gap #14 — her own ask, 2026-07-25) ------------------
    # Kael's channel-server endpoint for real-time pings (e.g.
    # "http://<host>:8399/aerys/message") + her lane's bearer token. Both set =
    # the message_kael tool arms; either None = tool absent, zero cost — same
    # arming pattern as every optional half. Address and token stay in the
    # environment: a LAN IP and a credential, and this repo is public.
    kael_desk_url: str | None = None
    kael_desk_token: SecretStr | None = None
    # KAEL TICKETS (board #176): every message_kael opens one (tickets.py). These are the
    # watcher's clocks: remind Kael once after nag_after_h without an answer, and tell the
    # owner once after tell_owner_after_h when it was his ask. D15 on #176 is the owner's
    # call; these are the proposed defaults, so his word is a setting, not a rebuild.
    kael_ticket_nag_after_h: float = 4.0
    kael_ticket_tell_owner_after_h: float = 24.0
    # The owner's quiet hours, Eastern (#174, 2026-11-07: "quiet hours between 9PM and
    # 9 AM"). Inside them a message she owes him arrives as silent text, never spoken.
    owner_quiet_start_hour: int = 21
    owner_quiet_end_hour: int = 9
    # WARM_HEADS (#350, warm_heads.py): send her fixed opening again before the hour it is kept for runs out, so the
    # first thing asked after a quiet hour is not 2.4 s slower. One small call an hour per opening, on the plan, never
    # the paid key; only between these hours (Eastern), and not after this many hours
    # without a word to her (each person's own newest one: two and a half times as long). Needs PROMPT_CONTEXT_TRAILING.
    warm_heads: bool = False
    warm_heads_start_hour: int = 7
    warm_heads_end_hour: int = 24
    warm_heads_idle_stop_h: float = 12.0
    # HIS MORNINGS FROM HIS PHONE (D74, the owner 2026-11-19, board #177; wake.py): with both of his
    # phone's sleep sensors named (the companion app's sleep confidence and sleep segment), quiet
    # hours end when he's UP (the settled room, presence_settled_entity, leaves wake_bedroom_room
    # after the night's wake) instead of at owner_quiet_end_hour, which stays the fallback; awake
    # but not up, what she held overnight arrives as quiet text; asleep by day holds her like a nap.
    # Empty = off (the fixed hours). Entity ids stay in the environment (this repo is public).
    wake_sleep_confidence_entity: str = ""
    wake_sleep_segment_entity: str = ""
    wake_bedroom_room: str = "bedroom"
    # D75 (the owner 11/19 10:45, "set time of 11 am would be nice"): awake but still in the bedroom,
    # her voice comes back at this hour at the latest (Eastern), up or not.
    wake_awake_quiet_until_hour: int = 11
    # The owner's meetings (D15, 11/08: "doesnt speak over voice while a meeting is active
    # and speaks at the next window with a 10 minute buffer"). A csv of HA calendar entities
    # whose TIMED events are meetings (all-day entries never count); while one is on, and for
    # owner_meeting_buffer_min after it ends, nothing she says unprompted is spoken out loud.
    # The entity ids stay in the environment (they can name an employer; this repo is public).
    owner_meeting_calendars: str = ""
    owner_meeting_buffer_min: int = 10
    # THE REACH-OUT DESK (board #176, Stage 2; the owner's D4/D6, 2026-11-08): everything
    # she starts herself goes through one desk (reach.py). reach_daily_budget = unsolicited
    # reach-outs a day before he has said otherwise (he steers it in words; his word lives
    # in v2_reach_prefs). reach_room_devices = 'office=<device_id>,...': the satellite to
    # speak through in each room the house can place him in (ids stay in the environment).
    # reach_follow_through_min: a spoken message he doesn't answer gets a text copy.
    reach_daily_budget: int = 5      # his 12/14: "move to 5" (was 3, his 11/08 starting point)
    reach_room_devices: str = ""
    reach_follow_through_min: int = 5
    # The quiet surface (company mode): an HA notify service ("mobile_app_<device>"), shown on his
    # phone, watch and glasses. Empty = storm_notify_service's; neither = a Discord text instead.
    reach_notify_service: str = ""
    # A safety warning (a storm WARNING) inside quiet hours breaks through as a text that
    # buzzes, not out loud in the bedroom; true speaks it where he is, as by day. The
    # owner's call (board #176); off until he makes it.
    reach_safety_voice_at_night: bool = False
    # #325 (the owner, 12/15 19:51, on her own ask): a SAFETY warning is said on every working speaker in
    # reach_room_devices, not only in the room he is in; and one said on a speaker that is turned all the way
    # down (its player in ha_music_players reads muted or volume 0) also buzzes his phone at once. On by his
    # word; false puts it back to the one room. The night rule above is untouched: no voice in quiet hours.
    reach_safety_house_wide: bool = True
    # HER MORNING BRIEF (brief.py; the owner, 2026-11-08: "her voice morning brief hits in the
    # office when she first detects me in there after waking"). Spoken once a day in brief_room
    # (it needs a speaker in reach_room_devices), between brief_start_hour and
    # brief_cutoff_hour Eastern; before brief_solo_hour it also needs proof he's up: one of
    # brief_wake_entities moved this morning (an automation's last run, or a sensor that's on
    # and came on), or he talked to her. brief_calendars: personal calendars (titles spoken);
    # the work ones are owner_meeting_calendars (times and titles, never contents). Entity ids stay in the
    # environment. Off unless morning_brief is true.
    morning_brief: bool = False
    # D100 (Chris 11/25 12:48, "yes to both Tidy and Reflect"): her sleep, nightly at 03:30 Eastern in the
    # --serve process (sleep.py). Tidy only PROPOSES (v2_memory_proposals; he approves on the dashboard,
    # Kael applies with `python -m aerys_v2.workers sleep-apply`); Reflect writes her note to v2_reflections,
    # which feeds nothing until he has read the first week. her_sleep_judgements caps Jev questions a night.
    her_sleep: bool = True
    her_sleep_judgements: int = 600
    # WorldWeave → ToneCraft, step 0 SHADOW (#302/#306/#291; his six calls 12/13 10:39). A timer runs
    # `python -m aerys_v2.workers world-sit --sitting morning|midday|evening`: a snapshot of real signals and her own
    # paragraph, saved to v2_world. Nothing reads that table on a turn. Off = the worker does nothing.
    worldweave: bool = False
    # 'label=entity_id,...': the house readings she is shown (an allowlist; kept in .env, never here: public repo).
    worldweave_ha_entities: str = ""
    # 'Source name=https://feed.url,...': RSS/Atom feeds; titles and short summaries only, fenced as outside text.
    worldweave_news_feeds: str = ""
    # #306, her free time with his vault (read-only) inside a sitting. On with WorldWeave (Chris 12/13 11:57: "i
    # thought this was the point of #306?"); its own switch so he can turn just this off.
    worldweave_vault: bool = True
    # Step 1 (mood.py; Chris 12/21 19:25): her latest mood paragraph rides her chats, only when she is alone with him
    # (his DMs, desk and lens; never voice, a room, or a turn she starts). Off until he turns it on.
    worldweave_mood: bool = False
    # What she writes "For Chris" at the end of a sitting is brought to him (findings.py; Chris 12/24, asked if she may:
    # "sure"): in her own words, through the reach-out desk, written to him and never said aloud. Set it for all
    # her containers (.env): only --serve brings them, but "stop sending me these" is heard on Discord and Telegram too.
    # The first run starts at the newest sitting. Off = the line is only saved, as before.
    worldweave_tells: bool = False
    # She looks around by herself (#356; looks_around.py): "" off, "shadow" (her glances are only written down), "live".
    looks_around: str = ""
    brief_room: str = "office"
    brief_start_hour: int = 5
    brief_solo_hour: int = 8
    brief_cutoff_hour: int = 13
    brief_wake_entities: str = ""
    brief_calendars: str = ""
    brief_weather_entity: str = "weather.forecast_home"
    # HER EVENING HEADS-UP (brief.py): a sentence or three about tomorrow, once an evening from
    # evening_start_hour until five minutes before quiet hours, in one of evening_rooms (never
    # the bedroom) when the house places him there, and only when tomorrow has an early start,
    # something personal, or rain. Same calendars and forecast as the brief. Off unless
    # evening_heads_up is true.
    evening_heads_up: bool = False
    evening_rooms: str = "office,kitchen"
    evening_start_hour: int = 19
    # FOLLOW-UPS (followups.py; the owner's C, 2026-11-08): she checks back when he said yes to
    # her offer, and checks in, unasked, about appointments on his personal calendars
    # (brief_calendars; never the work ones) and things he said he'd do. followup_plans: the
    # plan miner's mode, "shadow" (written, never said: the default until its extractions have
    # been read), "live", or "off". Off unless followups is true.
    followups: bool = False
    followup_plans: str = "shadow"
    # HER OWN WAKE-UPS (wakeups.py; D40/D41, 2026-11-12): she sets herself one-off or recurring
    # wake-ups for any task (wake_me), and when one fires she runs one unattended action turn and
    # tells him (an owed answer through the reach desk), stays quiet, or ends it. The rails, the
    # owner's defaults ("we can adjust later"): at most wakeup_max_active active, fires at least
    # wakeup_min_interval_minutes apart, wakeup_default_days to its end unless she sets one and
    # at most wakeup_max_days; per run wakeup_step_limit graph steps and wakeup_timeout_minutes of
    # wall clock. Off unless wakeups is true (the tool, the wake graph and the runner).
    wakeups: bool = False
    wakeup_max_active: int = 10
    wakeup_min_interval_minutes: int = 5
    wakeup_default_days: int = 7
    wakeup_max_days: int = 365
    wakeup_step_limit: int = 40
    wakeup_timeout_minutes: float = 10.0
    # HER WELCOME-HOME HELLO (welcome.py; board #178; the owner, 2026-11-09: "the 30+ minutes
    # away works for me", and "she could be inquisitive if i left without anything on the
    # schedule or she could ask how my appointment went"). When welcome_home_entity (his
    # settled home/away sensor) turns home after welcome_home_away_minutes or more away (by
    # HA's own history), and the house settles him in one of welcome_home_rooms (empty = every
    # room with a speaker but the bedroom) within welcome_home_settle_minutes, she says hi
    # there; it carries the morning brief when that's still due. Entity ids stay in the
    # environment. Off unless welcome_home is true.
    welcome_home: bool = False
    welcome_home_entity: str = ""
    welcome_home_away_minutes: int = 30
    welcome_home_settle_minutes: int = 20
    welcome_home_rooms: str = ""
    # THE OWNER'S APPROVAL BUTTON (approvals.py; D10 11/08, D12 11/09): things she may only do
    # once he taps Approve on a Discord button (the Discord gateway posts it to his DMs; an HA
    # notification says one is waiting). approvals_owner_discord_id overrides his linked Discord
    # identity (the id stays in the environment). Off unless approvals is true.
    approvals: bool = False
    approvals_owner_discord_id: str = ""
    approvals_person_discord_ids: str = ""
    # WHAT WAITS FOR HIS TAP (hands_gate.py; D10 11/08, D12 11/09, #324 12/14), on that button: a home
    # job from a voice she wasn't sure was his (a strong match starts one directly), and her first
    # message to anyone new. home_read_only_agents is read by nothing since 12/24; it waits for his word
    # on the unsure band. Off unless hands_gates is true and approvals is armed.
    messages_as_herself: bool = False  # D12/D27: explicit opt-in only
    message_people: str = ""  # comma-separated person UUIDs; deployment env only
    hands_gates: bool = False
    home_read_only_agents: str = ""
    # Separate home-job grant: person UUID=home project, comma separated.
    home_job_members: str = ""
    # HER LONG JOBS AT HOME (home_jobs.py; board #176, s3-02): her create_agent loop
    # starts jobs on her home body through LangChain's AsyncSubAgentMiddleware, at home_url with
    # home_api_token, behind the D10 gate above. Off unless home_jobs is true AND the gate is armed.
    home_jobs: bool = False
    # HER HOME BODY SAYS "I'M DONE" (home_notices.py; board #176, Stage 3). The home server
    # POSTs a done-notice to /home-notice with home_webhook_token (its own token: the home body
    # never holds api_token); she tells the owner through the desk. home_url + home_api_token
    # let her read the job's task and report back from the home server (without them the
    # notice goes on what it says itself). Addresses and tokens stay in the environment. Off
    # unless home_notices is true.
    home_notices: bool = False
    # Board #276 (her home jobs as her own work): her own record of a job is closed when the home body's
    # notice arrives, not when she next looks at it. Off unless set.
    home_job_close_record: bool = False
    # Board #276, the owner's ruling 2026-11-29: a finished job reports back to HER. Its report is
    # screened for writing that tries to direct her (report_screen.py, needs typesafe_api_key); a report
    # in doubt goes back to her home body once for a plain rewrite; a clean one is put in front of her
    # with her conversation, and she takes a turn of her own, all her tools in hand, to tell him and to
    # act on it. The old tool-free line stays as the fallback. Off unless set.
    home_job_her_turn: bool = False
    # Board #335: she may put a home job on the local model on her home machine (home_jobs.HOME_LOCAL_AGENT). Needs a
    # home server that knows where the engine is; without one it refuses the job and she says so. Off unless set.
    home_job_local: bool = False
    home_webhook_token: SecretStr | None = None
    home_url: str = ""
    home_api_token: SecretStr | None = None

    @field_validator("home_webhook_token", "home_api_token", mode="after")
    @classmethod
    def _blank_home_token_is_none(cls, v: SecretStr | None) -> SecretStr | None:
        # Same fail-closed rule as api_token: a blank token is no token, never "Bearer ".
        if v is not None and not v.get_secret_value().strip():
            return None
        return v

    # ---- HIS TYPED LINE AT HIS DESK (POST /desk; Chris 11/28: "go on the build, own key") ----
    # The window beside her on his desktop sends what he types to /desk with desk_token: a key of its own,
    # because api_token opens every route (voice, Kael's notes and tickets) and must not sit on a desktop.
    # The door does one thing: a typed turn from the owner on his own thread, in his own space (his ruling:
    # "like my DMs"). Unset = the door answers 503.
    desk_token: SecretStr | None = None

    @field_validator("desk_token", mode="after")
    @classmethod
    def _blank_desk_token_is_none(cls, v: SecretStr | None) -> SecretStr | None:
        if v is not None and not v.get_secret_value().strip():
            return None
        return v

    # ---- PANEL FACE (reTerminal desk avatar) ---------------------------------
    # The panel's state endpoint (e.g. "http://<panel-ip>:8300/state"). When set,
    # the brain mirrors each turn's phase onto her face: working while tools
    # grind, speaking while words play, mood-idle after. None = no panel, zero
    # cost — same arming pattern as every optional half. The address stays in
    # the environment: it's a LAN IP and this repo is public.
    panel_state_url: str | None = None
    # Face remap (owner ask 2026-10-24: her photoreal faces in place of the sprites). csv of
    # "state=file" pairs applied just before a state goes out, e.g.
    # "neutral_idle=wideidle,neutral_speaking=widetalk". States not listed go out unchanged,
    # so a partial face set falls back to the sprites, and the panel still prefers a
    # "<world>__<file>" clip when one is installed. Empty = no remap.
    panel_face_map: str = ""
    # A second listener for the face pushes (owner ask 2026-11-27): the same state and
    # caption the panel gets, posted to this URL too, with the state name as it stands before the face
    # remap. His desktop uses it to react when he talks to her on the office satellite and
    # to print her words. Needs panel_state_url; None = no mirror. A LAN address: env only.
    panel_mirror_url: str | None = None
    # #270 (owner 12/08 17:11 "yes to all 6"): her key for her desktop hands, the named actions her ear on his desktop
    # does (tools/desk_hands.py). The ear checks the same key from its own file, then his settings switch. None = the
    # desktop tool isn't armed.
    desk_hands_key: SecretStr | None = None
    # With the mirror, also tell it where her real voice is playing from (the short-lived
    # address Home Assistant hands the satellite), so the desktop can read her actual voice
    # level. Asked of Home Assistant on the pusher's thread, only when she speaks; needs
    # ha_token. False = the mirror gets state and words only.
    panel_mirror_audio: bool = False
    # With the mirror, also send it two counts (desk_signals.py; owner ask 2026-11-28): how many things
    # she is working on (home jobs, wake-ups) and how many wait on him (approvals, a home job paused
    # at a check-in). Counts only. False = the mirror gets no counts.
    desk_signals: bool = True
    # "While you were out" on his desktop (desk_away.py; owner 2026-11-29): when his phone settles back
    # in desk_away_room after at least desk_away_minutes elsewhere (the same settled-room signal his
    # welcome home uses, presence_settled_entity), the mirror listener is sent what was said aloud in
    # the house meanwhile and how many things wait on him. Needs panel_mirror_url and ha_token. False =
    # nothing is sent.
    desk_away: bool = True
    desk_away_room: str = "office"
    desk_away_minutes: int = 15
    # Her evening heads-up, also as a card on his desktop (desk_cards.py; owner 2026-12-02, her pop-up cards
    # step 2): once it has been said aloud in a room, the mirror listener is sent the words the room heard,
    # under the same rule as desk_away (spoken in a room, not text-only, nothing while he has company set).
    # Needs panel_mirror_url and a database. False = no cards are sent. OFF since 12/02 19:05 (the owner, after
    # the first real one: "it was basically a text regurgitation of what was in her chat window"); her own card
    # tool (show_card) makes the card at heads-up time instead, and the away card still lists the heads-up.
    desk_cards: bool = False
    # Her circadian rhythm (owner ask 2026-07-19): the --serve container runs a
    # presence watcher that darkens the panel when this occupancy entity goes
    # off AND the listed lights are out (the vacancy automation's fingerprint),
    # and wakes it with a little emote when occupancy returns. Empty = no
    # watcher — same arming pattern as every optional half.
    panel_presence_entity: str | None = None
    panel_presence_lights: str = ""
    # Owner ask 2026-09-03: wake like the LIGHTS do. The occupancy group above
    # is PIR-OR-mmWave, and the mmWave half trips on the HVAC kicking on — 13-19
    # phantom wakes a night with the office door shut. The lights only wake on a
    # PIR edge and let the group HOLD them; the panel now does the same: any of
    # these entities reading "on" (with occupancy on) is required to WAKE her,
    # while the group alone may keep her awake. Empty = legacy wake-on-occupancy.
    panel_wake_entities: str = ""
    # Owner ask 2026-10-25: "dimming the screen with her sleepy face when the room
    # is vacant" instead of a dark screen. N = backlight percent while she dozes
    # (os24 firmware takes {"on":true,"brightness":N}); 0 = the old dark sleep.
    panel_sleep_brightness: int = 0
    # Her worlds (owner ask 2026-09-26): the presence watcher picks a world from
    # the sun and ha_weather_entity and POSTs it to the panel's /world; the panel
    # plays "<world>__<state>" clips where they exist. False = plain clips only.
    panel_worlds: bool = False
    # Owner ask 2026-10-28: "amusing idles ... maybe like... 10x a day".
    # CSV state:seconds for rare surprises; empty = off.
    panel_surprises: str = ""
    panel_surprises_per_day: int = 10
    # Speaker redirect (owner ask 2026-09-26): csv "device_id=http://host:port" — a
    # satellite whose speaker is gone speaks through a player service on another
    # machine (aerys-speaker on Leviathan). Replies are rendered by HA in the Assist
    # pipeline's voice (engine/voice below) and the audio URL is sent there.
    voice_speaker_redirect: str = ""
    voice_speaker_token: SecretStr | None = None
    ha_tts_engine: str = "tts.elevenlabs_text_to_speech"
    ha_tts_voice: str = ""
    ha_tts_language: str = "en"

    # ---- STORM WATCH (owner ask 2026-08-17) -----------------------------------
    # Gulf-coast hurricane season, tiered so awareness beats the prep crowds:
    # NHC outlook bands days ahead, new named storms, and official NWS
    # watches/warnings for the exact home point. "lat,lon" — empty = no
    # watcher, zero cost (the standard arming pattern). The point stays in
    # the environment: it is a street address in disguise.
    storm_watch_latlon: str = ""
    # csv of EXACT NWS event names to alarm on; empty = the built-in set
    # (Hurricane/Tropical Storm/Storm Surge/Tornado families + a couple of
    # exact warnings — see storm_watch.py).
    storm_alert_events: str = ""
    # HA notify service for the phone leg (e.g. "mobile_app_<device>");
    # empty = Discord DM only.
    storm_notify_service: str = ""

    # ---- SPOKEN FOLLOW-UP (voice actions) ------------------------------------
    # Owner rule (2026-07-03): if a device action completes within this many
    # seconds of the ack going out, the spoken follow-up is SKIPPED — the light
    # changing IS the feedback. Slow actions and FAILURES are always spoken.
    # The follow-up lands in thread history either way (silent record).
    voice_followup_skip_s: float = 6.0
    # Owner ruling 2026-10-01 (Chris, by voice: "When I ask you to turn off the
    # lights, you don't reply at all. I don't get a message from you saying that
    # you've actually turned them off or turned them on."): a successful device
    # write ALWAYS gets its spoken confirmation, fast or slow. This overrides the
    # skip above for clean writes. His 2026-09-19 ask (no ack on plain device
    # commands, REFLEX_DIRECT_SILENT_ACK) still stands: the confirmation comes
    # AFTER the write, the ack before it stays gone. VOICE_CONFIRM_WRITES=false
    # restores the 2026-07-03 silent-success rule.
    voice_confirm_writes: bool = True
    # False-wake grace (owner ask 2026-08-27): when the router judges a
    # voice/lens capture was never directed at Aerys, drop it silently instead
    # of answering into someone else's conversation. Kill-switch: set
    # VOICE_DROP_UNADDRESSED=false to disarm instantly — the router keeps
    # judging (receipts continue), the drop just stops happening.
    voice_drop_unaddressed: bool = True
    # Conversation-in-flight window for the drop gate (owner design, 2026-08-27
    # after the v1 over-drop: "her silence gate should be aware I'm already
    # talking to her within the last couple minutes"). A completed turn on the
    # same thread within this many seconds means a conversation is live and the
    # gate stands down — only COLD captures (the actual false-wake case) get
    # judged. Seconds.
    voice_drop_conversation_window_s: float = 180.0
    # Voice latency (12/20): a voice banter turn starts its reply BESIDE the router (about 1 s, up to 3 s) instead
    # of after it. Until the router says chat, the early run may only think: its tools and its words wait, and on
    # action / cancel / drop its model call is cancelled and it leaves nothing behind (speculation.py).
    # Only on the streaming voice door and only with voice on the oauth pool (speculation.enabled_for): there an
    # early call is cancelled for real. VOICE_ROUTER_PARALLEL=false: the reply starts after the router, as before.
    voice_router_parallel: bool = True
    # #324: her long-term memory in a spoken conversation, for a voice the recognizer placed (voice_recall.py). Her first
    # pass gets the memories found by the sentence's own words (about 45 ms, no outside call); once a tool has run, the
    # full recall, as in typed talk. VOICE_FULL_RECALL=false: the short profile only, as before.
    voice_full_recall: bool = True
    # #330 (Chris 12/18): a satellite listening WITHOUT a wake word (its "Listen without wake word" switch on; HA's
    # aerys_conversation sends ambient=true). ambient.py decides at the door, before the turn exists. A cold sentence
    # is answered at or above answer_at (answer_named_at when her name is in it); within follow_up_s of her last reply
    # on that speaker, the lenient D90 bar applies instead. Tuned from the decision log during the office trial.
    # Chris 12/20 (the layered design): with voice ID, her name, loudness and her own choice to stay quiet behind it,
    # Jev need not be ultra strict: 0.4 (was 0.6; the 12/20 office test caught 6/6 at 0.4 with 1/41 false).
    voice_ambient_answer_at: float = Field(default=0.4, ge=0, le=1)
    # A guest who got in by saying her real name keeps the strict cold bar (12/20 option B): it is not relaxed with his.
    voice_ambient_guest_answer_at: float = Field(default=0.6, ge=0, le=1)
    voice_ambient_answer_named_at: float = Field(default=0.35, ge=0, le=1)
    voice_ambient_follow_up_s: float = Field(default=30.0, ge=0)   # Chris 12/18 20:23: "30s instead of 60s"
    # Within follow_up_s of her answer, when she asked him nothing: his next sentence needs only this (Chris 12/18).
    voice_ambient_follow_up_at: float = Field(default=0.3, ge=0, le=1)
    # #330 item 4 (12/18): her local gate on Leviathan (aerys-gate). Set both to ask it BESIDE Jev in shadow: one log
    # line per sentence with both scores and whether they agree. It never decides a turn yet.
    voice_ambient_local_gate_url: str = ""
    voice_ambient_local_gate_token: SecretStr | None = None
    # #330 (1/2): a newer Jev beside the one that decides, scores in the log only, never the words. On 153 labelled lines
    # 1.16 let half as many wrong ones through at the same hit rate; only 6 of them were real room lines. "" = off.
    voice_ambient_newer_model: str = "jev-1.16.0"
    # The voice devices (HA device ids, csv) that can listen without a wake word. A turn from one of them that comes
    # without the ambient mark at all (an older HA component, or a switch it couldn't read) counts as ambient, so a
    # missing flag never means "answer everything". An explicit ambient=false (the switch is off) is honoured.
    voice_ambient_devices: str = "185bd720dd074d798a6094ad4f22e525"
    # #330 (Chris 12/19 19:13, another household voice approved; 19:17 "keep the config the same so i can tune it
    # once"): enrolled voices (names from voice_speaker_persons) that may also use the no-wake-word office, under exactly
    # his rules. Empty = only the owner. Their scored named voice passes; their unsure, carried or guessed clips do not.
    voice_ambient_people: str = ""
    # #330 (12/24): the occupancy sensor of the room an open microphone stands in, csv of
    # "<device_id>=<room>:binary_sensor.x". When it has seen nobody for three minutes, she is told so beside the words
    # themselves (mic_room.py). Only for a room with a door. Empty = never asked, never said. Needs ha_token.
    voice_ambient_room_sensors: str = ""
    # #330 heard cue (12/20): with no wake word the satellites stay quiet while they listen and think, so the 5-9 s
    # before her answer looked the same as being ignored. csv of "device_id=domain.service" pairs (an ESPHome api
    # action per satellite, e.g. "esphome.office_satellite_heard_cue"): the moment the door lets a no-wake-word
    # sentence in, it calls that device's service so the ring shows she heard it. Fire-and-forget, never part of
    # the turn. Empty = nothing is called. Needs ha_token. A satellite whose one action shows any effect names it
    # after a "?" (12/29, the living room): "esphome.living_room_voice_effect?effect=Pulse".
    voice_heard_cue_map: str = ""
    # #361 (1/1/2027): csv of device ids Home Assistant cannot announce on, but which keep their voice channel open and
    # show her words (his watch). A late answer to a turn from one goes back down that channel (answer_here.py), and her
    # words go there without emotion tags. Empty = nothing changes.
    voice_answer_here_devices: str = ""
    # The assist satellite entity that speaks follow-ups (e.g.
    # "assist_satellite.home_assistant_voice_..._assist_satellite").
    # None = no spoken follow-ups (history-only) — same arming pattern as every
    # other optional transport.
    ha_announce_entity: str | None = None
    # csv of "device_id=entity_id" pairs mapping a ConversationInput.device_id to
    # the assist_satellite entity that should speak follow-ups FOR that device.
    # Empty or an unmapped device_id falls back to ha_announce_entity (today's
    # single-satellite behavior) — never a silent drop. Same CSV convention as
    # ha_canary_entities.
    ha_satellite_map: str = ""
    # The pendant (12/27): where an answer she finishes later is handed to its door, and the key for that one thing.
    # Unset = such an answer stays unsaid (and is recorded so); it never goes to a room's speaker instead.
    pendant_say_url: str = ""
    pendant_say_key: SecretStr | None = None
    # csv of entity-id prefixes for the owner's own phone and watch readings (D47, 11/14): her HA reads
    # show them only to him in his own rooms (a DM, his voice, his glasses), never a room others read.
    # Kept in .env, never here (public repo). Empty = no reading is held back.
    ha_private_entities: str = ""
    # Switches that are really lamps (owner decision 2026-11-28): a guest speaking in the house may
    # switch the lights in any room, and some rooms are lit through smart plugs. csv of switch ids;
    # only ones that are also on ha_canary_entities count. Every other switch stays his alone.
    ha_guest_light_switches: str = ""
    # The whole house (owner 12/14: "13. yeah lets do it"): on his own turns home_control changes anything Home
    # Assistant has, by its exact id (tools/home_control.py whole_house_tool). ha_canary_entities stays the names she
    # knows, and all that a guest, the household, an unplaced voice or a wake-up reaches. Off = the known list only.
    ha_whole_house: bool = False
    # csv of "device_id=domain.service" pairs for SPEAKERLESS voice devices
    # (e-ink displays): a follow-up for a mapped device is WRITTEN to its
    # screen via that HA service (an ESPHome user action, e.g.
    # "esphome.reterminal_sticky_show_followup") instead of spoken or fired
    # as a phone event. Checked after the satellite map, before the phone
    # fallback. Owner ask 2026-08-08: the Sticky rendered her ack but her
    # final reply only reached speaking surfaces.
    ha_display_followups: str = ""
    # D93 (11/22 20:21): her unsolicited spoken lines (the reach desk, Kael notes, owner reach) open with HA's
    # chime: it wakes a speaker that slept through the quiet and says she's about to speak. Off: as before.
    reach_chime: bool = True
    # csv of ConversationInput.device_ids that are SHARED HOUSEHOLD surfaces
    # (the Stickies): turns from them carry a speaker-may-not-be-the-owner
    # prompt block. The Bearer still authenticates the DEVICE as owner infra —
    # this only corrects the social assumption. Empty = feature off.
    # Entries are "device_id" or "device_id=Label" — a label lets her name
    # WHICH surface is speaking (Sticky One/Two/Three).
    ha_shared_surface_ids: str = ""

    # Embeddings seam — mirrors the n8n "Generate Embedding" HTTP Request node:
    # OpenAI-compatible /embeddings via OpenRouter (memory.EMBED_MODEL =
    # openai/text-embedding-3-small, 1536-dim). The model MUST match what the
    # write pipeline stored in memories.embedding, or cosine distance compares
    # apples to bananas. base_url is a setting so a different OpenAI-compat host
    # (or a local embedding server) is a .env change, not a code change.
    # None api_key = the memory half of context stays empty (profile still works).
    embeddings_api_key: SecretStr | None = None
    embeddings_base_url: str = "https://openrouter.ai/api/v1"

    # Web search seam — mirrors V1's `tavilyTool` community node (credentials
    # iZxeoPSLwObXXEGN / PRAECj0Em1imOqmW) that hung off the research sub-agent.
    # None = the search_web tool (and, if it is the only armed half, the whole
    # action path: router + subgraph) simply doesn't exist — same arming pattern
    # as ha_token and embeddings_api_key. When set, the action agent can look up
    # current events / news / weather / prices instead of guessing from stale
    # training knowledge.
    tavily_api_key: SecretStr | None = None

    # Page-reading seam — Firecrawl returns main-page text beyond search snippets.
    # None = read_web_page disarmed (tool and overlay both absent).
    firecrawl_api_key: SecretStr | None = None

    # Owner Gmail: independent on-request reads and unsigned create-only drafts.
    # Shared readonly+compose credentials; neither switch schedules inbox watching.
    gmail_read: bool = False
    gmail_drafts: bool = False
    gmail_drafts_client_id: str | None = None
    gmail_drafts_client_secret: SecretStr | None = None
    gmail_drafts_refresh_token: SecretStr | None = None
    gmail_drafts_from: str | None = None
    # #255: his mailbox through Google's Gmail MCP server (gmailmcp.googleapis.com/mcp/v1self) instead of the REST API.
    # Off until the Gmail MCP API is on in his Google project and his OAuth client is marked as an AI agent.
    gmail_mcp: bool = False
    # D84 (#293): the read-only vault search on Leviathan, used only by glasses conversation mode. Both unset = no
    # vault in conversation mode (the tool is never built).
    vault_query_url: str = ""
    vault_query_token: SecretStr | None = None
    # D84 (#293): glasses conversation mode (a read-only graph + /conversation/cue for the bridge). Off by default.
    conversation_mode: bool = False
    # D84 widened (owner 12/05 18:25/18:31): the surfaces where search_vault joins her MAIN graph, for him only
    # (vault_reach.py), e.g. "discord_dm,telegram_dm,voice". Empty = off. Needs vault_query_url + token too.
    vault_search_channels: str = ""
    # #305 (owner 12/06 20:46-20:55): her video watching. aerys-eyes on the forge (Sea LXC 202) and its key. Both set =
    # watch_video exists on the action path; unset = she can't watch videos and says so (images.VIDEO_NOTE).
    eyes_url: str = ""
    eyes_token: SecretStr | None = None
    # #305 Cut, step 1 (owner 12/24): she cuts a clip out of a video and sends it to his Discord DM. Off by default.
    video_clips: bool = False
    # The most Discord takes in one file from a bot (its developer docs, "Uploading Files": 20 MiB unless a server or
    # Nitro raises it; no call tells a bot the number for a DM). Its own refusal of a file still decides.
    discord_file_mb: float = 20.0

    # ---- EMAIL (her own mailbox — scope decided 2026-07-11) -------------------
    # Aerys's OWN Gmail account over IMAP/SMTP with an app password — the
    # rebuild of n8n's email trio (Email Sub-Agent kbKrKBVUgwU6n9gg, Gmail
    # Trigger 48toI7JVcl3MnL4n) minus the OAuth dance and minus the morning
    # brief (dropped by owner decision). None app password = the whole email
    # surface (watcher worker + email tools) doesn't exist — the standard
    # arming pattern. The owner's mail is a LATER add behind its own creds.
    email_address: str | None = None              # her Gmail address (also SMTP From)
    email_app_password: SecretStr | None = None   # Google app password (not the account password)
    email_imap_host: str = "imap.gmail.com"
    email_smtp_host: str = "smtp.gmail.com"
    email_poll_seconds: int = 180                 # watcher cadence
    # Where arrival pings land: the owner's Discord user id (DM via the bot's
    # REST API — the watcher is its own container and holds no gateway session).
    email_notify_discord_user_id: str | None = None
    # Senders whose mail is never announced to him (comma-separated addresses). The mail still arrives in her
    # inbox. 11/29: GitHub's notices about comments on the board issues she follows were reaching him one by one.
    email_watch_quiet_senders: str = "notifications@github.com"
    # Board #176, Stage 2: the watcher's pings go through the reach-out desk (a queued
    # row in v2_reachouts the brain's desk delivers) instead of straight to a Discord
    # DM. Needs database_url + owner_person_id; the email container must be recreated
    # to pick it up (--env-file is read at creation).
    reach_email_via_desk: bool = False

    # ---- EXTRACTION WORKER (shadow mode) --------------------------------------
    # The n8n batch extraction (IfqY4BrhBGeQrcTC) re-run as a V2 worker that reads
    # prod conversations READ-ONLY and writes ONLY to aerys_v2 staging tables
    # (migration 002) — output gets diffed against prod before any lease flip.
    # Reuses embeddings_api_key (it's an OpenRouter key) for the extraction LLM.
    # Where the extractor's model runs: "anthropic" (default since 2026-10-07, the
    # plan's monthly API credit covers it) or "openrouter" (extraction_model below).
    # M1 (2026-11-25, #259): a fact he states inside a question is kept when Jev says he states it
    # as true (>= 0.7). Off = the old rule (nothing from a question-shaped line). Needs TYPESAFE_API_KEY.
    extraction_facts_in_questions: bool = True
    # #257 (Chris 12/03 19:49): Jev asks, of the words any memory writer would keep, "is this a password or
    # code?" ("the code is tulip" has no shape for the patterns). Off = the patterns alone. Needs TYPESAFE_API_KEY.
    memory_secret_jev: bool = True
    # G3 (#257, Chris 12/03 19:49): on a turn with no outside text, send_email goes only as the newest draft she
    # showed in the thread, after his plain yes, claimed once (email_drafts.py; migration 035). Off = confirmed=true.
    email_draft_gate: bool = True
    extraction_backend: str = "anthropic"
    extraction_anthropic_model: str = "claude-haiku-5-5"
    extraction_model: str = "anthropic/claude-haiku-5.5"  # v1's extractor, via OpenRouter
    extraction_interval_minutes: int = 60   # loop-mode cadence (v1 cron: hourly)
    extraction_lookback_hours: int = 2      # first-run window when no watermark exists
    extraction_batch_limit: int = 200       # rows per source per pass (v1 LIMIT 200)

    # ---- CHECKPOINTER POOL ----------------------------------------------------
    # How long boot waits for the first checkpointer connection. Deliberately
    # fail-fast: a brain that cannot reach its own memory should not come up
    # quietly. Generous enough to ride out a NAS that is still finishing its
    # own boot, short enough that a genuinely dead DB surfaces as a crash loop
    # rather than a container hanging in "starting" forever.
    checkpoint_pool_open_timeout_s: float = 30.0

    # ---- TIER ROUTING (the V1 classify sandwich, folded into the router) ------
    # n8n mapping: V1's three tier sub-workflows (Sonnet/Opus/Gemini agents) and
    # the modelsConfig dict in Load Config. Tiers are named by ROLE, not vendor
    # (the haiku→gemini rename left a dead name in Parse Classification's
    # validation array — role names survive model swaps). tier applies to CHAT
    # routes on TEXT threads; voice stays pinned to standard (ChannelPolicy,
    # locked: the ~3.6s voice budget can't absorb opus latency, and fast-tier
    # identity wobbles are exactly what got Haiku demoted in V1).
    tier_fast_model: str = "claude-haiku-5-5"       # greetings, trivia — pennies
    tier_standard_model: str = "claude-sonnet-5-5"    # the daily driver (api backend
    #   only — on the oauth backend, standard IS `model` above: the subscription
    #   client is single-model, so this knob applies when chat bills the API key)
    tier_deep_model: str = "claude-opus-5-5"        # research/analysis — rationed
    # Deep turns per UTC day, enforced atomically in v2_model_usage (migration
    # 003) when database_url is set — V1's aerys_model_usage 10/day opus cap,
    # minus its check-then-increment race. Cap hit -> silently costs nothing:
    # the turn downgrades to standard and the downgrade is logged.
    # 12/14 (his #324 answer 22: "agreed remove it, this is back from n8n when we were using API"): 0 = no cap.
    # Deep turns ride his plan. The count per day is still recorded; a positive number caps again.
    deep_daily_cap: int = 0


# =============================================================================
# Boot assertions — the env-scare prevention.
#
# Two real incidents drive these checks:
#   1. The watchdog .env bug (2026-05-05): a relative AERYS_ENV_PATH resolved
#      against / under systemd — the service booted "fine" with missing config.
#   2. The two-database footgun: NAS Postgres hosts BOTH `aerys` (prod, n8n's,
#      sacred) and `aerys_v2` (this brain's own). DATABASE_URL pointed at prod
#      would checkpoint V2 threads INTO the production database; conversely,
#      MEMORIES_DATABASE_URL pointed at aerys_v2 reads memories from an empty
#      staging DB and silently retrieves nothing.
# n8n mapping: V1 had no equivalent — a misconfigured workflow just ran wrong
# until someone noticed. Refusing to boot is the upgrade.
# =============================================================================

# The one database this brain may write to. MEMORIES_DATABASE_URL must point at
# prod `aerys` (read-only retrieval) — the names must never swap.
V2_DATABASE_NAME = "aerys_v2"

# .env line shape (what python-dotenv itself accepts): optional `export`, a
# KEY, `=`. Comments and blanks never match.
_ENV_LINE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=")


class BootConfigError(RuntimeError):
    """Fatal misconfiguration found at startup — refuse to serve, say why."""


def speaker_person_map(settings: "Settings") -> dict[str, str]:
    """voice_speaker_persons ('chris=<uuid>,sam=<uuid>') -> {name: person_id}, names
    lower-cased. Malformed entries are skipped with a warning, never fatal — a bad
    line must not take the voice door down. The owner's name, when listed, must map
    to owner_person_id (anything else is a config error worth shouting about)."""
    out: dict[str, str] = {}
    for item in (settings.voice_speaker_persons or "").split(","):
        item = item.strip()
        if not item:
            continue
        name, sep, person = item.partition("=")
        name, person = name.strip().lower(), person.strip()
        if not sep or not name or not person:
            log.warning("voice_speaker_persons: skipping malformed entry %r", item)
            continue
        out[name] = person
    return out


def music_account_map(settings: "Settings") -> dict[str, tuple[str, str]]:
    """music_accounts ('<person_id>=<username>/<instance_id>,...') -> {person_id: (username, instance_id)}. A malformed
    entry, or one for the owner (his asks stay as they are), is skipped with a warning that doesn't repeat it."""
    out: dict[str, tuple[str, str]] = {}
    for n, item in enumerate((settings.music_accounts or "").split(","), 1):
        if not item.strip():
            continue
        person, sep, account = item.partition("=")
        username, slash, instance = account.partition("/")
        person, username, instance = person.strip(), username.strip(), instance.strip()
        if not (sep and slash and person and username and re.fullmatch(r"[a-z_]+--\w+", instance)):
            log.warning("music_accounts: skipping malformed entry %d", n)
        elif person == str(settings.owner_person_id or ""):
            log.warning("music_accounts: skipping entry %d: the owner's own music needs none", n)
        else:
            out[person] = (username, instance)
    return out


def heard_cue_map(settings: "Settings | None") -> dict[str, tuple]:
    """voice_heard_cue_map ('device_id=esphome.service,...') -> {device_id: (domain, service)}, with a third part,
    {field: text}, where the entry says what to call it with ('esphome.service?effect=Pulse'). Malformed entries
    (no '=', no 'domain.service' shape, or a domain other than esphome: the cue is a satellite's own api action,
    never any other HA service) are skipped with a warning, never fatal: a bad line must not take the voice door
    down. A device listed twice keeps its last entry, with a warning. None or empty -> {}."""
    out: dict[str, tuple[str, str]] = {}
    raw = str(getattr(settings, "voice_heard_cue_map", "") or "") if settings is not None else ""
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        device, sep, target = item.partition("=")
        device, target = device.strip(), target.strip()
        target, asks, said = target.partition("?")
        domain, dot, service = target.partition(".")
        data = dict(re.findall(r"([a-z0-9_]+)=([A-Za-z0-9 _-]+)(?:&|$)", said))
        if (not sep or not device or not dot or not re.fullmatch(r"[a-z0-9_]+", service)
                or (asks and (not data or "&".join(f"{k}={v}" for k, v in data.items()) != said))):
            log.warning("voice_heard_cue_map: skipping malformed entry %r", item)
            continue
        if domain != "esphome":
            log.warning("voice_heard_cue_map: skipping %r: only esphome.* satellite actions are allowed", item)
            continue
        if device in out:
            log.warning("voice_heard_cue_map: device %s is listed twice; the last entry wins", device)
        out[device] = (domain, service, data) if data else (domain, service)
    return out


def database_name(url: str) -> str:
    """The database a postgres URL targets ('' when the URL has no path)."""
    return urlsplit(url).path.lstrip("/")


def duplicate_env_keys(env_file: Path) -> list[str]:
    """Keys assigned more than once in a dotenv file (last one silently wins).

    Deploy-side equivalent, for boxes where the running process can't see the
    file:  awk -F= '/^[A-Za-z_]/{print $1}' .env | sort | uniq -d
    """
    seen: dict[str, int] = {}
    try:
        lines = env_file.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    for line in lines:
        m = _ENV_LINE.match(line)
        if m:
            key = m.group(1)
            seen[key] = seen.get(key, 0) + 1
    return sorted(k for k, n in seen.items() if n > 1)


def run_boot_assertions(settings: Settings, env_file: Path | None = None) -> None:
    """Startup config sanity — called by --serve/--discord BEFORE anything binds.

    Raises BootConfigError on fatal misconfig (wrong database = refuse to
    start); logs loudly on suspicious-but-survivable config (backwards memory
    URL, duplicate .env keys). The direction is deliberate: a write surface
    aimed at the wrong database must never boot, while a read surface aimed
    somewhere odd degrades to empty context — visible, not destructive.
    """
    # 1. FATAL: the brain's own DB (checkpointer, outbox, model-usage cap)
    #    must be aerys_v2 — anything else risks writing into prod `aerys` or
    #    n8n's engine database.
    if settings.database_url is not None:
        name = database_name(settings.database_url)
        if name != V2_DATABASE_NAME:
            raise BootConfigError(
                f"DATABASE_URL targets database {name!r} — the V2 brain writes "
                f"(checkpoints, outbox, model-usage) belong in '{V2_DATABASE_NAME}'. "
                "If you meant the prod memories connection, that is "
                "MEMORIES_DATABASE_URL. Refusing to start."
            )

    # 2. LOUD WARNING: the memories connection pointed at aerys_v2 is the same
    #    mistake mirrored — retrieval reads an empty staging DB and every turn
    #    quietly knows nothing. Survivable (read-only), so warn, don't die.
    if settings.memories_database_url is not None:
        name = database_name(settings.memories_database_url)
        if name == V2_DATABASE_NAME:
            log.warning(
                "MEMORIES_DATABASE_URL targets '%s' — that is the brain's OWN "
                "database, not prod 'aerys'. Memory retrieval will find nothing. "
                "The two URLs look swapped.",
                V2_DATABASE_NAME,
            )

    # 3. LOUD WARNING: duplicate keys in the env file — dotenv keeps the LAST
    #    assignment, so an old line lower in the file silently overrides the
    #    one you just edited (the exact shape of the 2026-05-05 watchdog scare).
    if env_file is None:
        configured = Settings.model_config.get("env_file")
        env_file = Path(configured) if configured else None
    if env_file is not None and env_file.exists():
        dupes = duplicate_env_keys(env_file)
        if dupes:
            log.warning(
                "env file %s assigns these keys more than once (LAST one wins): "
                "%s — delete the stale lines.",
                env_file,
                ", ".join(dupes),
            )

    # 4. FATAL: owner_person_id, when set, must be a real UUID — it defines "who
    #    is the owner" for the HTTP passthrough AND seeds the action allowlist. A
    #    malformed value silently strips the owner of BOTH memories and house
    #    control (a non-UUID never matches a real person_id), so fail fast.
    import uuid

    if settings.owner_person_id is not None:
        try:
            uuid.UUID(settings.owner_person_id)
        except (ValueError, AttributeError, TypeError):
            raise BootConfigError(
                f"OWNER_PERSON_ID {settings.owner_person_id!r} is not a valid UUID "
                "— it defines the owner (HTTP identity + house-control allowlist). "
                "Refusing to start."
            )

    # 5. WARNING: a house_control_person_ids entry that isn't a UUID can never
    #    match a real person_id, so it grants nobody access — surface the typo.
    for pid in (
        p.strip() for p in settings.house_control_person_ids.split(",") if p.strip()
    ):
        try:
            uuid.UUID(pid)
        except (ValueError, AttributeError, TypeError):
            log.warning(
                "HOUSE_CONTROL_PERSON_IDS entry %r is not a UUID — it will never "
                "match a person and grants no access.",
                pid,
            )


def person_mapping(value: str) -> dict[str, str]:
    """Parse an env-only person UUID=value grant; reject ambiguous or malformed entries."""
    from uuid import UUID

    result = {}
    for entry in str(value or "").split(","):
        if not entry.strip():
            continue
        person, sep, target = entry.strip().partition("=")
        person, target = person.strip(), target.strip()
        if not sep or not target or str(UUID(person)) != person or person in result:
            raise ValueError("invalid person mapping")
        result[person] = target
    return result


#: The name of her local-model home agent (home_jobs.py): no household project may take it.
HOME_LOCAL = "home_local"


def home_job_member_map(settings) -> dict[str, str]:
    """Explicit home-job grants; independent of house-control permissions."""
    from uuid import UUID

    members = {}
    for entry in str(getattr(settings, "home_job_members", "") or "").split(","):
        if not entry.strip():
            continue
        person, sep, project = entry.partition("=")
        if not sep or not project.strip():
            raise ValueError("HOME_JOB_MEMBERS requires person UUID=project")
        person = str(UUID(person.strip()))
        if person == str(getattr(settings, "owner_person_id", "")) or project.strip() in ("home", HOME_LOCAL, "hands-local"):
            raise ValueError("HOME_JOB_MEMBERS must use a separate member and project")
        members[person] = project.strip()
    return members
