import logging, sys
import signal, threading
from pydantic import ValidationError
from aerys_v2.config import BootConfigError, Settings, run_boot_assertions
from aerys_v2.privacy_shadow import privacy_shadow_for
from aerys_v2.speaker_redirect import speaker_redirect_for
from aerys_v2.satellite_voice import satellite_voice_for
from aerys_v2.reflex import live_router_for, reflex_for


def _action_context(settings) -> dict:
    """#182's knobs for build_graph: what her hands see of the thread. Imported here because
    factory is heavy and this module keeps it out of import time."""
    from aerys_v2.factory import action_context_kwargs
    return action_context_kwargs(settings)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)


def _arm_live_reflex(settings, reflex, router, action_graph=None):
    """REFLEX_MODE=live: Jev decides when sure, the Haiku router otherwise (Phase 2).

    Returns (router, reflex): in live mode the router becomes the combined
    decider and the separate shadow observer is dropped (one Jev call per turn,
    recorded by the decider itself). Any other mode passes both through unchanged.
    """
    if settings.reflex_mode != "live" or reflex is None or router is None:
        return router, reflex
    targets = getattr(action_graph, "device_targets", None) or None
    log.info("reflex LIVE | model=%s route_conf>=%.2f action_floor=%.2f unaddressed>=%.2f direct=%s targets=%d",
             settings.reflex_model, settings.reflex_route_confidence,
             settings.reflex_action_floor, settings.reflex_unaddressed_floor,
             settings.reflex_direct, len(targets or {}))
    return live_router_for(
        settings, reflex, router,
        device_targets=targets if settings.reflex_direct else None,
        canary_entities=getattr(action_graph, "canary_entities", None),
        aliases=getattr(action_graph, "room_aliases", None),
    ), None
log = logging.getLogger("aerys_v2")


def main() -> None:
    health = (
        "--health" in sys.argv
    )  # check for health check flag before loading settings
    wants_eval = "--eval" in sys.argv  # checked pre-Settings so we can instruct on failure
    wants_replay = "--replay" in sys.argv  # same pre-check, same reason
    try:
        settings = Settings()
    except ValidationError as e:
        if wants_replay:
            # --replay drives the REAL model with captured traffic (the point is
            # proving live payload shapes survive the ask() seam end-to-end) —
            # the offline path is tests/test_replay.py with fake models.
            print(
                "--replay requires a configured ANTHROPIC_API_KEY (each payload is a "
                "real model call).\nAdd it to .env (see config.py Settings) and rerun."
            )
            sys.exit(1)
        if wants_eval:
            # --eval needs a REAL judge (an actual model call scoring each reply) —
            # there is no offline mode here; the offline path is tests/test_evals.py
            # with fake models. So a missing key gets instructions, not a stacktrace.
            print(
                "--eval requires a configured ANTHROPIC_API_KEY (the judge is a real "
                "model call).\nAdd it to .env (see config.py Settings) and rerun."
            )
            sys.exit(1)
        log.error(f"Error validating settings: {e}")
        sys.exit(1)

    if health:  # only after a clean load
        # A clean Settings load proves the .env parses — it does NOT prove she can
        # work. This check reported "(healthy)" on five containers through the
        # ~13.5h store outage of 2026-07-30/31, so it now also asks the NAS whether
        # it is actually there. See factory.store_reachable for why this probes a
        # fresh connection while the HTTP /health probes the live server's pool.
        from aerys_v2.factory import store_reachable

        if not store_reachable(settings.database_url):
            print("unhealthy: checkpoint store unreachable")
            sys.exit(1)
        print("ok")
        sys.exit(0)  # exit with success

    # #257: every memory writer in this process asks Jev "is this a password or code?" (off without a key).
    from aerys_v2.services.secret_guard import install_said_check
    if install_said_check(settings):
        log.info("said-secret check armed (Jev)")
    # 12/15: what she read is read by Jev before a home job goes without his tap (outside_guard._reads_judged).
    from aerys_v2.outside_guard import install_page_screen
    from aerys_v2.report_screen import page_screen_for
    if install_page_screen(page_screen_for(settings)):
        log.info("her reads are screened for home jobs (Jev)")
    # #209: one writer at a time per conversation thread, across her containers (the brain's own database).
    from aerys_v2.thread_lock import set_lock_database
    set_lock_database(getattr(settings, "database_url", None))
    log.info("thread lock armed | across processes: %s", "yes" if getattr(settings, "database_url", None) else "no")

    if "--ask" in sys.argv:  # one-shot turn: aerys-v2 --ask "hello" — the first REAL call path
        from aerys_v2.factory import build_graph, build_model, load_soul
        from aerys_v2.service import ask, text_one_loop_flag

        from aerys_v2.factory import checkpointer_for, turn_recorder_for

        reflex = reflex_for(settings)
        recorder = turn_recorder_for(settings) if reflex is not None else None
        recorded = threading.Event()

        def record_cli_turn(row):
            try:
                recorder(row)
            finally:
                recorded.set()

        text = sys.argv[sys.argv.index("--ask") + 1]
        with checkpointer_for(settings) as cp:  # Postgres when DATABASE_URL set → durable
            graph = build_graph(
                build_model(settings), soul=load_soul(settings.soul_file_path), checkpointer=cp,
                history_window_messages=settings.history_window_messages,
                **_action_context(settings),
                context_trailing=settings.prompt_context_trailing,
            )
            reply = ask(
                graph,
                text,
                # CLI caller = the operator; real transports resolve identity properly (S2)
                identity={"user_id": "cli-operator", "display_name": "Chris (CLI)"},
                reflex=reflex, record_turn=record_cli_turn if recorder else None,
                thread_id="cli",  # durable with DATABASE_URL: separate runs SHARE this thread
            )
        print(reply, flush=True)
        if recorder is not None:
            # The one-shot process has no next turn to keep daemon writers alive.
            # Print first; only process exit waits for the shadow receipt.
            recorded.wait(settings.reflex_timeout_s + 10)
        sys.exit(0)

    if wants_eval:  # run the eval harness against the local graph: aerys-v2 --eval
        # n8n mapping: this is "manually execute the 06-01 Eval Suite workflow",
        # except the dataset/target/judge are library code we can also unit-test.
        from aerys_v2.evals.runner import (
            Judge,
            LocalGraphTarget,
            format_summary_table,
            load_cases,
            run_eval,
        )
        from aerys_v2.factory import build_graph, build_model, load_soul

        cases = load_cases()  # golden.json locally; example.json on a fresh clone/CI
        log.info("eval: %d case(s) loaded, judging with model=%s", len(cases), settings.model)
        graph = build_graph(
            build_model(settings), soul=load_soul(settings.soul_file_path),
            history_window_messages=settings.history_window_messages,
            **_action_context(settings),
                context_trailing=settings.prompt_context_trailing,
        )
        results, summary = run_eval(LocalGraphTarget(graph), cases, Judge.from_settings(settings))
        for r in results:  # one line per case — the per-item view before the rollup
            print(f"[{r['score']}] {r['id']} ({r['category']}, {r['latency_ms']:.0f}ms) — {r['reasoning']}")
        print()
        print(format_summary_table(summary))
        sys.exit(0)

    if wants_replay:  # replay captured n8n traffic through the graph: aerys-v2 --replay
        # n8n mapping: feed the Core Agent the exact items its Execute Workflow
        # Trigger / Voice Adapter actually received — but into the V2 brain, on a
        # THROWAWAY InMemorySaver (never checkpointer_for: replaying redacted
        # captures into NAS-durable threads would poison real history).
        from aerys_v2.factory import build_model, load_soul
        from aerys_v2.replay import (
            build_replay_graph,
            format_replay_summary,
            load_payloads,
            run_replay,
        )

        payloads = load_payloads()  # payloads.json locally; example on a fresh clone/CI
        log.info("replay: %d payload(s) loaded, model=%s", len(payloads), settings.model)
        graph = build_replay_graph(build_model(settings), soul=load_soul(settings.soul_file_path))
        results, summary = run_replay(graph, payloads)
        for r in results:  # one line per payload — the per-item view before the rollup
            status = "ok" if r["ok"] else f"FAIL {r['error']}"
            print(f"[{status}] {r['id']} ({r['channel']}, {r['latency_ms']:.0f}ms, reply={r['reply_len']} chars)")
        print()
        print(format_replay_summary(summary))
        sys.exit(0 if summary["failed"] == 0 else 1)  # nonzero when any payload broke

    if "--serve" in sys.argv:  # run the HTTP door (deploy target: the Jetson container)
        if settings.api_token is None:
            print("--serve needs API_TOKEN in .env (Bearer token for /ask).")
            sys.exit(1)
        # Boot assertions BEFORE anything binds or connects: wrong-database
        # config refuses to start with a sentence, not a stack trace (the
        # env-scare prevention — see run_boot_assertions in config.py).
        try:
            run_boot_assertions(settings)
        except BootConfigError as e:
            log.error(str(e))
            sys.exit(1)
        import uvicorn

        from aerys_v2.factory import (
            action_allowlist_for,
            action_stack_for,
            guest_action_graph_for,
            household_action_graph_for,
            household_chat_overlay,
            build_graph,
            build_model,
            checkpointer_for,
            content_privacy_fn_for,
            context_fn_for,
            deep_gate_for,
            followup_router_for,
            gaps_reader_for,
            load_soul,
            mood_fn_for,
            portable_context_fn_for,
            resolve_announce_entity,
            room_context_fn_for,
            satellite_map_from,
            speak_fn_for,
            tier_models_for,
            face_pusher_for,
            health_probe_for,
            turn_recorder_for,
        )
        from aerys_v2.kael_line import family_notes_fn_for, kael_note_for, parse_room_devices
        from aerys_v2.tickets import start_tickets, ticket_door_for
        from aerys_v2.service import ask, text_one_loop_flag
        from aerys_v2.services.a2a_memory import a2a_memory_writer_for
        from aerys_v2.transports.http_api import build_app

        # [01-05 PHOENIX] one line, degrade-safe: no-op unless OTLP_ENDPOINT set; any failure logs and serves anyway
        from aerys_v2.tracing import wire_tracing; wire_tracing(settings)

        soul = load_soul(settings.soul_file_path)  # shared: chat graph, action graph, router acks
        with checkpointer_for(settings) as cp:
            # Tier routing: the per-tier model map + the deep daily-cap gate
            # (v2_model_usage; None = unenforced on DB-less boxes, logged).
            tier_models = tier_models_for(settings)
            deep_gate = deep_gate_for(settings)
            # AUTH: who may reach the action/tools stack (house control). Owner +
            # any house_control_person_ids; None = unenforced (dev). See ask().
            action_allow = action_allowlist_for(settings)
            # v2_turns audit writer (migration 001): one row per ask() turn to
            # aerys_v2, off the hot path + fail-open. None when DATABASE_URL unset.
            record_turn = turn_recorder_for(settings)
            # Panel-face seam: her desk avatar mirrors the turn's phase. None
            # unless PANEL_STATE_URL is set — fire-and-forget, fail-open.
            face_push = face_pusher_for(settings)
            # /gaps READ seam for the HTTP door (self-iteration Phase A) — same
            # arming as record_turn; None DB-less. Fail-open, read-only.
            gaps_fn = gaps_reader_for(settings)
            log.info("tiers armed | fast=%s standard=%s deep=%s cap=%d/day",
                     settings.tier_fast_model,
                     settings.model if settings.model_backend == "oauth" else settings.tier_standard_model,
                     settings.tier_deep_model, settings.deep_daily_cap)
            # Cross-surface continuity seams (track/memory-continuity), both DB-gated
            # on database_url / a judge — None keeps each feature off. room_context
            # injects the last N public-channel turns; content_privacy relaxes a DM
            # turn's fail-closed tag once a judge deems it general. Built ONCE (the
            # judge holds a model client) and reused per request.
            room_context = room_context_fn_for(settings)
            # Board #12: her portable turns, read back into the house body, so
            # "1 identity, 1 memory" holds in BOTH directions.
            portable_context = portable_context_fn_for(settings)
            reflex = reflex_for(settings)
            content_privacy = privacy_shadow_for(settings, content_privacy_fn_for(settings), reflex)
            graph = build_graph(
                build_model(settings),
                soul=soul,
                checkpointer=cp,
                history_window_messages=settings.history_window_messages,
                **_action_context(settings),
                context_trailing=settings.prompt_context_trailing,
                # long-term memory context: ON only when MEMORIES_DATABASE_URL is
                # set (read-only prod aerys DB); None keeps the graph memory-free
                context_fn=context_fn_for(settings),
                tier_models=tier_models,
                room_context_fn=room_context,
                portable_context_fn=portable_context,
                mood_fn=mood_fn_for(settings),      # #302: his DMs, desk and lens only (mood.py)
                # Family splice (task #66): owner threads see Kael's
                # family_visible notes; fn enforces the owner gate itself.
                family_notes_fn=family_notes_fn_for(settings),
                # The household tier's line on chat turns too (it is '' for everyone else).
                guest_overlay_fn=household_chat_overlay,
            )
            # TOOLS block (Option C): arms when HA_TOKEN (home) and/or
            # EMBEDDINGS_API_KEY (media) is set (the api key the router/tool
            # model needs is structurally required by Settings). None = ask()
            # runs chat-only, exactly as before tools existed.
            from aerys_v2.kael_line import reach_desk_for

            reach_desk = reach_desk_for(settings, graph, face_push=face_push)
            router = action_graph = guest_action_graph = household_action_graph = None
            stack = action_stack_for(
                settings, soul, room_context_fn=room_context,
                portable_context_fn=portable_context, reach_desk=reach_desk)
            if stack is not None:
                router, action_graph = stack
                guest_action_graph = guest_action_graph_for(settings, soul, room_context_fn=room_context,
                                                            reach_desk=reach_desk)
                # The household tier (owner 12/05 20:57): the graph a voice she could not place gets.
                household_action_graph = household_action_graph_for(settings, soul, room_context_fn=room_context,
                                                                    reach_desk=reach_desk)
                router, reflex = _arm_live_reflex(settings, reflex, router, action_graph)
                log.info("action stack armed | ha=%s canary=[%s] media=%s",
                         settings.ha_base_url if settings.ha_token else "(off)",
                         settings.ha_canary_entities,
                         "on" if settings.embeddings_api_key else "off")
            # Spoken follow-up seam: None = history-only (no announce entity).
            # satellite_for resolves the originating device_id -> announce entity
            # (HA_SATELLITE_MAP, falling back to ha_announce_entity). Wired only
            # when speak_fn is armed — the two halves always travel together.
            satellite_map = satellite_map_from(settings.ha_satellite_map)
            speak_fn = speak_fn_for(settings)
            # Per-device follow-up routing: mapped satellite -> announce, headless
            # phone -> aerys_followup event (the Myo app speaks it). Owns delivery
            # over speak_fn/satellite_for when armed (ha_token set).
            followup_router = followup_router_for(settings)
            # A spoken answer the speaker refused goes to them as text (12/24): never "let me check" and then nothing.
            from aerys_v2 import service as _service
            from aerys_v2.home_notices import tell_member_for
            from aerys_v2.reach import unheard_for

            _service.UNHEARD = unheard_for(settings, reach_desk, tell_member=tell_member_for(settings))
            # Gap #48: full-text ink push around upstream ESPHome's 500-byte
            # voice-event cap (function-level import — only --serve voices).
            from aerys_v2.factory import display_push_for
            display_push = display_push_for(settings)
            satellite_for = (
                (lambda device_id: resolve_announce_entity(
                    device_id, satellite_map, settings.ha_announce_entity))
                if speak_fn is not None else None
            )
            if speak_fn is not None:
                log.info("spoken follow-ups armed | default_entity=%s satellites=%d skip<=%.1fs confirm_writes=%s",
                         settings.ha_announce_entity, len(satellite_map),
                         settings.voice_followup_skip_s, settings.voice_confirm_writes)
            # The Kael line's return direction (task #66) and its tickets (board #176)
            # share one note injector; the wake lets an answer reach the owner now.
            # The reach-out desk (board #176, Stage 2): everything she starts herself goes
            # through it: the Kael-note turn and the ticket answers here, its watcher below.
            kael_note_fn = kael_note_for(graph, settings, desk=reach_desk)
            # Her home body's "I'm done" (board #176, Stage 3): the /home-notice receiver
            # writes each notice down; its worker (started below) tells the owner via the desk.
            from aerys_v2.home_notices import home_notices_for, start_home_notices

            home_notices = home_notices_for(settings, reach_desk, graph=graph, action_graph=action_graph)
            ticket_wake = threading.Event()
            app = build_app(
                lambda text, identity, thread: ask(
                    graph, text, identity=identity, thread_id=thread,
                    router=router, action_graph=action_graph, guest_action_graph=guest_action_graph,
                    household_action_graph=household_action_graph,
                    speak_fn=speak_fn, satellite_for=satellite_for,
                    followup_router=followup_router,
                    display_push=display_push,
                    followup_skip_s=settings.voice_followup_skip_s,
                    confirm_writes=settings.voice_confirm_writes,
                    deep_allowed=deep_gate,
                    action_allowlist=action_allow,
                    record_turn=record_turn,
                    content_privacy_classifier=content_privacy, reflex=reflex,
                    face_push=face_push,
                    drop_unaddressed=settings.voice_drop_unaddressed,
                    drop_conversation_window_s=settings.voice_drop_conversation_window_s,
                    voice_router_parallel=__import__("aerys_v2.speculation", fromlist=["enabled_for"]).enabled_for(settings),
                    text_one_loop=text_one_loop_flag(settings),
                ),
                settings.api_token.get_secret_value(),
                # authed HTTP callers ARE the owner when configured — voice-Chris
                # retrieves HIS memories (identity user_id = owner persons.id)
                owner_person_id=settings.owner_person_id,
                gaps_fn=gaps_fn,
                # /health probes the SAME pool the turns use, so a dead store
                # can no longer hide behind a hardcoded 200 (the 7/30-31 outage).
                health_probe=health_probe_for(cp),
                # The Kael line's return direction (task #66): his replies land
                # in the thread she pinged from, receipted in v2_kael_notes.
                kael_note_fn=kael_note_fn,
                # Kael tickets (board #176): he answers by ticket; the watcher below
                # brings answers to the owner, woken early by each answer.
                kael_tickets=ticket_door_for(settings, kael_note_fn, ticket_wake),
                home_notice_fn=home_notices.receive if home_notices is not None else None,
                home_webhook_token=(settings.home_webhook_token.get_secret_value()
                                    if settings.home_webhook_token is not None else None),
                # His typed line at his desk: its own door, its own key.
                desk_token=(settings.desk_token.get_secret_value()
                            if settings.desk_token is not None else None),
                # D84 (#293): glasses conversation mode's cue door (None = off, the route answers 404).
                conversation_cue_fn=__import__("aerys_v2.conversation", fromlist=["conversation_cue_for"])
                .conversation_cue_for(settings, action_graph),
                conversation_summary_fn=__import__("aerys_v2.conversation", fromlist=["conversation_summary_for"])
                .conversation_summary_for(settings, action_graph),
                # #330: a satellite listening without a wake word; decided at the door (Jev with its key, else her name).
                ambient_gate=__import__("aerys_v2.ambient", fromlist=["gate_for"]).gate_for(settings),
                # Gap #37: kael:* exchanges leave a durable memory (family
                # memory door 1 — the only door approved to build solo).
                a2a_memory_fn=a2a_memory_writer_for(settings),
                # Office satellite speaks through Leviathan (owner ask 2026-09-26).
                speaker_redirect=speaker_redirect_for(settings),
                # A satellite speaking through its own speaker: the button stops her there (11/14).
                satellite_voice=satellite_voice_for(settings),
                settings=settings,  # speaker ID: voice_speaker_persons / unknown policy
            )
            # ASK_ONCE=<path to an /ask JSON body>: serve that one request through this
            # door and exit, before any watcher starts or a port binds. Scheduled turns
            # that nobody waits on run this way in a container on the plan instead of
            # the metered voice container (the morning note, Chris 2026-10-07).
            import os

            ask_once = os.environ.get("ASK_ONCE")
            if ask_once:
                from aerys_v2.transports.http_api import serve_once

                sys.exit(serve_once(app, ask_once, settings.api_token.get_secret_value()))
            from aerys_v2.dj import start_dj

            start_dj(settings, graph, action_graph, tier_models["fast"], soul)
            # Her circadian rhythm: ONE watcher, in --serve only (the other
            # transports must not fight over her eyelids). Daemon thread;
            # None unless panel + HA + occupancy entity are all configured.
            from aerys_v2.panel_presence import start_panel_presence

            if start_panel_presence(settings) is not None:
                log.info("panel presence watcher armed | entity=%s",
                         settings.panel_presence_entity)
            # Hurricane-season eyes (owner ask 8/17): outlook bands days
            # ahead + official alerts for the home point. Same one-daemon,
            # --serve-only doctrine as the presence watcher.
            from aerys_v2.storm_watch import start_storm_watch

            if start_storm_watch(settings, desk=reach_desk) is not None:
                log.info("storm watch armed | alerts=10m outlook=6h")
            # #296 B (Chris 12/04 14:42): a room clearly off for an hour -> one desk note, 07:00-22:00. Same
            # one-daemon, --serve-only doctrine; None unless ROOM_CLIMATE_NUDGES and the desk are both there.
            from aerys_v2.climate_watch import start_climate_watch

            if start_climate_watch(settings, desk=reach_desk, action_graph=action_graph) is not None:
                log.info("room climate watch armed | every 10m, 07-22")
            # Motion outside, said aloud where he is (owner 12/31). None unless OUTSIDE_MOTION_ENTITY and the desk are there.
            from aerys_v2.outside_watch import start_outside_watch

            if start_outside_watch(settings, desk=reach_desk) is not None:
                log.info("outside watch armed | looks: %s", settings.outside_look)
            # Kael check-ins (owner ask 2026-10-12): the recurring jobs that tap Kael.
            # Same one-daemon, --serve-only doctrine: the transports must not each tap.
            from aerys_v2.checkins import start_checkins

            if start_checkins(settings, desk=reach_desk) is not None:
                log.info("kael check-ins armed | every 60s")
            # Kael tickets (board #176): resend, remind Kael, tell the owner, relay answers.
            if start_tickets(settings, graph, ticket_wake, desk=reach_desk) is not None:
                log.info("kael tickets armed | every 60s")
            from aerys_v2.reach import start_reach_desk

            if start_reach_desk(reach_desk) is not None:
                log.info("reach-out desk armed | budget %s, rooms with a speaker: %d",
                         settings.reach_daily_budget, len(parse_room_devices(settings.reach_room_devices)))
            # Her morning brief (board #176): spoken in the office the first time the house
            # places him there after he's up. Off unless MORNING_BRIEF is set.
            from aerys_v2.brief import (evening_heads_up_for, morning_brief_for, start_evening_heads_up,
                                        start_morning_brief)

            morning_brief = morning_brief_for(settings, reach_desk, action_graph=action_graph)
            start_morning_brief(morning_brief)
            # Her evening heads-up: tomorrow, briefly, only when tomorrow earns it. Off unless
            # EVENING_HEADS_UP is set.
            start_evening_heads_up(evening_heads_up_for(settings, reach_desk, action_graph=action_graph))
            # Her sleep (D100): nightly Tidy proposals for his approval, and her own reflection note.
            from aerys_v2.sleep import her_sleep_for, start_her_sleep

            start_her_sleep(her_sleep_for(settings))
            # Her welcome-home hello (board #178): after 30+ minutes out, in the room he settles
            # in; it carries the morning brief when that's still due. Off unless WELCOME_HOME is set.
            from aerys_v2.welcome import start_welcome_home, welcome_home_for

            start_welcome_home(welcome_home_for(settings, reach_desk, brief=morning_brief, action_graph=action_graph))
            # Follow-ups: check-backs he said yes to, and a few unasked check-ins. Off unless
            # FOLLOWUPS is set; the plan miner runs in shadow until promoted.
            from aerys_v2.followups import followups_for, start_followups

            start_followups(followups_for(settings, reach_desk))
            # What she found in her own time and wrote "For Chris" (12/24, his "sure"): brought to him
            # through the desk, written only. Off unless WORLDWEAVE_TELLS is set.
            from aerys_v2.findings import findings_for, start_findings

            start_findings(findings_for(settings, reach_desk))
            # A glance at the house when the picture has changed (#356). Off unless LOOKS_AROUND is set.
            from aerys_v2.looks_around import looks_around_for, start_looks_around

            start_looks_around(looks_around_for(settings, reach_desk))
            # Her own wake-ups (D40/D41): what she set herself to check later runs here, one
            # unattended action turn each on the wake graph, results through the desk. Off unless
            # WAKEUPS is set.
            from aerys_v2.wakeups import start_wakeups, wakeups_for

            start_wakeups(wakeups_for(settings, reach_desk, action_graph=action_graph))
            from aerys_v2 import warm_heads

            # after a restart too: it makes the openings people used again with these same graphs
            # #350: her opening stays warm through a quiet hour. Off unless WARM_HEADS
            warm_heads.arm(settings, warm_heads.Graphs(chat=graph, main=action_graph, guest=guest_action_graph,
                                                       household=household_action_graph, allowed=action_allow))
            start_home_notices(home_notices)
            # Her desktop's job lights and its "something for you" (desk_signals.py): two counts to the
            # mirror listener. None unless the mirror is set.
            from aerys_v2.desk_signals import desk_signals_for

            desk_signals = desk_signals_for(settings)
            if desk_signals is not None:
                desk_signals.start()
            # "While you were out" on his desktop (desk_away.py): when his phone settles back in the office
            # after being elsewhere, the card is sent to the mirror listener. None unless armed.
            from aerys_v2.desk_away import desk_return_for

            desk_return = desk_return_for(settings)
            if desk_return is not None:
                desk_return.start()
            # Her evening heads-up as a card on his desktop (desk_cards.py): once it has been said aloud in a
            # room, the words the room heard go to the mirror listener. None unless armed.
            from aerys_v2.desk_cards import desk_cards_for

            desk_cards = desk_cards_for(settings)
            if desk_cards is not None:
                desk_cards.start()
            # Her long jobs at home (s3-02): a job he approved by button is started by this one
            # watcher (the other transports only ask), and she's told in her thread how it went.
            hands_watcher = getattr(action_graph, "hands_watcher", None)
            if hands_watcher is not None:
                hands_watcher.note = kael_note_fn
                if reach_desk is not None:
                    # 11/19: a failure after his Approve reaches HIM too, once, as quiet text (owed: never
                    # dropped or budgeted; text only: never spoken). Queued only, never delivered here: the
                    # desk's own tick delivers it (Codex 11/19: delivering from this thread would wait on the
                    # desk's lock), and add_new keeps one row per key, ever, so a re-offer after a restart
                    # is a no-op.
                    from datetime import datetime as _dt, timezone as _tz

                    from aerys_v2.own_words import own_words_for, tell_in_own_words
                    from aerys_v2.reach import ReachEvent

                    def _queue(key, text, _desk=reach_desk):
                        now = _dt.now(_tz.utc)
                        _desk.store.add_new(ReachEvent(source="approvals", topic="approvals", headline=text,
                                                       urgency="timely", owed=True, text_only=True, dedupe_key=key),
                                            now, status="queued", reason="a failure after his Approve",
                                            not_before=now)

                    hands_watcher.owner_notice = tell_in_own_words(
                        own_words_for(settings), _queue,
                        told=lambda key, _desk=reach_desk: _desk.store.decided(key, _dt.fromtimestamp(0, _tz.utc)))
                hands_watcher.start()
            uvicorn.run(app, host="0.0.0.0", port=settings.api_port, log_level="info")
        sys.exit(0)

    if "--discord" in sys.argv:  # run the 1c gateway spike (needs DISCORD_BOT_TOKEN in .env)
        if settings.discord_bot_token is None:
            print("--discord needs DISCORD_BOT_TOKEN in .env (dev bot token).")
            sys.exit(1)
        # Same env-scare gate as --serve — the gateway checkpoints turns too,
        # so a wrong-database DATABASE_URL must refuse here just as hard.
        try:
            run_boot_assertions(settings)
        except BootConfigError as e:
            log.error(str(e))
            sys.exit(1)
        from aerys_v2.factory import (
            action_allowlist_for,
            action_stack_for,
            guest_action_graph_for,
            build_graph,
            build_model,
            checkpointer_for,
            content_privacy_fn_for,
            context_fn_for,
            deep_gate_for,
            load_soul,
            room_names_for,
            owner_room_names_for,
            mood_fn_for,
            portable_context_fn_for,
            room_context_fn_for,
            tier_models_for,
            face_pusher_for,
            turn_recorder_for,
        )
        from aerys_v2.service import ask, text_one_loop_flag
        from aerys_v2.services.live_room import LiveRoomReader
        from aerys_v2.transports.discord_gateway import AerysDiscordClient, parse_sealed_dm_users

        # [01-05 PHOENIX] same degrade-safe arming as --serve: the soak
        # container's turns must trace too (gap found 2026-07-03 — only
        # --serve called wire_tracing, so aerys-soak turns never reached
        # Phoenix). No-op unless OTLP_ENDPOINT is set; failures log and run on.
        from aerys_v2.tracing import wire_tracing; wire_tracing(settings)

        soul = load_soul(settings.soul_file_path)
        cp_ctx = checkpointer_for(settings)
        cp = cp_ctx.__enter__()  # held for the life of the gateway process
        # Discord IS the text channel tier routing exists for: greetings ride
        # fast, conversation rides standard (oauth pool when configured), and
        # research earns deep until the daily cap says otherwise.
        # Cross-surface continuity seams (track/memory-continuity): person-keyed
        # threads make Discord DM + guild + Telegram one thread per person; the room
        # block restores the shared-channel view, and the content-privacy judge lets
        # general DM content carry into public rooms while private content never does.
        # The room she is standing in, read from Discord when she is summoned rather
        # than from the turns she happened to answer: a message nobody addressed to
        # her never became a turn, so the turns-table reader could only ever show her
        # her own conversations (2026-09-13, #resonance). The turns reader stays as
        # the fallback for a hiccup or a closed loop. Attached to the client below,
        # because the graph needs the seam before the gateway exists.
        # His own un-addressed messages must read as HIM, not as his Discord handle:
        # the live read is the one path that skips identity resolution (2026-09-14).
        room_context = LiveRoomReader(fallback=room_context_fn_for(settings),
                                      speaker_names=room_names_for(settings),
                                      owner_ids=owner_room_names_for(settings))
        room_context.keep_fresh(lambda: room_names_for(settings), lambda: owner_room_names_for(settings))
        # Board #12: her portable turns, read back into the house body, so
        # "1 identity, 1 memory" holds in BOTH directions.
        portable_context = portable_context_fn_for(settings)
        reflex = reflex_for(settings)
        content_privacy = privacy_shadow_for(settings, content_privacy_fn_for(settings), reflex)
        from aerys_v2.tools.pass_to_chris import relay_queue_for, relay_for
        from aerys_v2.tools.report_to_kael import guest_report_overlay
        relay_desk = relay_queue_for(settings)
        contact_relay = relay_for(settings, relay_desk)

        def contact_overlay(config):
            conf = (config or {}).get('configurable') or {}
            who = (conf.get('identity') or {}).get('user_id')
            if who and who in (action_allowlist_for(settings) or ()):
                return ""           # the household's own graph has message_kael, not the guests' report line
            text = guest_report_overlay(contact_relay, conf.get('identity') or {}, conf.get('thread_id', ''))
            return text + "\n" if text else ""

        graph = build_graph(
            build_model(settings), soul=soul, checkpointer=cp,
            history_window_messages=settings.history_window_messages,
            **_action_context(settings),
                context_trailing=settings.prompt_context_trailing,
            # long-term memory context: same wiring as --serve so Discord text
            # chats recall memory too. None when MEMORIES_DATABASE_URL is unset
            # (degrade-safe: memory-free graph on DB-less boxes).
            context_fn=context_fn_for(settings),
            tier_models=tier_models_for(settings),
            guest_overlay_fn=contact_overlay,
            room_context_fn=room_context,
            portable_context_fn=portable_context,
            mood_fn=mood_fn_for(settings),      # #302: his DMs, desk and lens only (mood.py)
        )
        deep_gate = deep_gate_for(settings)
        # v2_turns audit writer (migration 001) — the soak container's turns must
        # be audited too, not just --serve. None when DATABASE_URL is unset.
        record_turn = turn_recorder_for(settings)
        # Panel-face seam: text turns move her desk face too (working/mood).
        face_push = face_pusher_for(settings)
        # Discord contacts use this local guest graph, not the HTTP action graph.
        # The shared reach ledger is drained by the existing --serve desk watcher.
        router = action_graph = guest_action_graph = None
        stack = action_stack_for(
            settings, soul, room_context_fn=room_context,
            portable_context_fn=portable_context, reach_desk=relay_desk)
        if stack is not None:
            router, action_graph = stack
            guest_action_graph = guest_action_graph_for(settings, soul, room_context_fn=room_context,
                                                        reach_desk=relay_desk)
            router, reflex = _arm_live_reflex(settings, reflex, router, action_graph)

        # Identity resolution — the AUTH BOUNDARY (transports/resolver.py). With the
        # aerys DB wired, a known platform account resolves to its real person_id
        # (its OWN memories); a stranger or any second user resolves COLD and can
        # never inherit the owner. Without a DB (bare spike) everyone is cold. Both
        # paths set room-scoped privacy_context (dm=private, guild=public).
        if settings.memories_database_url is not None:
            from aerys_v2.transports.resolver import db_resolver

            resolve = db_resolver(settings.memories_database_url)
        else:
            from aerys_v2.transports.resolver import identity_from_lookup

            def resolve(event):  # no DB: everyone cold, still room-scoped
                return identity_from_lookup(None, event)

        channel_ids = frozenset(
            int(c) for c in settings.discord_reply_channel_ids.split(",") if c.strip()
        )
        # Sealed rooms: shared channels whose conversation never shows in any other
        # shared room (content_privacy.redact_sealed_history).
        sealed_ids = frozenset(
            int(c) for c in settings.discord_sealed_channel_ids.split(",") if c.strip()
        )
        from aerys_v2.reach import unheard_for
        from aerys_v2.transports.resolver import known_discord_accounts_for, turn_on_record_for

        client = AerysDiscordClient(
            ask_fn=lambda text, identity, thread: ask(
                graph, text, identity=identity, thread_id=thread,
                router=router, action_graph=action_graph, guest_action_graph=guest_action_graph,
                deep_allowed=deep_gate,
                # AUTH GATE: house control + tools are allowlist-only. A guild
                # member / DM'er not in the allowlist gets chat-only (enforced in
                # ask()). Owner is always in; add others via house_control_person_ids.
                action_allowlist=action_allowlist_for(settings),
                record_turn=record_turn,
                content_privacy_classifier=content_privacy, reflex=reflex,
                face_push=face_push,
                # D79: one her for household DMs (off unless TEXT_ONE_LOOP / its file says on).
                text_one_loop=text_one_loop_flag(settings),
            ),
            resolve_fn=resolve,
            allowed_guild_id=settings.discord_guild_id,
            allowed_channel_ids=channel_ids,
            sealed_channel_ids=sealed_ids,
            sealed_dm_users=parse_sealed_dm_users(settings.discord_sealed_dm_users),
            open_channel_ids=frozenset(
                int(c) for c in settings.discord_open_channel_ids.split(",") if c.strip()
            ),
            known_dm_ids=known_discord_accounts_for(settings),
            answered=turn_on_record_for(settings),
            undelivered=unheard_for(settings, relay_desk, lead="My answer didn't go out the first time. Here it is:"),
        )
        # Slash commands (the n8n 03-02/04-03 + CF-worker chain, ported): attach
        # only when the identity DB and a guild are both wired — the interactions
        # layer needs prod-aerys tables and a guild to register against. Without
        # them the gateway runs message-only, exactly as before this existed.
        if settings.memories_database_url is not None and settings.discord_guild_id is not None:
            from aerys_v2.factory import (
                gaps_reader_for,
                prod_rw_conn_factory_for,
                telegram_notify_for,
            )
            from aerys_v2.services.context import embedder_from_settings
            from aerys_v2.transports.discord_interactions import attach_interactions

            attach_interactions(
                client,
                guild_id=settings.discord_guild_id,
                admin_role_id=settings.discord_admin_role_id,
                conn_factory=prod_rw_conn_factory_for(settings),
                embedder=embedder_from_settings(settings),
                gaps_fn=gaps_reader_for(settings),
                owner_person_id=settings.owner_person_id,
                telegram_notify=telegram_notify_for(settings),
                keep_person_ids=_house_ids(settings),
                **_household_kw(settings),
            )
            log.info("slash commands attached (guild %s)", settings.discord_guild_id)
        # The owner's approval button (approvals.py): this gateway posts it to his DMs and
        # records his tap. Off unless APPROVALS is set and there's a database, an owner, and the
        # HA notification leg (approvals_for says which).
        if settings.approvals:
            from aerys_v2.approvals import approvals_for, attach_approvals, owner_id_for

            asking = approvals_for(settings)
            if asking is not None:
                attach_approvals(client, store=asking.store, owner_id=owner_id_for(settings),
                                 notify=asking.notify)
                log.info("approval buttons attached")
        # The room reader needs the gateway that did not exist when the graph was
        # built; until this line it quietly answers from the turns table.
        room_context.attach(client)
        client.run(settings.discord_bot_token.get_secret_value())
        sys.exit(0)

    if "--telegram" in sys.argv:  # run the Telegram gateway (needs TELEGRAM_BOT_TOKEN in .env)
        if settings.telegram_bot_token is None:
            print("--telegram needs TELEGRAM_BOT_TOKEN in .env (BotFather token).")
            sys.exit(1)
        # Same env-scare gate as --serve/--discord — this gateway checkpoints turns
        # too, so a wrong-database DATABASE_URL must refuse here just as hard.
        try:
            run_boot_assertions(settings)
        except BootConfigError as e:
            log.error(str(e))
            sys.exit(1)
        import asyncio  # aiogram's run() is async (Dispatcher.start_polling); discord.py's is sync

        from aerys_v2.factory import (
            action_allowlist_for,
            action_stack_for,
            guest_action_graph_for,
            build_graph,
            build_model,
            checkpointer_for,
            content_privacy_fn_for,
            context_fn_for,
            deep_gate_for,
            load_soul,
            mood_fn_for,
            portable_context_fn_for,
            room_context_fn_for,
            tier_models_for,
            face_pusher_for,
            turn_recorder_for,
        )
        from aerys_v2.service import ask, text_one_loop_flag
        from aerys_v2.transports.telegram_gateway import AerysTelegramClient

        # [01-05 PHOENIX] same degrade-safe arming as --serve/--discord: this
        # gateway's turns must trace too. No-op unless OTLP_ENDPOINT is set;
        # failures log and run on.
        from aerys_v2.tracing import wire_tracing; wire_tracing(settings)

        soul = load_soul(settings.soul_file_path)
        cp_ctx = checkpointer_for(settings)
        cp = cp_ctx.__enter__()  # held for the life of the gateway process
        # Telegram is a text channel just like Discord: greetings ride fast,
        # conversation rides standard (oauth pool when configured), research earns
        # deep until the daily cap says otherwise — identical tier routing.
        # Cross-surface continuity seams (track/memory-continuity), same wiring as
        # --discord: a Telegram DM/group joins the person's cross-surface thread, the
        # room block restores the shared-channel view, and the content-privacy judge
        # governs what DM content may carry into public.
        room_context = room_context_fn_for(settings)
        # Board #12: her portable turns, read back into the house body, so
        # "1 identity, 1 memory" holds in BOTH directions.
        portable_context = portable_context_fn_for(settings)
        reflex = reflex_for(settings)
        content_privacy = privacy_shadow_for(settings, content_privacy_fn_for(settings), reflex)
        graph = build_graph(
            build_model(settings), soul=soul, checkpointer=cp,
            history_window_messages=settings.history_window_messages,
            **_action_context(settings),
                context_trailing=settings.prompt_context_trailing,
            # long-term memory context: same wiring as --serve/--discord so
            # Telegram text chats recall memory too. None when
            # MEMORIES_DATABASE_URL is unset (degrade-safe on DB-less boxes).
            context_fn=context_fn_for(settings),
            tier_models=tier_models_for(settings),
            room_context_fn=room_context,
            portable_context_fn=portable_context,
            mood_fn=mood_fn_for(settings),      # #302: his DMs, desk and lens only (mood.py)
        )
        deep_gate = deep_gate_for(settings)
        # v2_turns audit writer (migration 001) — Telegram turns are audited too,
        # not just --serve/--discord. None when DATABASE_URL is unset.
        record_turn = turn_recorder_for(settings)
        # Panel-face seam: text turns move her desk face too (working/mood).
        face_push = face_pusher_for(settings)
        router = action_graph = guest_action_graph = None
        stack = action_stack_for(
            settings, soul, room_context_fn=room_context,
            portable_context_fn=portable_context)
        if stack is not None:
            router, action_graph = stack
            guest_action_graph = guest_action_graph_for(settings, soul, room_context_fn=room_context)
            router, reflex = _arm_live_reflex(settings, reflex, router, action_graph)

        # Identity resolution — the AUTH BOUNDARY (transports/resolver.py), wired
        # exactly as --discord. With the aerys DB, a known Telegram account resolves
        # to its real person_id (its OWN memories); a stranger or any second user
        # resolves COLD and can never inherit the owner. Without a DB everyone is
        # cold. Both paths set room-scoped privacy_context (dm=private, group=public).
        if settings.memories_database_url is not None:
            from aerys_v2.transports.resolver import db_resolver

            resolve = db_resolver(settings.memories_database_url)
        else:
            from aerys_v2.transports.resolver import identity_from_lookup

            def resolve(event):  # no DB: everyone cold, still room-scoped
                return identity_from_lookup(None, event)

        chat_ids = frozenset(
            int(c) for c in settings.telegram_chat_ids.split(",") if c.strip()
        )
        # /link, the same one Discord has (12/24): it needs the people database.
        link_fn = None
        if settings.memories_database_url is not None:
            from aerys_v2.factory import prod_rw_conn_factory_for
            from aerys_v2.transports.discord_link import link_door

            link_fn = link_door(prod_rw_conn_factory_for(settings), "telegram",
                                (settings.owner_person_id, *_house_ids(settings)))
        from aerys_v2.reach import unheard_for
        from aerys_v2.tools.pass_to_chris import relay_queue_for

        client = AerysTelegramClient(
            ask_fn=lambda text, identity, thread: ask(
                graph, text, identity=identity, thread_id=thread,
                router=router, action_graph=action_graph, guest_action_graph=guest_action_graph,
                deep_allowed=deep_gate,
                # AUTH GATE: house control + tools are allowlist-only, same as
                # --discord. A DM'er / group member not in the allowlist gets
                # chat-only (enforced in ask()). Owner is always in.
                action_allowlist=action_allowlist_for(settings),
                record_turn=record_turn,
                content_privacy_classifier=content_privacy, reflex=reflex,
                face_push=face_push,
                # D79: one her for household DMs (off unless TEXT_ONE_LOOP / its file says on).
                text_one_loop=text_one_loop_flag(settings),
            ),
            resolve_fn=resolve,
            allowed_chat_ids=chat_ids,
            link_fn=link_fn,
            undelivered=unheard_for(settings, relay_queue_for(settings),
                                    lead="My answer on Telegram didn't go out. Here it is:"),
        )
        # aiogram's run() is a coroutine (unlike discord.py's blocking run()), so
        # the CLI owns the event loop here via asyncio.run.
        asyncio.run(client.run(settings.telegram_bot_token.get_secret_value()))
        sys.exit(0)

    log.info(
        "aerys-v2 ready | model=%s soul=%s otlp=%s",
        settings.model,
        settings.soul_file_path,
        "on" if settings.otlp_endpoint else "off",
    )

    stop = threading.Event()  # create an event to signal shutdown

    def _shutdown(signum, frame):  # signal handler for SIGINT/SIGTERM
        log.info(
            "received signal %s, shutting down", signum
        )  # signal handler sets the event, which unblocks stop.wait() below
        stop.set()  # set the event to signal shutdown

    signal.signal(signal.SIGTERM, _shutdown)  # handle SIGTERM for graceful shutdown
    signal.signal(
        signal.SIGINT, _shutdown
    )  # handle SIGINT (Ctrl+C) for graceful shutdown

    stop.wait()  # block here until the event is set by the signal handler
    log.info(
        "aerys-v2 has stopped gracefully"
    )  # once we get here, we know the shutdown signal was received and we can exit cleanly


def _house_ids(settings) -> tuple:
    """The household members named for house control: like the owner's, their record stays in any /link."""
    return tuple(p.strip() for p in (getattr(settings, "house_control_person_ids", "") or "").split(",") if p.strip())


def _household_kw(settings) -> dict:
    """#344: the household shelf for /aerys-forget and /aerys-correct, only when HOUSEHOLD_SHELF is on."""
    if not getattr(settings, "household_shelf", False):
        return {}
    from aerys_v2.services.household import ensure

    return {"household": ensure(settings)}
