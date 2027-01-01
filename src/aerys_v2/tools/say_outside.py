"""say_outside: she says something to whoever is standing outside, through the camera's own speaker, when one of the household asks
her to (owner 12/31: "the baseus camera has a mic and speaker iirc, like the doorbell. could she.... greet people"; agreed: first he
talks through her, "tell them to leave it at the door").

Her words become sound where all her speech does (Home Assistant, her own voice) and go to a small door beside the camera, which
plays them and answers only once they were said. It hears nothing back: she can't claim what somebody out there answered.

Only on a person's own turn. Not on a wake-up, a job's return or anything that runs without somebody: greeting people by herself
is a later step, and his to switch on. Never raises.
"""
from __future__ import annotations

import logging
import re
from collections.abc import Callable

import httpx
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from aerys_v2.state import identity_from_config

log = logging.getLogger(__name__)

MOST = 300                       # characters: about twenty seconds, which is what the camera takes in one go


def build_say_outside_tool(*, door_url: str, door_key: str, ha_url: str, ha_token: str, engine: str, voice: str, language: str,
                           client: httpx.Client | None = None, spoken: Callable[[str], str] | None = None):
    # the camera needs about five seconds to open and up to twenty to say it; a slow start or a second try can take it to ninety (say_door.py)
    http, base, house = client or httpx.Client(timeout=httpx.Timeout(100.0, connect=5.0)), ha_url.rstrip("/"), {"Authorization": f"Bearer {ha_token}"}

    def sound(text: str) -> bytes:
        r = http.post(f"{base}/api/tts_get_url", headers=house, timeout=20.0,
                      json={"engine_id": engine, "message": text, "language": language, "options": {"voice": voice}})
        r.raise_for_status()
        path = r.json()["path"]
        if not str(path).startswith("/api/tts_proxy/"):
            raise ValueError("not a sound of the house")
        r = http.get(f"{base}{path}", timeout=20.0)
        r.raise_for_status()
        if not r.content:
            raise ValueError("an empty sound")
        return r.content

    @tool
    def say_outside(words: str, config: RunnableConfig) -> str:
        """Say something out loud to whoever is outside at the garage and the front walkway, through the camera's speaker.

        CALL THIS TOOL when someone at home asks you to speak to a person outside: "tell them to leave it at the door", "say
        I'll be right there", "tell the delivery guy thanks", "ask them to wait a minute".
        "Them" has to be somebody out there: you or they just spoke of someone outside, or the words only fit a visitor. "Tell them
        we'll push it on Friday" or "let them know the ticket is closed" is talk on a call, and "tell your mom hi" is for somebody
        inside: not this tool. When you can't tell who is meant, ask first. What goes out of that speaker, strangers hear.

        words: exactly what you say out there, in your own voice, as you'd say it to a stranger at the door: friendly, one or two
        short sentences, at most 300 characters. Pass on what you were asked to. Unless they told you to say it, leave out names,
        whether anyone is home or for how long, and anything about the house. No emoji, no stage directions.

        It takes about ten seconds. Returns whether it was said. You can't hear an answer from out there: never say what they
        replied. If it was not said, tell the person who asked, plainly.
        """
        identity = identity_from_config(config)
        thread = str(((config or {}).get("configurable") or {}).get("thread_id") or "").strip().lower()
        if thread.startswith("kael:") or identity.get("unattended") or identity.get("home_job_return") or str(identity.get("platform") or "").strip().lower() == "wake":
            return "Not said: you speak to people outside only when somebody at home asks you to, in that same conversation."
        text = " ".join(re.sub(r"\[[^\]]*\]", " ", words or "").split())
        text = (spoken(text) if spoken else text).strip()
        if not text:
            return "Not said: there were no words in it."
        if len(text) > MOST:
            return f"Not said: that's {len(text)} characters, and the camera's speaker takes about {MOST}. Say it shorter."
        try:
            made = sound(text)
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as e:
            log.warning("say outside: no sound (%s)", type(e).__name__)
            return f"Not said: your voice couldn't be made into sound just now ({type(e).__name__})."
        try:
            r = http.post(door_url, headers={"Authorization": f"Bearer {door_key}"}, content=made)
        except httpx.ConnectError:
            return "Not said: the camera's speaker can't be reached."
        except httpx.HTTPError as e:
            log.warning("say outside: no answer (%s)", type(e).__name__)
            return "MAY HAVE GONE: the camera's speaker never answered, so it isn't known whether it was said. Don't claim it was, and don't say it again unasked."
        try:
            got = r.json()
        except ValueError:
            got = {}
        got = got if isinstance(got, dict) else {}
        if r.status_code == 200 and got.get("said") is True:
            log.info("say outside: said (%s s)", got.get("seconds"))
            return f'Said outside, out loud.\nYour words: "{text}"'
        log.info("say outside: not said (%s)", r.status_code)
        why = str(got.get("why") or "the camera refused it")[:120]
        return f"Only part of it was said outside: {why}." if got.get("seconds") else f"Not said: {why}."

    return say_outside
