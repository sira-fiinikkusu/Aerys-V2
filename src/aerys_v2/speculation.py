"""A voice banter turn started before the router has answered (perf: voice_router_parallel).

The router takes about a second (up to three) to say chat / action / cancel / drop. A voice banter turn used to
start only after it. Now it starts beside it, held by one SpeculationGate:

- Until the verdict, the run may build its prompt and make its first model pass. Nothing else: a tool call waits
  at the gate (action_loop.py), and so does every word it would say (service._voice_parallel_start).
- On chat the gate opens: the run is the turn, exactly as if it had started after the router.
- On action, cancel or drop the gate closes: the run is stopped where it stands. Its model call in flight is
  cancelled for real (the oauth pool cancels the call's task, and the CLI process is discarded; a streamed API call
  is closed at its next piece), no tool has run, and nothing it wrote reaches the turn's record.

What a run writes into the turn's shared holders before the verdict (refusal flags, the memories shown to her,
the outside-text holder) is kept on the run's own copies and handed to the turn only on chat (Held*).
"""

from __future__ import annotations

import contextlib
import contextvars
import logging
import threading
from typing import Callable

log = logging.getLogger(__name__)

#: Where the action loop finds the gate: in the run's configurable, under this key.
CONFIG_KEY = "speculation_gate"
#: The gate of the run this context belongs to (set in the speculative worker; copied into the loop's threads).
CURRENT: contextvars.ContextVar["SpeculationGate | None"] = contextvars.ContextVar("speculation_gate", default=None)
#: How long a held run waits for a verdict before it gives up. The router's own worst case is about 21 s (the 0.6 s
#: reflex, then a 10 s Haiku call with one retry); HA itself stops listening at 15 s.
VERDICT_WAIT_S = 60.0
#: After a verdict that is not chat, how long the early run's pool waits for the turn's own call to finish before it
#: starts its next CLI anyway.
SETTLE_AFTER_S = 5.0


class SpeculationAbandoned(BaseException):
    """The router did not say chat: the speculative run stops here. A BaseException on purpose, so no
    `except Exception` on the way out (a retry, the local lifeboat, a tool-error receipt) can turn it into
    another attempt."""


class SpeculationGate:
    """One speculative run's verdict: undecided, adopted (chat) or abandoned (anything else). Decided once."""

    def __init__(self) -> None:
        self._decided = threading.Event()
        self._lock = threading.Lock()
        self.adopted = False
        self._pending: list[Callable[[], None]] = []     # writes held until chat
        self._on_abandon: list[Callable[[], None]] = []  # cancels for calls in flight
        self._passes = 0                                 # model passes begun by the run
        self._settled = False                            # the turn is done with the run's pool (see when_settled)
        self._on_settled: list[Callable[[], None]] = []

    @property
    def decided(self) -> bool:
        return self._decided.is_set()

    @property
    def abandoned(self) -> bool:
        return self._decided.is_set() and not self.adopted

    def adopt(self) -> bool:
        """Chat: the run is the turn. Its held writes land now, in order. False: the run had already given up
        waiting (VERDICT_WAIT_S) and is gone."""
        with self._lock:
            if self._decided.is_set():
                return self.adopted
            self.adopted = True
            pending, self._pending, self._on_abandon = self._pending, [], []
            try:
                for write in pending:
                    try:
                        write()
                    except Exception:   # noqa: BLE001 - one held write failing never undoes the verdict
                        log.warning("speculation: a held write failed to land", exc_info=True)
            finally:
                self._decided.set()
        self.settle()               # chat: the run is the turn; nothing to wait for
        return True

    def abandon(self) -> None:
        """Not chat (or the turn ended without a verdict): stop the run, drop its held writes. A no-op once adopted."""
        with self._lock:
            if self._decided.is_set():
                return
            cancels, self._on_abandon, self._pending = self._on_abandon, [], []
            self._decided.set()
            waiting = bool(self._on_settled)
        if waiting:
            # Settled by the turn when its action call is done (service), or after SETTLE_AFTER_S at the latest.
            timer = threading.Timer(SETTLE_AFTER_S, self.settle)
            timer.daemon = True
            timer.start()
        for cancel in cancels:
            try:
                cancel()
            except Exception:   # noqa: BLE001 - a cancel that fails leaves that call to finish on its own
                log.warning("speculation: a cancel failed", exc_info=True)

    def when_settled(self, fn: Callable[[], None]) -> None:
        """Run FN once the turn is done with this run's pool: at chat at once; after a verdict that is not chat,
        when the turn's own model call has finished (settle) or SETTLE_AFTER_S on. Used to hold back the pool's next
        CLI spawn (oauth_model), so one new CLI starts at a time per turn."""
        with self._lock:
            if not self._settled:
                self._on_settled.append(fn)
                late = self._decided.is_set() and not self.adopted     # abandoned before this registered
            else:
                late = None
        if late is None:
            fn()
        elif late:
            timer = threading.Timer(SETTLE_AFTER_S, self.settle)
            timer.daemon = True
            timer.start()

    def settle(self) -> None:
        with self._lock:
            if self._settled:
                return
            self._settled = True
            fns, self._on_settled = self._on_settled, []
        for fn in fns:
            try:
                fn()
            except Exception:   # noqa: BLE001
                log.warning("speculation: a settled callback failed", exc_info=True)

    def wait(self, timeout: float | None = None) -> bool:
        """Block until the verdict; True on chat. No verdict in time counts as abandoned (fail closed)."""
        if not self._decided.wait(VERDICT_WAIT_S if timeout is None else timeout):
            self.abandon()
        return self.adopted

    def begin_pass(self) -> None:
        """A model pass is about to start. Before the verdict only the first one may: any other (a repair loop, a
        second try) waits for chat, so an abandoned run costs at most its one first call."""
        with self._lock:
            self._passes += 1
            first = self._passes == 1
        if self.abandoned:
            raise SpeculationAbandoned()
        if not first:
            self.hold()

    def hold(self) -> None:
        """Wait for the verdict and stop the run unless it was chat."""
        if not self.wait():
            raise SpeculationAbandoned()

    def commit(self, write: Callable[[], None]) -> None:
        """A write to the turn's shared state: now if adopted, at adoption if undecided, never if abandoned."""
        with self._lock:
            if self.adopted:
                write()
            elif not self._decided.is_set():
                self._pending.append(write)

    def on_abandon(self, cancel: Callable[[], None]) -> Callable[[], None]:
        """Register a cancel for a call in flight; returns its unregister. Already abandoned: cancelled now."""
        with self._lock:
            if not self._decided.is_set():
                self._on_abandon.append(cancel)

                def unregister() -> None:
                    with self._lock:
                        with contextlib.suppress(ValueError):
                            self._on_abandon.remove(cancel)

                return unregister
            abandoned = not self.adopted
        if abandoned:
            cancel()
        return lambda: None


def gate_of(config) -> SpeculationGate | None:
    """The gate of the run CONFIG belongs to, or None (every ordinary run)."""
    gate = ((config or {}).get("configurable") or {}).get(CONFIG_KEY)
    return gate if isinstance(gate, SpeculationGate) else None


def current() -> SpeculationGate | None:
    return CURRENT.get()


def abandoned() -> bool:
    gate = CURRENT.get()
    return gate is not None and gate.abandoned


def hold_current() -> None:
    """Before a retry or a second call: wait for this context's verdict (go on at chat, stop otherwise). A no-op
    outside a speculative run."""
    gate = CURRENT.get()
    if gate is not None:
        gate.hold()


def enabled_for(settings) -> bool:
    """voice_router_parallel takes effect only where an early call can be cancelled for real: voice on the oauth
    pool (build_agent_tool_models picks it exactly when all three backends say oauth). A metered API voice model's
    non-streamed call cannot be stopped and is billed, so there the reply starts after the router, as before."""
    return bool(getattr(settings, "voice_router_parallel", False)
                and getattr(settings, "model_backend", "") == "oauth"
                and getattr(settings, "oauth_tool_backend", "") == "oauth"
                and getattr(settings, "oauth_voice_backend", "") == "oauth")


def check() -> None:
    """Raise SpeculationAbandoned when this context's run was abandoned (a retry is never started)."""
    if abandoned():
        raise SpeculationAbandoned()


@contextlib.contextmanager
def cancel_on_abandon(cancel: Callable[[], None]):
    """While inside, an abandon of this context's run calls CANCEL (the call in flight stops)."""
    gate = CURRENT.get()
    unregister = gate.on_abandon(cancel) if gate is not None else (lambda: None)
    try:
        yield
    finally:
        unregister()


# ---- the turn's shared holders, held until chat ------------------------------------------------------------------

class HeldSet(set):
    """The turn's flag set as the speculative run sees it: its own adds are visible to it at once, and reach the
    turn's set only on chat."""

    def __init__(self, real: set, gate: SpeculationGate) -> None:
        super().__init__(real)
        self._real, self._gate = real, gate

    def add(self, item) -> None:
        super().add(item)
        self._gate.commit(lambda: self._real.add(item))


class HeldList(list):
    """The same, for a list the turn appends to (the memories shown to her)."""

    def __init__(self, real: list, gate: SpeculationGate) -> None:
        super().__init__(real)
        self._real, self._gate = real, gate

    def append(self, item) -> None:
        super().append(item)
        self._gate.commit(lambda: self._real.append(item))


class HeldDict(dict):
    """The same, for a holder dict the run writes keys into (the outside-text holder)."""

    def __init__(self, real: dict, gate: SpeculationGate) -> None:
        super().__init__(real)
        self._real, self._gate = real, gate

    def __setitem__(self, key, value) -> None:
        super().__setitem__(key, value)
        self._gate.commit(lambda: self._real.__setitem__(key, value))

    def setdefault(self, key, default=None):
        if key not in self:
            self[key] = default
        return self[key]

    def update(self, *args, **kwargs) -> None:
        for key, value in dict(*args, **kwargs).items():
            self[key] = value


def token_guard(gate: SpeculationGate):
    """A callback handler for the speculative run: an abandoned run's streamed model call is stopped at its next
    piece (raising inside the model's own stream closes its HTTP response)."""
    from langchain_core.callbacks import BaseCallbackHandler

    class _Guard(BaseCallbackHandler):
        raise_error = True
        run_inline = True

        def on_llm_new_token(self, token, **kwargs) -> None:
            if gate.abandoned:
                raise SpeculationAbandoned()

    return _Guard()


def middleware():
    """A layer of her action loop mounted before the outside guard (only the owner fence, a pure refusal, sits
    outside it): no tool call of a speculative run gets past it (to the guard's approval card, a home job or the
    tool itself) before the verdict is chat, and before it only the run's first model pass may start. Ordinary runs carry
    no gate and pass straight through. (The model node already holds a tool-calling pass at the verdict, before
    the panel line; this is the second lock on the same door.)"""
    import asyncio

    from langchain.agents.middleware import AgentMiddleware
    from langchain_core.messages import ToolMessage
    from langgraph.config import get_config

    def _gate(request) -> SpeculationGate | None:
        runtime_config = getattr(getattr(request, "runtime", None), "config", None)
        gate = gate_of(runtime_config)
        if gate is None:
            with contextlib.suppress(Exception):
                gate = gate_of(get_config())
        return gate or CURRENT.get()

    def _refused(request):
        call = getattr(request, "tool_call", None) or {}
        log.info("speculation: %s not run, the turn was not chat", call.get("name"))
        return ToolMessage(content="(not run)", tool_call_id=call.get("id") or "", name=str(call.get("name") or ""),
                           status="error")

    class SpeculationGateMiddleware(AgentMiddleware):
        def wrap_model_call(self, request, handler):
            gate = _gate(request)
            if gate is not None:
                gate.begin_pass()
            return handler(request)

        async def awrap_model_call(self, request, handler):
            gate = _gate(request)
            if gate is not None:
                await asyncio.to_thread(gate.begin_pass)
            return await handler(request)

        def wrap_tool_call(self, request, handler):
            gate = _gate(request)
            if gate is not None and not gate.wait():
                return _refused(request)
            return handler(request)

        async def awrap_tool_call(self, request, handler):
            gate = _gate(request)
            if gate is not None and not await asyncio.to_thread(gate.wait):
                return _refused(request)
            return await handler(request)

    return SpeculationGateMiddleware()
