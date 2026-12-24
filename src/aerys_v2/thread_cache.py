"""Her threads, read once and kept (#350 item 13, 12/24).

Every turn read his whole conversation from the database one to three times: 3,410 messages, 128 ms each time on the
Jetson, more with every message he ever sends. CachedSaver keeps the newest checkpoint of the last few threads as it was
decoded, and asks the database one small question instead: is this still the newest, and untouched? Any other answer (her
Discord process wrote, a line was retagged, a row was edited by hand) and it is read again, whole, as before. So the
database stays the only truth, and the brain, Discord and Telegram processes can share a thread as they always have.

After a save the new checkpoint is read in the background, so the next turn finds it ready.
"""
from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from copy import deepcopy
from typing import Any

from langgraph.checkpoint.base import CheckpointTuple, get_checkpoint_id
from langgraph.checkpoint.postgres import PostgresSaver

log = logging.getLogger(__name__)

KEEP = 8                     # threads held in memory; his own is about 25 MB decoded, the others are small
#: The newest checkpoint's id, and Postgres's own row versions (xmin) of everything get_tuple reads for it.
STAMP_SQL = """\
SELECT c.checkpoint_id AS id, c.xmin::text AS row,
  (SELECT string_agg(b.channel || ':' || b.xmin::text, ',' ORDER BY b.channel)
     FROM jsonb_each_text(c.checkpoint -> 'channel_versions') v
     JOIN checkpoint_blobs b ON b.thread_id = c.thread_id AND b.checkpoint_ns = c.checkpoint_ns
                            AND b.channel = v.key AND b.version = v.value) AS blobs,
  (SELECT string_agg(w.task_id || ':' || w.idx || ':' || w.xmin::text, ',' ORDER BY w.task_id, w.idx)
     FROM checkpoint_writes w
    WHERE w.thread_id = c.thread_id AND w.checkpoint_ns = c.checkpoint_ns AND w.checkpoint_id = c.checkpoint_id) AS writes
FROM checkpoints c
WHERE c.thread_id = %s AND c.checkpoint_ns = %s
ORDER BY c.checkpoint_id DESC LIMIT 1
"""


def _own(value: Any) -> Any:
    return list(value) if isinstance(value, list) else dict(value) if isinstance(value, dict) else value


def _copy(kept: CheckpointTuple) -> CheckpointTuple:
    """The caller's own copy, all the way down, except the messages: those are shared, and nothing changes one in place.
    All the way down matters (review 12/24): LangGraph marks what each node has seen inside checkpoint["versions_seen"] as
    it runs, and a mark left in the kept copy made a later turn skip her answer."""
    cp = {k: {c: _own(x) for c, x in v.items()} if k == "channel_values" else deepcopy(v) for k, v in kept.checkpoint.items()}
    return CheckpointTuple(deepcopy(kept.config), cp, deepcopy(kept.metadata), deepcopy(kept.parent_config),
                           _own(kept.pending_writes))


class CachedSaver(PostgresSaver):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._kept: OrderedDict[tuple[str, str], tuple[tuple, CheckpointTuple]] = OrderedDict()
        self._keeping = threading.Lock()
        self._reading: set[tuple[str, str]] = set()

    def _stamp(self, key: tuple[str, str]) -> tuple | None:
        with self._cursor() as cur:
            cur.execute(STAMP_SQL, key)
            row = cur.fetchone()
        return None if row is None else (row["id"], row["row"], row["blobs"], row["writes"])

    def get_tuple(self, config):
        if get_checkpoint_id(config):                 # an older one, by name: not what is kept here
            return super().get_tuple(config)
        key = (str(config["configurable"]["thread_id"]), str(config["configurable"].get("checkpoint_ns", "")))
        stamp = self._stamp(key)
        if stamp is None:
            return None
        with self._keeping:
            kept = self._kept.get(key)
            if kept is not None and kept[0] == stamp:
                self._kept.move_to_end(key)
                return _copy(kept[1])
        # The stamp is from BEFORE this read: a save in between leaves a stamp that won't match, so it is read again.
        fresh = super().get_tuple(config)
        if fresh is None:
            return None
        if fresh.config["configurable"]["checkpoint_id"] != stamp[0]:
            return fresh                               # somebody saved in between: right for now, not to be kept
        with self._keeping:
            self._kept[key] = (stamp, fresh)
            self._kept.move_to_end(key)
            while len(self._kept) > KEEP:
                self._kept.popitem(last=False)
        return _copy(fresh)

    def put(self, config, checkpoint, metadata, new_versions):
        out = super().put(config, checkpoint, metadata, new_versions)
        key = (str(config["configurable"]["thread_id"]), str(config["configurable"].get("checkpoint_ns", "")))
        with self._keeping:
            ready = key in self._kept and key not in self._reading
            if ready:
                self._reading.add(key)
        if ready:
            try:
                timer = threading.Timer(READ_AHEAD_S, self._read_ahead, args=(key,))
                timer.daemon = True
                timer.start()
            except RuntimeError:                       # no thread to spare: the save stands, the next turn reads it itself
                with self._keeping:
                    self._reading.discard(key)
        return out

    def _read_ahead(self, key: tuple[str, str]) -> None:
        with self._keeping:
            self._reading.discard(key)
        try:
            self.get_tuple({"configurable": {"thread_id": key[0], "checkpoint_ns": key[1]}})
        except Exception:  # noqa: BLE001 -- only a head start; the next turn reads it itself
            log.debug("thread cache: reading ahead failed", exc_info=True)


#: How long after a save the thread is read again for the next turn: past the end of the turn that saved it.
READ_AHEAD_S = 1.0
