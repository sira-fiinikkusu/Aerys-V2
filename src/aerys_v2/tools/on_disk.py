"""A file on its way through this machine, on disk and not in memory (Stitch Loop, 12/29: one of 50 MB took about 95). The only
place where a tool of hers writes a file (tests/test_my_code.py keeps the list), and it has no name and no path: nobody can open
it, nothing of hers can be it, and it is gone when it is closed."""
from __future__ import annotations

import tempfile
from collections.abc import Iterable
from typing import IO


def nameless_file() -> IO[bytes]:
    return tempfile.TemporaryFile()


def lay_down(pieces: Iterable[bytes], into: IO[bytes], most: int | None = None) -> int:
    """PIECES as all there is in INTO, which is left at its start; their whole size. Past MOST they are only counted."""
    into.seek(0)
    into.truncate()
    size = 0
    for piece in pieces:
        size += len(piece)
        if most is None or size <= most:
            into.write(piece)
    into.seek(0)
    return size
