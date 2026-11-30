"""Key expressions as Zenoh has them, for the in-process transport: chunks separated by ``/``; ``*``
is one chunk, ``**`` any number of chunks (none too), ``$*`` any part of a chunk (``filling$*``). A
chunk that starts with ``@`` is matched only by itself, never by a wildcard."""
from __future__ import annotations

from fnmatch import fnmatchcase
from functools import lru_cache


def intersects(a: str, b: str) -> bool:
    """Whether some key matches both ``a`` and ``b``."""
    return _intersects(tuple(a.split("/")), tuple(b.split("/")))


def _wild(chunk: str) -> bool:
    return chunk in ("*", "**") or "$*" in chunk


def _chunk(x: str, y: str) -> bool:
    if x.startswith("@") or y.startswith("@"):
        return x == y
    if x == "*" or y == "*":
        return True
    if "$*" in x and "$*" in y:
        return True                                        # two patterns: assumed to meet
    if "$*" in x:
        return fnmatchcase(y, x.replace("$*", "*"))
    if "$*" in y:
        return fnmatchcase(x, y.replace("$*", "*"))
    return x == y


@lru_cache(maxsize=4096)
def _intersects(a: tuple[str, ...], b: tuple[str, ...]) -> bool:
    if not a:
        return all(c == "**" for c in b)
    if not b:
        return all(c == "**" for c in a)
    x, y = a[0], b[0]
    if x == "**":
        return _intersects(a[1:], b) or (not y.startswith("@") and _intersects(a, b[1:]))
    if y == "**":
        return _intersects(a, b[1:]) or (not x.startswith("@") and _intersects(a[1:], b))
    return _chunk(x, y) and _intersects(a[1:], b[1:])


def concrete(key: str) -> bool:
    """A key without wildcards: one that can be published to."""
    return not any(_wild(c) for c in key.split("/"))
