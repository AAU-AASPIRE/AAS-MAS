"""How agents reach each other: the transport interface, with two implementations, in-process
(``inprocess``: one event loop, no network; tests and the simulation) and Zenoh (``zenoh``: the line,
across processes and computers).

Every key is relative to the line's prefix ``aaspire/<line>/`` (mas-framework.md, section 4):

| Primitive | What |
| --- | --- |
| ``send(to, payload)`` / ``inbox(name)`` | a message to one agent (``agent/<name>/inbox``) |
| ``publish(key, payload, keep)`` / ``subscribe(keyexpr)`` | publish-subscribe; ``keep``: ``latest`` answers it |
| ``query(keyexpr, payload, timeout)`` / ``serve(keyexpr, handler)`` | a call to many: the answers of every server whose key expression meets the query's, until each has answered or the timeout |
| ``declare_alive(name)`` / ``alive(name)`` / ``watch_alive(keyexpr)`` | liveliness: a token held while the agent runs, gone when it stops or its process dies |
| ``latest(keyexpr)`` | the last payload published with ``keep`` under each key that meets ``keyexpr`` |

Payloads are bytes: what crosses a process boundary crosses the in-process transport too.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import AsyncIterator, Awaitable, Callable, Iterable

from ..keyexpr import concrete

PUT, DELETE = "put", "delete"


@dataclass(frozen=True)
class Sample:
    key: str                     # relative to the line's prefix; for liveliness, the agent's name
    payload: bytes = b""
    kind: str = PUT              # DELETE: a liveliness token gone


# A server's answer to a query: payloads under its own (concrete) key, or (key, payload) pairs.
Handler = Callable[[str, "bytes | None"], Awaitable["bytes | Iterable[tuple[str, bytes]] | None"]]


class Handle:
    """Something declared (a server, a token): ``close()`` takes it back."""

    def __init__(self, close: Callable[[], Awaitable[None]]):
        self._close, self.closed = close, False

    async def close(self) -> None:
        if not self.closed:
            self.closed = True
            await self._close()


class Subscription:
    """Samples as they come: ``await get(timeout)``, or ``async for``."""

    def __init__(self, close: Callable[[], Awaitable[None]] | None = None):
        self._queue: asyncio.Queue[Sample] = asyncio.Queue()
        self._close = close
        self._loop = asyncio.get_running_loop()
        self.closed = False

    def deliver(self, sample: Sample) -> None:
        """From the loop's thread."""
        if not self.closed:
            self._queue.put_nowait(sample)

    def deliver_threadsafe(self, sample: Sample) -> None:
        """From another thread (a network library's)."""
        try:
            self._loop.call_soon_threadsafe(self.deliver, sample)
        except RuntimeError:                       # the loop has ended
            pass

    async def get(self, timeout: float | None = None) -> Sample | None:
        try:
            return await asyncio.wait_for(self._queue.get(), timeout)
        except asyncio.TimeoutError:
            return None

    def __aiter__(self) -> AsyncIterator[Sample]:
        return self

    async def __anext__(self) -> Sample:
        return await self._queue.get()

    async def close(self) -> None:
        if not self.closed:
            self.closed = True
            if self._close is not None:
                await self._close()


def replies(answer, served: str) -> list[tuple[str, bytes]]:
    """A server's answer as (key, payload) pairs; a bare payload is under the server's own key."""
    if answer is None:
        return []
    if isinstance(answer, (bytes, bytearray)):
        if not concrete(served):
            raise ValueError(f"a server under {served!r} answers with (key, payload) pairs, not a bare payload")
        return [(served, bytes(answer))]
    return [(k, bytes(p)) for k, p in answer]


def check_name(name: str) -> str:
    """An agent's name is one chunk of a key."""
    if not name or any(c in name for c in "/*$?#@ "):
        raise ValueError(f"an agent's name is one key chunk without / * $ ? # @ or spaces: {name!r}")
    return name


class Transport:
    """The interface (see the module's description)."""

    def __init__(self, line: str = "lab"):
        self.line = line

    @property
    def prefix(self) -> str:
        return f"aaspire/{self.line}"

    @staticmethod
    def inbox_key(name: str) -> str:
        return f"agent/{check_name(name)}/inbox"

    async def open(self) -> None:
        pass

    async def close(self) -> None:
        pass

    async def send(self, to: str, payload: bytes) -> None:
        await self.publish(self.inbox_key(to), payload)

    async def inbox(self, name: str) -> Subscription:
        return await self.subscribe(self.inbox_key(name))

    async def publish(self, key: str, payload: bytes, keep: bool = False) -> None:    # pragma: no cover
        raise NotImplementedError

    async def subscribe(self, keyexpr: str) -> Subscription:                         # pragma: no cover
        raise NotImplementedError

    async def query(self, keyexpr: str, payload: bytes | None = None, timeout: float = 1.0) -> list[Sample]:  # pragma: no cover
        raise NotImplementedError

    async def serve(self, keyexpr: str, handler: Handler) -> Handle:                 # pragma: no cover
        raise NotImplementedError

    async def declare_alive(self, name: str) -> Handle:                              # pragma: no cover
        raise NotImplementedError

    async def alive(self, name: str) -> bool:                                         # pragma: no cover
        raise NotImplementedError

    async def watch_alive(self, keyexpr: str = "**") -> Subscription:                 # pragma: no cover
        raise NotImplementedError

    async def latest(self, keyexpr: str) -> list[Sample]:                             # pragma: no cover
        raise NotImplementedError

    async def __aenter__(self) -> "Transport":
        await self.open()
        return self

    async def __aexit__(self, *exc) -> None:
        await self.close()
