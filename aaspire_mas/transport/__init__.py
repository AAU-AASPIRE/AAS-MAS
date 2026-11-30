"""How agents reach each other: the transport interface, with two implementations, in-process
(``inprocess``: one event loop, no network; tests and the simulation) and Zenoh (``zenoh``: the line,
across processes and computers).

Every key is relative to the line's prefix ``aaspire/<line>/`` (mas-framework.md, section 4):

| Primitive | What |
| --- | --- |
| ``send(to, payload)`` / ``inbox(name)`` | a message to one agent (``agent/<name>/inbox``); ``send`` says whether an agent with that inbox is there, so a message to an agent that is gone fails at once instead of at a deadline |
| ``publish(key, payload, keep, history)`` / ``subscribe(keyexpr, history)`` | publish-subscribe; ``keep``: ``latest`` answers it; ``history``: the last n samples are kept for subscribers that join later (and missed samples recovered), which a subscriber with ``history`` asks for |
| ``query(keyexpr, payload, timeout)`` / ``query_stream`` / ``serve(keyexpr, handler)`` | a call to many: the answers of every server whose key expression meets the query's, until each has answered or the timeout; ``query_stream`` gives each answer as it comes |
| ``providers(keyexpr)`` | whether any server's key expression meets it now (nobody offers a capability: known at once) |
| ``declare_alive(name)`` / ``alive(name)`` / ``alive_names`` / ``watch_alive(keyexpr)`` | liveliness: a token held while the agent runs, gone when it stops or its process dies |
| ``latest(keyexpr)`` | the last payload published with ``keep`` under each key that meets ``keyexpr`` |
| ``timestamp()`` | a hybrid logical clock's timestamp: ordered across the processes of a line |

Payloads are bytes: what crosses a process boundary crosses the in-process transport too. A
publication or message may carry an **attachment** (a JSON object beside the payload: the trace's
correlation ids travel in it) and a **priority**: ``CONTROL`` (people's actions, governance) before
``MESSAGE`` (between agents) before ``DATA`` (state, events) before ``TRACE`` (the journal).
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
from typing import AsyncIterator, Awaitable, Callable, Iterable

from ..keyexpr import concrete

PUT, DELETE = "put", "delete"
CONTROL, MESSAGE, DATA, TRACE = "control", "message", "data", "trace"
PRIORITIES = (CONTROL, MESSAGE, DATA, TRACE)


@dataclass(frozen=True)
class Sample:
    key: str                     # relative to the line's prefix; for liveliness, the agent's name
    payload: bytes = b""
    kind: str = PUT              # DELETE: a liveliness token gone
    attachment: dict | None = None
    timestamp: str | None = None                 # the publisher's HLC timestamp, where the transport has one
    source: tuple[str, int] | None = None        # the publisher and its sequence number, where known


@dataclass(frozen=True)
class Request:
    """A query as a server sees it."""
    key: str                     # the query's key expression, relative to the line's prefix
    payload: bytes | None = None
    attachment: dict | None = None


# A server's answer to a query: payloads under its own (concrete) key, or (key, payload) pairs.
Handler = Callable[[Request], Awaitable["bytes | Iterable[tuple[str, bytes]] | None"]]


def encode_attachment(attachment: dict | None) -> bytes | None:
    return None if attachment is None else json.dumps(attachment, separators=(",", ":")).encode()


def decode_attachment(raw) -> dict | None:
    if raw is None:
        return None
    try:
        found = json.loads(bytes(raw))
    except (ValueError, TypeError):
        return None
    return found if isinstance(found, dict) else None


class Handle:
    """Something declared (a server, a token): ``close()`` takes it back."""

    def __init__(self, close: Callable[[], Awaitable[None]]):
        self._close, self.closed = close, False

    async def close(self) -> None:
        if not self.closed:
            self.closed = True
            await self._close()


class Subscription:
    """Samples as they come: ``await get(timeout)``, or ``async for``. ``missed`` counts samples a
    history-keeping publisher sent that never came (where the transport can tell)."""

    _END = object()

    def __init__(self, close: Callable[[], Awaitable[None]] | None = None):
        self._queue: asyncio.Queue[Sample] = asyncio.Queue()
        self._close = close
        self._loop = asyncio.get_running_loop()
        self.closed = False
        self.missed = 0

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
            found = self._queue.get_nowait()
        except asyncio.QueueEmpty:
            if timeout is not None and timeout <= 0:
                return None
            try:
                found = await asyncio.wait_for(self._queue.get(), timeout)
            except asyncio.TimeoutError:
                return None
        if found is self._END:
            self._queue.put_nowait(found)                # closed: stays so
            return None
        return found

    def __aiter__(self) -> AsyncIterator[Sample]:
        return self

    async def __anext__(self) -> Sample:
        found = await self._queue.get()
        if found is self._END:
            self._queue.put_nowait(found)
            raise StopAsyncIteration
        return found

    async def close(self) -> None:
        """Ends it: whoever iterates over it stops."""
        if not self.closed:
            self.closed = True
            self._queue.put_nowait(self._END)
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

    async def send(self, to: str, payload: bytes, attachment: dict | None = None, priority: str = MESSAGE) -> bool:
        """``payload`` into ``to``'s inbox; whether an agent with that inbox was there to take it."""
        raise NotImplementedError                                                  # pragma: no cover

    async def inbox(self, name: str) -> Subscription:
        return await self.subscribe(self.inbox_key(name))

    async def publish(self, key: str, payload: bytes, keep: bool = False, attachment: dict | None = None,
                      priority: str = DATA, history: int = 0) -> None:            # pragma: no cover
        raise NotImplementedError

    async def subscribe(self, keyexpr: str, history: bool = False) -> Subscription:  # pragma: no cover
        raise NotImplementedError

    async def query(self, keyexpr: str, payload: bytes | None = None, timeout: float = 1.0,
                    attachment: dict | None = None) -> list[Sample]:
        return [s async for s in self.query_stream(keyexpr, payload, timeout, attachment)]

    def query_stream(self, keyexpr: str, payload: bytes | None = None, timeout: float = 1.0,
                     attachment: dict | None = None) -> AsyncIterator[Sample]:     # pragma: no cover
        raise NotImplementedError

    async def serve(self, keyexpr: str, handler: Handler) -> Handle:               # pragma: no cover
        raise NotImplementedError

    async def providers(self, keyexpr: str) -> bool:                               # pragma: no cover
        raise NotImplementedError

    async def declare_alive(self, name: str) -> Handle:                            # pragma: no cover
        raise NotImplementedError

    async def alive(self, name: str) -> bool:
        return name in await self.alive_names(name)

    async def alive_names(self, keyexpr: str = "**") -> list[str]:               # pragma: no cover
        raise NotImplementedError

    async def watch_alive(self, keyexpr: str = "**") -> Subscription:               # pragma: no cover
        raise NotImplementedError

    async def latest(self, keyexpr: str) -> list[Sample]:                          # pragma: no cover
        raise NotImplementedError

    def timestamp(self) -> str:                                                    # pragma: no cover
        raise NotImplementedError

    async def __aenter__(self) -> "Transport":
        await self.open()
        return self

    async def __aexit__(self, *exc) -> None:
        await self.close()
