"""The in-process transport: every agent in one event loop, nothing on a network. For the tests and
the simulation (it runs on simulated time); it keeps Zenoh's semantics (aaspire_mas.transport)."""
from __future__ import annotations

import asyncio
from collections import Counter, deque
from datetime import datetime, timezone
from typing import AsyncIterator

from .. import clock as clocks
from ..keyexpr import concrete, intersects
from . import (DATA, DELETE, MESSAGE, PUT, Handle, Handler, Request, Sample, Subscription, Transport, check_name,
               replies)


class InProcessTransport(Transport):
    def __init__(self, line: str = "lab"):
        super().__init__(line)
        self._subscribers: list[tuple[str, Subscription]] = []
        self._servers: list[tuple[str, Handler]] = []
        self._tokens: Counter[str] = Counter()
        self._watchers: list[tuple[str, Subscription]] = []
        self._kept: dict[str, bytes] = {}
        self._history: dict[str, deque[Sample]] = {}
        self._sequence: Counter[str] = Counter()
        self._last = 0

    def timestamp(self) -> str:
        """A hybrid logical clock on the loop's clock: strictly increasing within the process."""
        now = max(int(clocks.current().now() * 1e9), self._last + 1)       # nanoseconds
        self._last = now
        return datetime.fromtimestamp(now // 10**9, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.") + f"{now % 10**9:09d}Z/inprocess"

    def _deliver(self, key: str, payload: bytes, attachment: dict | None) -> bool:
        self._sequence[key] += 1
        sample = Sample(key, bytes(payload), attachment=attachment, timestamp=self.timestamp(),
                        source=("inprocess", self._sequence[key]))
        if key in self._history:
            self._history[key].append(sample)
        taken = False
        for keyexpr, subscription in list(self._subscribers):
            if intersects(keyexpr, key):
                subscription.deliver(sample)
                taken = True
        return taken

    async def send(self, to: str, payload: bytes, attachment: dict | None = None, priority: str = MESSAGE) -> bool:
        return self._deliver(self.inbox_key(to), payload, attachment)

    async def publish(self, key: str, payload: bytes, keep: bool = False, attachment: dict | None = None,
                      priority: str = DATA, history: int = 0) -> None:
        if not concrete(key):
            raise ValueError(f"publish to a key without wildcards, not {key!r}")
        if keep:
            self._kept[key] = bytes(payload)
        if history and (key not in self._history or self._history[key].maxlen < history):
            self._history[key] = deque(self._history.get(key, ()), maxlen=history)
        self._deliver(key, payload, attachment)

    async def subscribe(self, keyexpr: str, history: bool = False) -> Subscription:
        async def close():
            self._subscribers.remove(entry)
        entry = (keyexpr, Subscription(close))
        if history:                                              # what history-keeping publishers kept, first
            for key, kept in self._history.items():
                if intersects(keyexpr, key):
                    for sample in kept:
                        entry[1].deliver(sample)
        self._subscribers.append(entry)
        return entry[1]

    async def query_stream(self, keyexpr: str, payload: bytes | None = None, timeout: float = 1.0,
                           attachment: dict | None = None) -> AsyncIterator[Sample]:
        request = Request(keyexpr, payload, attachment)
        asked = {asyncio.ensure_future(handler(request)): served
                 for served, handler in list(self._servers) if intersects(served, keyexpr)}
        loop = asyncio.get_running_loop()
        end = loop.time() + timeout
        try:
            pending = set(asked)
            while pending:
                done, pending = await asyncio.wait(pending, timeout=max(0.0, end - loop.time()),
                                                   return_when=asyncio.FIRST_COMPLETED)
                if not done:
                    break                                        # the timeout: the rest missed it
                for task in done:
                    if task.exception() is None:
                        for k, p in replies(task.result(), asked[task]):
                            if intersects(k, keyexpr):
                                yield Sample(k, p, timestamp=self.timestamp())
        finally:
            for task in asked:
                task.cancel()

    async def serve(self, keyexpr: str, handler: Handler) -> Handle:
        entry = (keyexpr, handler)
        self._servers.append(entry)

        async def close():
            self._servers.remove(entry)
        return Handle(close)

    async def providers(self, keyexpr: str) -> bool:
        return any(intersects(served, keyexpr) for served, _ in self._servers)

    async def declare_alive(self, name: str) -> Handle:
        check_name(name)
        self._tokens[name] += 1
        if self._tokens[name] == 1:
            self._tell(name, PUT)

        async def close():
            self._tokens[name] -= 1
            if self._tokens[name] <= 0:
                del self._tokens[name]
                self._tell(name, DELETE)
        return Handle(close)

    def _tell(self, name: str, kind: str) -> None:
        for keyexpr, watcher in list(self._watchers):
            if intersects(keyexpr, name):
                watcher.deliver(Sample(name, b"", kind))

    async def alive_names(self, keyexpr: str = "**") -> list[str]:
        return sorted(n for n in self._tokens if intersects(keyexpr, n))

    async def watch_alive(self, keyexpr: str = "**") -> Subscription:
        async def close():
            self._watchers.remove(entry)
        entry = (keyexpr, Subscription(close))
        self._watchers.append(entry)
        for name in list(self._tokens):                     # those alive already, first
            if intersects(keyexpr, name):
                entry[1].deliver(Sample(name, b"", PUT))
        return entry[1]

    async def latest(self, keyexpr: str) -> list[Sample]:
        return [Sample(k, p) for k, p in self._kept.items() if intersects(keyexpr, k)]
