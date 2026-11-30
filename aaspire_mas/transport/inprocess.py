"""The in-process transport: every agent in one event loop, nothing on a network. For the tests and
the simulation (it runs on simulated time); it keeps Zenoh's semantics (aaspire_mas.transport)."""
from __future__ import annotations

import asyncio
from collections import Counter

from ..keyexpr import concrete, intersects
from . import DELETE, PUT, Handle, Handler, Sample, Subscription, Transport, check_name, replies


class InProcessTransport(Transport):
    def __init__(self, line: str = "lab"):
        super().__init__(line)
        self._subscribers: list[tuple[str, Subscription]] = []
        self._servers: list[tuple[str, Handler]] = []
        self._tokens: Counter[str] = Counter()
        self._watchers: list[tuple[str, Subscription]] = []
        self._kept: dict[str, bytes] = {}

    async def publish(self, key: str, payload: bytes, keep: bool = False) -> None:
        if not concrete(key):
            raise ValueError(f"publish to a key without wildcards, not {key!r}")
        if keep:
            self._kept[key] = bytes(payload)
        for keyexpr, subscription in list(self._subscribers):
            if intersects(keyexpr, key):
                subscription.deliver(Sample(key, bytes(payload)))

    async def subscribe(self, keyexpr: str) -> Subscription:
        async def close():
            self._subscribers.remove(entry)
        entry = (keyexpr, Subscription(close))
        self._subscribers.append(entry)
        return entry[1]

    async def query(self, keyexpr: str, payload: bytes | None = None, timeout: float = 1.0) -> list[Sample]:
        asked = [(served, asyncio.ensure_future(handler(keyexpr, payload)))
                 for served, handler in list(self._servers) if intersects(served, keyexpr)]
        if not asked:
            return []
        await asyncio.wait([task for _, task in asked], timeout=timeout)
        found = []
        for served, task in asked:
            if not task.done():
                task.cancel()                       # too late: as a server that missed the timeout
            elif task.exception() is None:
                found += [Sample(k, p) for k, p in replies(task.result(), served) if intersects(k, keyexpr)]
        return found

    async def serve(self, keyexpr: str, handler: Handler) -> Handle:
        entry = (keyexpr, handler)
        self._servers.append(entry)

        async def close():
            self._servers.remove(entry)
        return Handle(close)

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

    async def alive(self, name: str) -> bool:
        return self._tokens.get(name, 0) > 0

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
