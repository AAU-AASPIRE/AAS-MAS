"""The Zenoh transport: agents across processes and computers (eclipse-zenoh, pinned: its Python API
changes between 1.x releases).

One session per process, shared by its agents. Peer to peer: one process listens
(``listen=["tcp/0.0.0.0:7447"]``), the others connect to it; on the line every process connects to
the stack's router (``zenohd``, ``connect=["tcp/<host>:7447"]``, ``mode="client"``), which also keeps
the stores. Multicast scouting is off unless asked for, so that two lines or two test runs on one
network do not find each other.

What of Zenoh each primitive uses (keys under ``aaspire/<line>/``):

- ``send``: a declared publisher per inbox (kept for the next message, the least used given up past
  ``PUBLISHERS``), reliable, congestion control BLOCK (a message is never dropped), express, priority
  DATA_HIGH; its **matching status** says whether the receiver is there;
- ``publish``: a declared publisher per key, encoding JSON, priority by kind; with ``history`` an
  **advanced publisher** with a cache of the last n samples and sample-miss detection, so subscribers
  that join later get them and missed ones are noticed and recovered; ``subscribe(history=True)`` is
  an **advanced subscriber** that asks for that history (late publishers too) and recovers;
- ``query``/``query_stream``: ``get`` with target ALL and no consolidation, every matching queryable
  answers until each has finished or the timeout; replies stream to the event loop as they come, and
  a stream given up cancels the query (a cancellation token); ``serve``: a queryable whose handler
  runs on the agents' event loop (the query is answered from there, then finalized);
- ``providers``: every server under a key without wildcards holds a **liveliness token**
  ``served/<key>`` while it serves, so a liveliness query tells who serves what (a querier's
  matching status only counts servers whose key covers the whole query, not ``cap/**/Filling/**``),
  and a server whose process died is gone from it at once;
- liveliness: tokens under ``alive/<name>``, a liveliness subscriber with history for ``watch_alive``,
  a liveliness query for ``alive_names``; a token goes when its session closes or its process dies
  (at once on one computer, across the network after the session's lease, ``lease`` seconds);
- ``timestamp``: the session's **hybrid logical clock**; with timestamping on, every sample carries
  its publisher's timestamp, so the journal orders entries across computers;
- attachments carry a JSON object beside the payload (the trace's correlation ids);
- ``latest``: each process answers for what it published with ``keep`` under ``@latest/<key>`` (a
  chunk starting with ``@`` is matched by no wildcard, so ``**`` queries do not reach it); the
  router's storage (deploy) keeps the same keys for processes that are gone.

Callbacks come on Zenoh's threads and are handed to the event loop.
"""
from __future__ import annotations

import asyncio
from collections import OrderedDict
import json
from typing import AsyncIterator

import zenoh
import zenoh.ext as zext

from ..keyexpr import concrete, intersects
from . import (CONTROL, DATA, DELETE, MESSAGE, PUT, TRACE, Handle, Handler, Request, Sample, Subscription, Transport,
               check_name, decode_attachment, encode_attachment, replies)

LATEST = "@latest"
PUBLISHERS = 256                 # declared publishers kept per session
PRIORITY = {CONTROL: zenoh.Priority.INTERACTIVE_HIGH, MESSAGE: zenoh.Priority.DATA_HIGH,
            DATA: zenoh.Priority.DATA, TRACE: zenoh.Priority.DATA_LOW}
JSON = zenoh.Encoding.APPLICATION_JSON


def _timestamp(sample) -> str | None:
    stamp = getattr(sample, "timestamp", None)
    return None if stamp is None else str(stamp)


def _source(sample) -> tuple[str, int] | None:
    info = getattr(sample, "source_info", None)
    if info is None:
        return None
    try:
        return str(info.source_id), int(info.source_sn)
    except (AttributeError, TypeError, ValueError):
        return None


class ZenohTransport(Transport):
    def __init__(self, line: str = "lab", listen: list[str] = (), connect: list[str] = (), mode: str = "peer",
                 multicast: bool = False, lease: float | None = None, config: dict | None = None):
        super().__init__(line)
        self.listen, self.connect, self.mode, self.multicast, self.lease = list(listen), list(connect), mode, multicast, lease
        self.extra = config or {}
        self.session: zenoh.Session | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._kept: dict[str, bytes] = {}
        self._latest = None
        self._publishers: OrderedDict[tuple[str, str], object] = OrderedDict()
        self._advanced: dict[str, object] = {}
        self._answering: set[asyncio.Task] = set()          # queries being answered: kept till done

    def config(self) -> zenoh.Config:
        conf = zenoh.Config()
        conf.insert_json5("mode", json.dumps(self.mode))
        conf.insert_json5("scouting/multicast/enabled", json.dumps(self.multicast))
        conf.insert_json5("timestamping/enabled", json.dumps({"router": True, "peer": True, "client": True}))
        if self.listen:
            conf.insert_json5("listen/endpoints", json.dumps(self.listen))
        if self.connect:
            conf.insert_json5("connect/endpoints", json.dumps(self.connect))
        if self.lease is not None:
            conf.insert_json5("transport/link/tx/lease", json.dumps(int(self.lease * 1000)))
        for path, value in self.extra.items():
            conf.insert_json5(path, json.dumps(value))
        return conf

    def _key(self, key: str) -> str:
        return f"{self.prefix}/{key}"

    def _relative(self, key) -> str:
        return str(key)[len(self.prefix) + 1:]

    def _sample(self, sample, key: str | None = None) -> Sample:
        return Sample(key if key is not None else self._relative(sample.key_expr), sample.payload.to_bytes(),
                      DELETE if sample.kind == zenoh.SampleKind.DELETE else PUT, decode_attachment(
                          sample.attachment.to_bytes() if sample.attachment is not None else None),
                      _timestamp(sample), _source(sample))

    async def open(self) -> None:
        self._loop = asyncio.get_running_loop()
        self.session = await asyncio.to_thread(zenoh.open, self.config())

    async def close(self) -> None:
        if self.session is not None:
            session, self.session = self.session, None
            self._publishers.clear()
            self._advanced.clear()
            self._latest = None
            try:
                await asyncio.to_thread(session.close)
            except zenoh.ZError:                     # a close that timed out: the session is gone anyway
                pass

    def _on_loop(self, call, *args) -> None:
        try:
            self._loop.call_soon_threadsafe(call, *args)
        except RuntimeError:                         # the loop has ended
            pass

    def timestamp(self) -> str:
        return str(self.session.new_timestamp())

    # Publishing ---------------------------------------------------------------------------------------

    def _publisher(self, key: str, priority: str, express: bool):
        """A declared publisher for ``key`` (kept, the least used given up past PUBLISHERS)."""
        found = self._publishers.get((key, priority))
        if found is None:
            found = self.session.declare_publisher(self._key(key), encoding=JSON, priority=PRIORITY[priority],
                                                   congestion_control=zenoh.CongestionControl.BLOCK, express=express)
            self._publishers[(key, priority)] = found
            while len(self._publishers) > PUBLISHERS:
                _, old = self._publishers.popitem(last=False)
                old.undeclare()
        else:
            self._publishers.move_to_end((key, priority))
        return found

    async def send(self, to: str, payload: bytes, attachment: dict | None = None, priority: str = MESSAGE) -> bool:
        key = self.inbox_key(to)
        fresh = (key, priority) not in self._publishers
        publisher = self._publisher(key, priority, express=True)
        if fresh:                                    # a new publisher learns who matches (through a router: two trips)
            for _ in range(100):
                if publisher.matching_status.matching:
                    break
                await asyncio.sleep(0.01)
        matching = publisher.matching_status.matching
        publisher.put(bytes(payload), attachment=encode_attachment(attachment))
        return matching

    async def publish(self, key: str, payload: bytes, keep: bool = False, attachment: dict | None = None,
                      priority: str = DATA, history: int = 0) -> None:
        if keep:
            self._kept[key] = bytes(payload)
            if self._latest is None:
                self._latest = self.session.declare_queryable(self._key(f"{LATEST}/**"), self._answer_latest)
        if history:
            publisher = self._advanced.get(key)
            if publisher is None:
                publisher = zext.declare_advanced_publisher(
                    self.session, self._key(key), encoding=JSON, priority=PRIORITY[priority],
                    congestion_control=zenoh.CongestionControl.BLOCK, cache=zext.CacheConfig(history),
                    sample_miss_detection=zext.MissDetectionConfig(heartbeat=1.0), publisher_detection=True)
                self._advanced[key] = publisher
        else:
            publisher = self._publisher(key, priority, express=False)
        publisher.put(bytes(payload), attachment=encode_attachment(attachment))

    async def subscribe(self, keyexpr: str, history: bool = False) -> Subscription:
        # The subscription first: a subscriber with history is handed samples while it is declared.
        handles: list = []

        async def close():
            for handle in reversed(handles):
                handle.undeclare()
        found = Subscription(close)

        def on(sample):
            found.deliver_threadsafe(self._sample(sample))

        if history:
            subscriber = zext.declare_advanced_subscriber(
                self.session, self._key(keyexpr), on,
                history=zext.HistoryConfig(detect_late_publishers=True),
                recovery=zext.RecoveryConfig(heartbeat=True), subscriber_detection=True)

            def count(n: int) -> None:
                found.missed += n

            def missed(miss):                        # on a Zenoh thread: counted on the loop
                self._on_loop(count, int(getattr(miss, "nb", 1)))
            handles += [subscriber, subscriber.sample_miss_listener(missed)]
        else:
            handles.append(self.session.declare_subscriber(self._key(keyexpr), on))
        return found

    # Queries ------------------------------------------------------------------------------------------

    async def query_stream(self, keyexpr: str, payload: bytes | None = None, timeout: float = 1.0,
                           attachment: dict | None = None) -> AsyncIterator[Sample]:
        queue: asyncio.Queue = asyncio.Queue()
        ended = object()
        cancel = zenoh.CancellationToken()

        def on(reply):
            if reply.ok is not None:
                self._on_loop(queue.put_nowait, self._sample(reply.ok))

        def drop():
            self._on_loop(queue.put_nowait, ended)

        options = {"payload": payload} if payload is not None else {}
        if attachment is not None:
            options["attachment"] = encode_attachment(attachment)
        self.session.get(self._key(keyexpr), zenoh.handlers.Callback(on, drop), target=zenoh.QueryTarget.ALL,
                         consolidation=zenoh.ConsolidationMode.NONE, timeout=timeout, cancellation_token=cancel, **options)
        try:
            while (found := await queue.get()) is not ended:
                yield found
        finally:
            cancel.cancel()

    async def serve(self, keyexpr: str, handler: Handler) -> Handle:
        def on(query):                                # on a Zenoh thread: answered from the loop
            request = Request(self._relative(query.key_expr),
                              query.payload.to_bytes() if query.payload is not None else None,
                              decode_attachment(query.attachment.to_bytes() if query.attachment is not None else None))
            self._on_loop(self._answering_task, query, keyexpr, request, handler)

        queryable = self.session.declare_queryable(self._key(keyexpr), on)
        token = self.session.liveliness().declare_token(self._key(f"served/{keyexpr}")) if concrete(keyexpr) else None

        async def close():
            if token is not None:
                token.undeclare()
            queryable.undeclare()
        return Handle(close)

    def _answering_task(self, query, served: str, request: Request, handler: Handler) -> None:
        task = asyncio.ensure_future(self._answer(query, served, request, handler))
        self._answering.add(task)
        task.add_done_callback(self._answering.discard)

    async def _answer(self, query, served: str, request: Request, handler: Handler) -> None:
        try:
            for key, payload in replies(await handler(request), served):
                query.reply(self._key(key), payload, encoding=JSON)
        except Exception as e:                       # noqa: BLE001 (the asker sees no answer from here)
            query.reply_err(f"{type(e).__name__}: {e}")
        finally:
            query.drop()

    async def providers(self, keyexpr: str) -> bool:
        def ask():
            return any(r.ok is not None for r in self.session.liveliness().get(self._key(f"served/{keyexpr}"), timeout=1.0))
        return await asyncio.to_thread(ask)

    def _answer_latest(self, query) -> None:
        wanted = self._relative(query.key_expr)[len(LATEST) + 1:]
        for key, payload in list(self._kept.items()):
            if intersects(key, wanted):
                query.reply(self._key(f"{LATEST}/{key}"), payload, encoding=JSON)

    async def latest(self, keyexpr: str) -> list[Sample]:
        """The router's storages first (they keep what a process that died published), then what the
        publishers that are there hold themselves."""
        found = {s.key: s for s in await self.query(keyexpr, None, 1.0)}
        for s in await self.query(f"{LATEST}/{keyexpr}", None, 1.0):
            key = s.key[len(LATEST) + 1:]
            found.setdefault(key, Sample(key, s.payload, timestamp=s.timestamp))
        return list(found.values())

    # Liveliness ---------------------------------------------------------------------------------------

    async def declare_alive(self, name: str) -> Handle:
        token = self.session.liveliness().declare_token(self._key(f"alive/{check_name(name)}"))

        async def close():
            token.undeclare()
        return Handle(close)

    async def alive_names(self, keyexpr: str = "**") -> list[str]:
        def ask():
            return sorted(self._relative(r.ok.key_expr)[len("alive/"):]
                          for r in self.session.liveliness().get(self._key(f"alive/{keyexpr}"), timeout=1.0)
                          if r.ok is not None)
        return await asyncio.to_thread(ask)

    async def watch_alive(self, keyexpr: str = "**") -> Subscription:
        # The subscription first: with history, the tokens alive already come while it is declared.
        handles: list = []

        async def close():
            for handle in handles:
                handle.undeclare()
        found = Subscription(close)

        def on(sample):
            kind = DELETE if sample.kind == zenoh.SampleKind.DELETE else PUT
            found.deliver_threadsafe(Sample(self._relative(sample.key_expr)[len("alive/"):], b"", kind))

        handles.append(self.session.liveliness().declare_subscriber(self._key(f"alive/{keyexpr}"), on, history=True))
        return found
