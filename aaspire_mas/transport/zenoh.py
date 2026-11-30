"""The Zenoh transport: agents across processes and computers (eclipse-zenoh, pinned: its Python API
changes between 1.x releases).

One session per process, shared by its agents. Peer to peer by default: one process listens
(``listen=["tcp/0.0.0.0:7447"]``), the others connect to it (``connect=["tcp/<host>:7447"]``); with a
router (``zenohd``) every process connects to the router instead. Multicast scouting is off unless
asked for, so that two lines or two test runs on one network do not find each other.

How the interface maps onto Zenoh (keys under ``aaspire/<line>/``):

- ``send``/``publish``: ``put`` (reliable, congestion control BLOCK: a message is not dropped);
- ``subscribe``: a subscriber; ``query``: ``get`` with target ALL and no consolidation, so every
  matching queryable answers, until each has finished or the timeout; ``serve``: a queryable whose
  handler runs on the agents' event loop (the query is answered from there, then finalized);
- liveliness: tokens under ``alive/<name>``, a liveliness subscriber with history for ``watch_alive``;
  a token goes when its session closes or its process dies (at once on one computer: the TCP
  connection is reset; across the network after the session's lease, 10 s by default);
- ``latest``: each process keeps what it published with ``keep`` and answers for it under
  ``@latest/<key>`` (a chunk starting with ``@`` is matched by no wildcard, so ``**`` queries do not
  reach it). A router's storage can replace this later (mas-framework.md 12.7).

Callbacks come on Zenoh's threads and are handed to the event loop; ``get`` runs in a thread.
"""
from __future__ import annotations

import asyncio
import json

import zenoh

from ..keyexpr import intersects
from . import DELETE, PUT, Handle, Handler, Sample, Subscription, Transport, check_name, replies

LATEST = "@latest"


class ZenohTransport(Transport):
    def __init__(self, line: str = "lab", listen: list[str] = (), connect: list[str] = (), mode: str = "peer",
                 multicast: bool = False, config: dict | None = None):
        super().__init__(line)
        self.listen, self.connect, self.mode, self.multicast = list(listen), list(connect), mode, multicast
        self.extra = config or {}
        self.session: zenoh.Session | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._kept: dict[str, bytes] = {}
        self._latest = None

    def config(self) -> zenoh.Config:
        conf = zenoh.Config()
        conf.insert_json5("mode", json.dumps(self.mode))
        conf.insert_json5("scouting/multicast/enabled", json.dumps(self.multicast))
        if self.listen:
            conf.insert_json5("listen/endpoints", json.dumps(self.listen))
        if self.connect:
            conf.insert_json5("connect/endpoints", json.dumps(self.connect))
        for path, value in self.extra.items():
            conf.insert_json5(path, json.dumps(value))
        return conf

    def _key(self, key: str) -> str:
        return f"{self.prefix}/{key}"

    def _relative(self, key) -> str:
        return str(key)[len(self.prefix) + 1:]

    async def open(self) -> None:
        self._loop = asyncio.get_running_loop()
        self.session = await asyncio.to_thread(zenoh.open, self.config())

    async def close(self) -> None:
        if self.session is not None:
            session, self.session = self.session, None
            try:
                await asyncio.to_thread(session.close)
            except zenoh.ZError:                     # a close that timed out: the session is gone anyway
                pass

    def _on_loop(self, call, *args) -> None:
        try:
            self._loop.call_soon_threadsafe(call, *args)
        except RuntimeError:                         # the loop has ended
            pass

    async def publish(self, key: str, payload: bytes, keep: bool = False) -> None:
        if keep:
            self._kept[key] = bytes(payload)
            if self._latest is None:
                self._latest = self.session.declare_queryable(self._key(f"{LATEST}/**"), self._answer_latest)
        self.session.put(self._key(key), bytes(payload), congestion_control=zenoh.CongestionControl.BLOCK)

    async def subscribe(self, keyexpr: str) -> Subscription:
        def on(sample):
            found.deliver_threadsafe(Sample(self._relative(sample.key_expr), sample.payload.to_bytes()))

        async def close():
            subscriber.undeclare()
        found = Subscription(close)
        subscriber = self.session.declare_subscriber(self._key(keyexpr), on)
        return found

    async def query(self, keyexpr: str, payload: bytes | None = None, timeout: float = 1.0) -> list[Sample]:
        return await asyncio.to_thread(self._get, self._key(keyexpr), payload, timeout)

    def _get(self, selector: str, payload: bytes | None, timeout: float) -> list[Sample]:
        options = {"payload": payload} if payload is not None else {}
        answers = self.session.get(selector, target=zenoh.QueryTarget.ALL, consolidation=zenoh.ConsolidationMode.NONE,
                                   timeout=timeout, **options)
        return [Sample(self._relative(r.ok.key_expr), r.ok.payload.to_bytes()) for r in answers if r.ok is not None]

    async def serve(self, keyexpr: str, handler: Handler) -> Handle:
        def on(query):                                # on a Zenoh thread: answered from the loop
            asked = query.payload.to_bytes() if query.payload is not None else None
            self._on_loop(lambda: asyncio.ensure_future(self._answer(query, keyexpr, asked, handler)))

        queryable = self.session.declare_queryable(self._key(keyexpr), on)

        async def close():
            queryable.undeclare()
        return Handle(close)

    async def _answer(self, query, served: str, asked: bytes | None, handler: Handler) -> None:
        try:
            for key, payload in replies(await handler(self._relative(query.key_expr), asked), served):
                query.reply(self._key(key), payload)
        except Exception as e:                       # noqa: BLE001 (the asker sees no answer from here)
            query.reply_err(f"{type(e).__name__}: {e}")
        finally:
            query.drop()

    def _answer_latest(self, query) -> None:
        wanted = self._relative(query.key_expr)[len(LATEST) + 1:]
        for key, payload in list(self._kept.items()):
            if intersects(key, wanted):
                query.reply(self._key(f"{LATEST}/{key}"), payload)

    async def declare_alive(self, name: str) -> Handle:
        token = self.session.liveliness().declare_token(self._key(f"alive/{check_name(name)}"))

        async def close():
            token.undeclare()
        return Handle(close)

    async def alive(self, name: str) -> bool:
        def ask():
            return any(r.ok is not None for r in self.session.liveliness().get(self._key(f"alive/{name}"), timeout=1.0))
        return await asyncio.to_thread(ask)

    async def watch_alive(self, keyexpr: str = "**") -> Subscription:
        def on(sample):
            kind = DELETE if sample.kind == zenoh.SampleKind.DELETE else PUT
            found.deliver_threadsafe(Sample(self._relative(sample.key_expr)[len("alive/"):], b"", kind))

        async def close():
            subscriber.undeclare()
        found = Subscription(close)
        subscriber = self.session.liveliness().declare_subscriber(self._key(f"alive/{keyexpr}"), on, history=True)
        return found

    async def latest(self, keyexpr: str) -> list[Sample]:
        found = await self.query(f"{LATEST}/{keyexpr}", None, 1.0)
        return [Sample(s.key[len(LATEST) + 1:], s.payload) for s in found]
