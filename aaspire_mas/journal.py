"""The journal (mas-framework.md, 7.3): every agent's trace, append-only and hash-chained, kept in
MongoDB by the recorder (12.9, decided 30 Nov).

- **The agents' side** (``JournalTracer``, the runtime's tracer; its outbox bounded by ``limit``, the
  oldest given up and counted when nobody records): each entry is published on
  ``trace/<agent>`` (priority TRACE, below every message) and kept in the process's **outbox** until the
  recorder acknowledges it on ``trace-ack/<agent>``; what is not acknowledged within ``resend`` seconds
  is published again (the recorder keeps each entry once), so nothing is lost while the recorder is
  away or a publication is. Leaving the runtime waits up to ``flush`` seconds for the outbox to empty.
- **The recorder** (``Recorder``, an agent that decides nothing): takes every entry, checks each run's
  chain (an entry follows the one before it: its ``seq`` and ``prev``), stores it, and acknowledges the
  highest sequence number of the run it holds without a gap. An entry after a gap waits until the gap is
  filled (resent); one whose ``prev`` is not the hash before it, or whose hash is not its own, is stored
  as it came, and the break recorded beside it (``journal_integrity``): the record shows a tampered or
  broken chain, it does not hide it. Nothing is ever updated or deleted.
- **The store** (``JournalStore``): ``MemoryJournal`` for tests, ``MongoJournal`` for the line (database
  ``aaspire``, collection ``journal``, each entry's ``_id`` its agent, run and sequence number; indexed
  by unit, batch, conversation and time). ``unit(uuid)`` is a unit's whole history in one query.
"""
from __future__ import annotations

import asyncio
from collections import OrderedDict, deque
from dataclasses import dataclass
import json
from typing import Any

from .agent import Agent
from .trace import GENESIS, Tracer, canonical, digest
from .transport import TRACE

TRACE_KEY, ACK_KEY = "trace", "trace-ack"


# The agents' side --------------------------------------------------------------------------------------

class JournalTracer(Tracer):
    """Publishes every entry and keeps it until the recorder has it (see the module's description).
    ``also``: another tracer every entry goes to as well (a MemoryTracer, a file)."""

    def __init__(self, resend: float = 5.0, flush: float = 3.0, also: Tracer | None = None, limit: int = 100_000):
        self.resend, self.flush, self.also, self.limit = resend, flush, also, limit
        self.dropped = 0                                     # entries given up: the outbox was full (no recorder)
        self.outbox: dict[tuple[str, str], OrderedDict[int, dict]] = {}     # by (agent, run): seq -> entry
        self._recorded: deque[tuple[tuple[str, str], int]] = deque()       # (run, seq) in the order recorded
        self.sent: dict[tuple[str, str, int], float] = {}                   # when each was published last
        self._queue: asyncio.Queue | None = None
        self._tasks: list[asyncio.Task] = []
        self.runtime = None

    @property
    def pending(self) -> int:
        return sum(len(entries) for entries in self.outbox.values())

    def record(self, entry: dict) -> None:
        if self.also is not None:
            self.also.record(entry)
        run = (entry["agent"], entry["run"])
        self.outbox.setdefault(run, OrderedDict())[entry["seq"]] = entry
        self._recorded.append((run, entry["seq"]))
        while self.pending > self.limit and self._recorded:  # nobody records: the oldest go, counted (the
            old_run, old_seq = self._recorded.popleft()      # recorder records the gap after a while)
            if self.outbox.get(old_run, {}).pop(old_seq, None) is not None:
                self.dropped += 1
        if self._queue is not None:
            self._queue.put_nowait(entry)

    async def attach(self, runtime) -> None:
        self.runtime = runtime
        self._queue = asyncio.Queue()
        for entries in self.outbox.values():                 # recorded before the runtime was open
            for entry in entries.values():
                self._queue.put_nowait(entry)
        acks = await runtime.transport.subscribe(f"{ACK_KEY}/*")
        loop = asyncio.get_running_loop()
        self._tasks = [loop.create_task(self._publish()), loop.create_task(self._acknowledged(acks)),
                       loop.create_task(self._resend())]

    async def detach(self) -> None:
        clock = self.runtime.clock
        end = clock.monotonic() + self.flush
        while self.pending and clock.monotonic() < end:
            await clock.sleep(0.05)
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks, self._queue = [], None

    async def _publish(self) -> None:
        transport, clock = self.runtime.transport, self.runtime.clock
        while True:
            entry = await self._queue.get()
            if entry["seq"] not in self.outbox.get((entry["agent"], entry["run"]), {}):
                continue                                     # acknowledged meanwhile
            self.sent[(entry["agent"], entry["run"], entry["seq"])] = clock.monotonic()
            await transport.publish(f"{TRACE_KEY}/{entry['agent']}", canonical(entry), priority=TRACE)

    async def _acknowledged(self, acks) -> None:
        async for sample in acks:
            try:
                ack = json.loads(sample.payload)
                entries = self.outbox.get((ack["agent"], ack["run"]))
            except (ValueError, KeyError, TypeError):
                continue
            while entries and next(iter(entries)) <= int(ack["seq"]):
                seq, _ = entries.popitem(last=False)
                self.sent.pop((ack["agent"], ack["run"], seq), None)

    async def _resend(self) -> None:
        clock = self.runtime.clock
        while True:
            await clock.sleep(self.resend / 2)
            now = clock.monotonic()
            for (agent, run), entries in list(self.outbox.items()):
                for seq, entry in list(entries.items()):
                    if now - self.sent.get((agent, run, seq), now) >= self.resend:
                        self.sent[(agent, run, seq)] = now
                        self._queue.put_nowait(entry)


# The store ---------------------------------------------------------------------------------------------

@dataclass
class Stored:
    status: str                  # stored, duplicate, held (after a gap), broken (stored, the break recorded)
    acked: int                   # the highest sequence number of the run held without a gap


class JournalStore:
    """Keeps entries once, checks each run's chain, holds entries after a gap (see the module's
    description); ``skip_gaps`` passes a gap that stayed open (the entries are lost: an outbox that
    overflowed, a process that died), recording it. Subclasses keep the entries."""

    def __init__(self):
        self._last: dict[tuple[str, str], tuple[int, str]] = {}      # (agent, run) -> (seq, hash) held
        self._waiting: dict[tuple[str, str], dict[int, dict]] = {}   # after a gap, by seq
        self._gap_since: dict[tuple[str, str], float] = {}           # when a run's gap was first seen

    async def add(self, entry: dict) -> Stored:
        run = (entry["agent"], entry["run"])
        if run not in self._last:
            self._last[run] = await self._tail(*run)
        seq, last = self._last[run]
        if entry["seq"] <= seq:
            return Stored("duplicate", seq)
        if entry["seq"] > seq + 1:
            self._waiting.setdefault(run, {})[entry["seq"]] = entry
            return Stored("held", seq)
        return await self._keep_and_drain(run, entry)

    async def _keep_and_drain(self, run: tuple[str, str], entry: dict) -> Stored:
        status = await self._keep(run, entry)
        waiting = self._waiting.get(run, {})
        while self._last[run][0] + 1 in waiting:                     # the gap filled: what waited follows
            following = await self._keep(run, waiting.pop(self._last[run][0] + 1))
            status = "broken" if "broken" in (status, following) else status
        if not waiting:
            self._waiting.pop(run, None)
            self._gap_since.pop(run, None)
        return Stored(status, self._last[run][0])

    async def skip_gaps(self, now: float, after: float) -> list[tuple[str, str, int]]:
        """Pass every gap open for ``after`` seconds: the missing entries recorded as lost, the chain
        taken up again from the entry after them. What was acknowledged since, per run."""
        acked = []
        for run, waiting in list(self._waiting.items()):
            if not waiting:
                continue
            since = self._gap_since.setdefault(run, now)
            if now - since < after:
                continue
            first = min(waiting)
            seq, _ = self._last[run]
            await self._integrity({"agent": run[0], "run": run[1], "seq": first,
                                   "problems": [f"entries {seq + 1} to {first - 1} never came: lost"]})
            self._last[run] = (first - 1, waiting[first].get("prev", ""))
            self._gap_since.pop(run, None)
            stored = await self._keep_and_drain(run, waiting.pop(first))
            acked.append((run[0], run[1], stored.acked))
        return acked

    async def _keep(self, run: tuple[str, str], entry: dict) -> str:
        seq, last = self._last[run]
        problems = []
        if entry.get("prev") != last:
            problems.append(f"prev {entry.get('prev')} is not the hash before it ({last})")
        if entry.get("hash") != digest(entry):
            problems.append("its hash is not its own")
        await self._insert(entry)
        if problems:
            await self._integrity({"agent": run[0], "run": run[1], "seq": entry["seq"], "problems": problems})
        self._last[run] = (entry["seq"], entry.get("hash", ""))
        return "broken" if problems else "stored"

    # What a store keeps, and how it is asked.
    async def open(self) -> None:
        pass

    async def close(self) -> None:
        pass

    async def _tail(self, agent: str, run: str) -> tuple[int, str]:     # pragma: no cover
        raise NotImplementedError

    async def _insert(self, entry: dict) -> None:                       # pragma: no cover
        raise NotImplementedError

    async def _integrity(self, record: dict) -> None:                   # pragma: no cover
        raise NotImplementedError

    async def entries(self, **match) -> list[dict]:                    # pragma: no cover
        """The entries whose fields have these values, in the order of their HLC timestamps."""
        raise NotImplementedError

    async def breaks(self) -> list[dict]:                                # pragma: no cover
        raise NotImplementedError

    async def unit(self, unit: str) -> list[dict]:
        """A unit's whole history: every agent's entries about it."""
        return await self.entries(unit=unit)


def _order(entry: dict):
    return entry.get("hlc") or "", entry["agent"], entry.get("run") or "", entry["seq"]


class MemoryJournal(JournalStore):
    def __init__(self):
        super().__init__()
        self.kept: dict[str, dict] = {}
        self.integrity: list[dict] = []

    async def _tail(self, agent: str, run: str) -> tuple[int, str]:
        mine = [e for e in self.kept.values() if e["agent"] == agent and e["run"] == run]
        last = max(mine, key=lambda e: e["seq"], default=None)
        return (last["seq"], last["hash"]) if last else (0, GENESIS)

    async def _insert(self, entry: dict) -> None:
        self.kept.setdefault(f"{entry['agent']}/{entry['run']}/{entry['seq']}", entry)

    async def _integrity(self, record: dict) -> None:
        self.integrity.append(record)

    async def entries(self, **match) -> list[dict]:
        return sorted((e for e in self.kept.values() if all(e.get(k) == v for k, v in match.items())), key=_order)

    async def breaks(self) -> list[dict]:
        return list(self.integrity)


class MongoJournal(JournalStore):
    """The journal in MongoDB (``url``, e.g. ``mongodb://localhost:27017``)."""

    def __init__(self, url: str = "mongodb://localhost:27017", database: str = "aaspire", collection: str = "journal"):
        super().__init__()
        self.url, self.database, self.collection = url, database, collection
        self.client = self.db = None

    async def open(self) -> None:
        from pymongo import ASCENDING, AsyncMongoClient
        self.client = AsyncMongoClient(self.url, serverSelectionTimeoutMS=5000)
        self.db = self.client[self.database]
        journal = self.db[self.collection]
        await journal.create_index([("agent", ASCENDING), ("run", ASCENDING), ("seq", ASCENDING)], unique=True)
        for field in ("unit", "batch", "conversation", "hlc", "kind"):
            await journal.create_index([(field, ASCENDING)])

    async def close(self) -> None:
        if self.client is not None:
            await self.client.close()

    async def _tail(self, agent: str, run: str) -> tuple[int, str]:
        last = await self.db[self.collection].find_one({"agent": agent, "run": run}, sort=[("seq", -1)])
        return (last["seq"], last["hash"]) if last else (0, GENESIS)

    async def _insert(self, entry: dict) -> None:
        from pymongo.errors import DuplicateKeyError
        try:
            await self.db[self.collection].insert_one({"_id": f"{entry['agent']}/{entry['run']}/{entry['seq']}",
                                                       **json.loads(canonical(entry))})
        except DuplicateKeyError:
            pass

    async def _integrity(self, record: dict) -> None:
        await self.db[f"{self.collection}_integrity"].insert_one(dict(record))

    async def entries(self, **match) -> list[dict]:
        found = [{k: v for k, v in e.items() if k != "_id"} async for e in self.db[self.collection].find(match)]
        return sorted(found, key=_order)

    async def breaks(self) -> list[dict]:
        return [{k: v for k, v in e.items() if k != "_id"} async for e in self.db[f"{self.collection}_integrity"].find()]


# The recorder ------------------------------------------------------------------------------------------

class Recorder(Agent):
    """Writes every agent's trace to the journal and acknowledges it; decides nothing. It stops last
    (``last``), so the other agents' last entries reach the journal first."""

    last = True
    kind = "recorder"

    def __init__(self, store: JournalStore, address: str = "recorder", gap_seconds: float = 30.0, runtime=None):
        super().__init__(address, runtime)
        self.store, self.gap_seconds = store, gap_seconds
        self.counts: dict[str, int] = {}

    async def prepare(self) -> None:
        """Its start-up procedure: the journal's store open (MongoDB reached, its indexes made)."""
        from .agent import NotReady
        try:
            await self.store.open()
        except Exception as e:                           # noqa: BLE001 (the store's own errors: not ready)
            await self.store.close()                     # its client given up, not left behind
            raise NotReady(f"the journal's store: {type(e).__name__}: {e}") from e

    async def setup(self) -> None:
        self._entries = await self.subscribe(f"{TRACE_KEY}/*")
        self.spawn(self._record(), "record")
        self.spawn(self._gaps(), "gaps")

    async def _ack(self, agent: str, run: str, seq: int) -> None:
        await self.runtime.transport.publish(f"{ACK_KEY}/{agent}", json.dumps(
            {"agent": agent, "run": run, "seq": seq}).encode(), priority=TRACE)

    async def _gaps(self) -> None:
        """Every ``gap_seconds``: gaps open that long are passed (the entries are lost), and acknowledged."""
        while True:
            await self.clock.sleep(self.gap_seconds / 2)
            for agent, run, seq in await self.store.skip_gaps(self.clock.monotonic(), self.gap_seconds):
                await self._ack(agent, run, seq)

    async def _record(self) -> None:
        async for sample in self._entries:
            try:
                entry: dict[str, Any] = json.loads(sample.payload)
                entry["agent"], entry["run"], entry["seq"]
            except (ValueError, KeyError, TypeError) as e:
                self.trace("error", where="record", error=f"not a journal entry: {e}")
                continue
            try:
                stored = await self.store.add(entry)
            except Exception as e:                       # noqa: BLE001 (the store failed: restarted, entries resent)
                self._crash(f"the journal's store: {type(e).__name__}: {e}")
                return
            self.counts[stored.status] = self.counts.get(stored.status, 0) + 1
            if stored.status == "broken":
                self.trace("error", where="record", error=f"{entry['agent']}'s chain is broken at {entry['seq']}")
            await self._ack(entry["agent"], entry["run"], stored.acked)

    async def stop(self) -> None:
        await super().stop()                             # its subscription closed with the agent
        await self.store.close()
