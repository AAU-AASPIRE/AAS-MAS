"""Tracing: what an agent sends and receives, what it decides, and its life, as entries of a journal
(mas-framework.md, section 7).

Every entry carries the ids that correlate it (7.2): the agent and its version, a sequence number per
agent, the time on the agent's clock, its kind (``sent``, ``received``, ``decision``, ``lifecycle``,
``conversation``, ``error``), the batch, unit and step it was about (the agent's context), the
conversation and message, and its **causation**: the message or decision that led to it, so the reason
for anything is a chain back to a decision and what it weighed. A message's entry holds the whole frame.

Each run of an agent (from its start to its stop; ``run``, an id of its own) forms a hash chain (7.3):
an entry holds the hash of the one before (``prev``) and its own (``hash``), so an entry removed or
changed shows (``verify``). A restarted agent begins a new run; the supervisor's entry links the two. The runtime hands every entry to
its ``Tracer``; the recorder agent that writes them to the journal comes later, the sinks here are
for tests and files.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable

GENESIS = "0" * 64


def canonical(entry: dict) -> bytes:
    return json.dumps(entry, sort_keys=True, separators=(",", ":"), default=str).encode()


def digest(entry: dict) -> str:
    """An entry's hash: of everything in it but its hash."""
    return hashlib.sha256(canonical({k: v for k, v in entry.items() if k != "hash"})).hexdigest()


class Chain:
    """One run of an agent: its id, its sequence and hash chain."""

    def __init__(self, run: str | None = None):
        import uuid
        self.run = run or str(uuid.uuid4())
        self.seq, self.last = 0, GENESIS

    def link(self, entry: dict) -> dict:
        """The entry as it travels (a JSON copy: nothing of live objects, keys as JSON has them),
        numbered and chained."""
        self.seq += 1
        entry = json.loads(canonical({**entry, "run": self.run, "seq": self.seq, "prev": self.last}))
        entry["hash"] = self.last = digest(entry)
        return entry


def verify(entries: Iterable[dict]) -> bool:
    """Whether each run's entries, in their order, form an unbroken chain from its first."""
    last: dict[tuple, str] = {}
    seq: dict[tuple, int] = {}
    for entry in entries:
        run = (entry["agent"], entry.get("run"))
        if entry["prev"] != last.get(run, GENESIS) or entry["seq"] != seq.get(run, 0) + 1:
            return False
        if entry["hash"] != digest(entry):
            return False
        last[run], seq[run] = entry["hash"], entry["seq"]
    return True


class Tracer:
    """Where entries go. This one keeps nothing."""

    def record(self, entry: dict) -> None:
        pass


class MemoryTracer(Tracer):
    """Entries in a list: for tests, and for asking what happened."""

    def __init__(self):
        self.entries: list[dict] = []

    def record(self, entry: dict) -> None:
        self.entries.append(entry)

    def where(self, **fields) -> list[dict]:
        """The entries whose fields have these values."""
        return [e for e in self.entries if all(e.get(k) == v for k, v in fields.items())]

    def causes(self, entry: dict) -> list[dict]:
        """``entry``'s causation chain within one agent: the entry, what led to it, what led to that, ..."""
        by_id = {}
        for e in self.entries:
            if e["agent"] == entry["agent"]:
                for key in ("message_id", "decision"):
                    if e.get(key) and (e["kind"] in ("received", "decision")):
                        by_id[e[key]] = e
        chain, seen = [entry], set()
        while (cause := chain[-1].get("causation")) and cause in by_id and cause not in seen:
            seen.add(cause)
            chain.append(by_id[cause])
        return chain


class JsonLinesTracer(Tracer):
    """Entries appended to a file, one JSON object a line."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("a", encoding="utf-8")

    def record(self, entry: dict) -> None:
        self._file.write(canonical(entry).decode() + "\n")
        self._file.flush()

    def close(self) -> None:
        self._file.close()
