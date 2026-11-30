"""The journal: agents' entries published from an outbox, the recorder checking each run's chain and
keeping every entry once, acknowledged entries leaving the outbox; entries the recorder missed come
again; a broken chain is recorded, not hidden; a unit's whole history is one query. In memory, and in
the lab stack's MongoDB when it runs on this computer (a database of the test's own, dropped after)."""
import asyncio
import json
import socket
import uuid

import pytest

from aaspire_mas import Agent, OnMessage, Match, Runtime, SimClock, run
from aaspire_mas.journal import JournalTracer, MemoryJournal, MongoJournal, Recorder
from aaspire_mas.message import I40Message, new_id
from aaspire_mas.trace import Chain, MemoryTracer, verify


def mongo_running() -> bool:
    try:
        socket.create_connection(("127.0.0.1", 27017), timeout=1).close()
        return True
    except OSError:
        return False


class Echo(Agent):
    async def setup(self):
        class Answer(OnMessage):
            matches = Match(type="ask")

            async def handle(self, message):
                await self.send(message.answer("answer"))
        self.add_behaviour(Answer())


async def exchange(runtime, unit: str, n: int = 3):
    """A unit agent asks an echo agent ``n`` times."""
    await Echo("echo").start()
    agent = Agent("unit-agent")
    agent.context.update(unit=unit)
    await agent.start()
    for _ in range(n):
        with agent.conversation(deadline=agent.clock.deadline(5), expect=["echo"]) as c:
            await c.send(I40Message("ask", agent.address, "echo", c.id))
            await c.receive()
    return agent


def scenario(store, late_recorder: bool = False, clock=SimClock):
    async def main():
        tracer = JournalTracer(resend=2.0, also=MemoryTracer())
        async with Runtime(tracer=tracer) as runtime:
            recorder = Recorder(store)
            if not late_recorder:
                await recorder.start()
            unit = f"urn:uuid:{uuid.uuid4()}"
            await exchange(runtime, unit)
            if late_recorder:                         # every entry so far was published to nobody
                missed = tracer.pending
                await recorder.start()
            else:
                missed = 0
            await runtime.clock.sleep(5)                # acknowledged, or resent and acknowledged
            pending = tracer.pending
            history = await store.unit(unit)
            everything = await store.entries()
            produced = list(tracer.also.entries)
        return missed, pending, history, everything, produced, recorder.counts
    return run(main(), clock() if clock else None)


def check(missed, pending, history, everything, produced, counts, late: bool):
    assert pending == 0                                                   # all acknowledged
    mine = [e for e in history if e["agent"] == "unit-agent"]
    assert [(e["kind"], e.get("event")) for e in mine][:5] == [("lifecycle", "starting"), ("lifecycle", "started"),
                                                                ("sent", None), ("received", None), ("conversation", "ended")]
    assert {e["agent"] for e in history} == {"unit-agent", "echo"}        # the echo's handling of the unit too
    kept = {(e["agent"], e["run"], e["seq"]) for e in everything}
    made = {(e["agent"], e["run"], e["seq"]) for e in produced if e["agent"] != "recorder"}
    assert made <= kept                                                   # every entry made so far, kept
    assert verify([e for e in everything if e["agent"] != "recorder"])
    if late:
        assert missed > 0 and counts.get("stored", 0) >= missed


def test_every_entry_reaches_the_journal_once_and_leaves_the_outbox():
    check(*scenario(MemoryJournal()), late=False)


def test_entries_the_recorder_missed_are_sent_again():
    check(*scenario(MemoryJournal(), late_recorder=True), late=True)


def test_a_gap_waits_and_a_broken_chain_is_recorded():
    async def main():
        store = MemoryJournal()
        chain = Chain("run-1")
        entries = [chain.link({"agent": "a", "kind": "lifecycle", "hlc": str(i)}) for i in range(4)]
        assert (await store.add(entries[0])).status == "stored"
        held = await store.add(entries[2])                                 # 2 before 1: held
        filled = await store.add(entries[1])
        duplicate = await store.add(entries[1])
        tampered = dict(entries[3], kind="decision")                        # changed after it was hashed
        broken = await store.add(tampered)
        return held, filled, duplicate, broken, await store.entries(agent="a"), await store.breaks()
    held, filled, duplicate, broken, kept, breaks = asyncio.run(main())
    assert (held.status, held.acked) == ("held", 1) and (filled.status, filled.acked) == ("stored", 3)
    assert duplicate.status == "duplicate" and broken.status == "broken"
    assert [e["seq"] for e in kept] == [1, 2, 3, 4] and kept[3]["kind"] == "decision"     # kept as it came
    assert breaks[0]["seq"] == 4 and "its hash is not its own" in breaks[0]["problems"]


@pytest.mark.skipif(not mongo_running(), reason="the lab stack's MongoDB on 127.0.0.1:27017 (deploy/aas.py up)")
def test_the_journal_in_mongodb():
    database = f"aaspire_test_{uuid.uuid4().hex[:8]}"
    try:
        check(*scenario(MongoJournal(database=database), clock=None), late=False)
    finally:
        from pymongo import MongoClient
        MongoClient("mongodb://localhost:27017").drop_database(database)


def test_the_recorder_as_the_supervisors_child_still_gets_every_agents_last_entries():
    """The recorder stops last: the supervisor and the runtime leave it until the outbox is flushed."""
    from aaspire_mas.supervisor import Child, Supervisor
    store = MemoryJournal()

    async def main():
        async with Runtime(tracer=JournalTracer(resend=2.0)):
            supervisor = Supervisor()
            await supervisor.start()
            await supervisor.supervise(Child("recorder", lambda previous: Recorder(store)))
            await supervisor.supervise(Child("echo", lambda previous: Echo("echo")))
            await asyncio.sleep(1)
    run(main(), SimClock())
    stopped = {e["agent"] for e in asyncio.run(store.entries(kind="lifecycle", event="stopped"))}
    assert {"echo", "supervisor"} <= stopped


def test_an_outbox_that_overflowed_leaves_a_gap_the_recorder_passes_and_records():
    async def main():
        store = MemoryJournal()
        chain = Chain("run-1")
        entries = [chain.link({"agent": "a", "kind": "lifecycle", "hlc": str(i)}) for i in range(6)]
        await store.add(entries[0])
        for entry in entries[3:]:                                          # 2 and 3 dropped by the outbox
            await store.add(entry)
        early = await store.skip_gaps(now=10.0, after=30.0)               # first seen at 10: not yet
        later = await store.skip_gaps(now=45.0, after=30.0)
        return early, later, await store.entries(agent="a"), await store.breaks()
    early, later, kept, breaks = asyncio.run(main())
    assert early == [] and later == [("a", "run-1", 6)]
    assert [e["seq"] for e in kept] == [1, 4, 5, 6]
    assert breaks == [{"agent": "a", "run": "run-1", "seq": 4, "problems": ["entries 2 to 3 never came: lost"]}]
