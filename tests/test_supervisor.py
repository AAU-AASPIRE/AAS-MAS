"""The supervisor and the agents' lifetimes (mas-framework.md, section 6), in this process and in
simulated time: a crashed agent restarted with its previous incarnation, given up after too many
crashes; an agent not ready tried again; an agent that went without stopping announced Down and Up; a
product agent restored from its journal, quarantining a step in question (D17); a batch admitting its
units up to the WIP limit."""
import asyncio
import json
from pathlib import Path
import sys

import pytest

from aaspire_mas import Agent, OneShot, Runtime, SimClock, run
from aaspire_mas.agent import NotReady
from aaspire_mas.protocols.events import DOWN, UP, Events
from aaspire_mas.supervisor import PERMANENT, TEMPORARY, Child, Supervisor
from aaspire_mas.trace import MemoryTracer


class Fragile(Agent):
    """Crashes ``crashes`` times (counted over its incarnations), then works."""

    def __init__(self, address, previous=None, crashes=1):
        super().__init__(address)
        self.count = (previous.count if previous else 0)
        self.crashes = crashes

    async def setup(self):
        agent = self

        class Work(OneShot):
            async def run(self):
                agent.count += 1
                if agent.count <= agent.crashes:
                    raise RuntimeError(f"crash {agent.count}")
        self.add_behaviour(Work())


def test_a_crashed_agent_is_restarted_with_what_it_had_and_the_runs_linked():
    async def main():
        async with Runtime(tracer=MemoryTracer()) as runtime:
            supervisor = Supervisor()
            await supervisor.start()
            first = await supervisor.supervise(Child("fragile", lambda previous: Fragile("fragile", previous, crashes=2)))
            await asyncio.sleep(1)
            child = supervisor.children["fragile"]
            return first, child.agent, child.agent.lifecycle, len(child.restarts), runtime.tracer
    first, now, lifecycle, restarts, tracer = run(main(), SimClock())
    assert now is not first and now.count == 3 and lifecycle == "ready" and restarts == 2
    restarted = tracer.where(agent="supervisor", kind="lifecycle", event="restarted")
    assert len(restarted) == 2 and restarted[0]["previous_run"] == first._chain.run      # the chains linked
    assert len(tracer.where(agent="supervisor", kind="decision", chosen="restart")) == 2


def test_an_agent_that_keeps_crashing_is_given_up_and_announced_down():
    async def main():
        async with Runtime(tracer=MemoryTracer()):
            supervisor = Supervisor()
            await supervisor.start()
            watcher = Agent("watcher")
            await watcher.start()
            downs = await Events(watcher).subscribe(DOWN)
            await supervisor.supervise(Child("broken", lambda previous: Fragile("broken", previous, crashes=100), intensity=2))
            event = await downs.get(30)
            return event, supervisor.children["broken"].gave_up
    event, gave_up = run(main(), SimClock())
    assert event.data["agent"] == "broken" and gave_up.startswith("crashed 3 times within 60 s")


def test_an_agent_not_ready_is_tried_again_until_it_is():
    class Waiting(Agent):
        tries = 0

        async def prepare(self):
            Waiting.tries += 1
            if Waiting.tries < 3:
                raise NotReady("its module does not answer yet")

    async def main():
        async with Runtime(tracer=MemoryTracer()) as runtime:
            supervisor = Supervisor()
            await supervisor.start()
            first = await supervisor.supervise(Child("waiting", lambda previous: Waiting("waiting"), backoff=1.0))
            await asyncio.sleep(10)
            return first, supervisor.children["waiting"].agent.lifecycle, runtime.tracer
    first, lifecycle, tracer = run(main(), SimClock())
    assert first is None and lifecycle == "ready" and Waiting.tries == 3
    assert len(tracer.where(agent="supervisor", event="child not ready")) == 2


def test_the_line_watch_tells_down_from_stopped():
    async def main():
        async with Runtime():
            supervisor = Supervisor(watch_line=True)
            await supervisor.start()
            stream = await Events(supervisor).subscribe(DOWN, UP)
            calm, gone = Agent("calm"), Agent("gone")
            for agent in (calm, gone):
                await agent.start()
            await calm.stop()                                     # stopped: not down
            await gone._token.close()                             # its process died: its token went, nothing said
            down = await stream.get(5)
            gone._token = await gone.runtime.transport.declare_alive("gone")    # it is back
            up = await stream.get(5)
            nothing = await stream.get(1)
            return down, up, nothing
    down, up, nothing = run(main(), SimClock())
    assert (down.kind, down.data["agent"], up.kind, up.data, nothing) == (DOWN, "gone", UP, {"agent": "gone"}, None)


# Product agents ---------------------------------------------------------------------------------------

pytest.importorskip("aas_model")
sys.path[:0] = [str(Path(__file__).resolve().parents[1])]
VIAL = json.loads((Path(__file__).resolve().parent / "fixtures" / "bop" / "Vial2mLAAS.json").read_text(encoding="utf-8"))


def test_a_product_agent_restored_from_its_journal_quarantines_a_step_in_question():
    from aaspire_mas.line.product import ProductAgent
    journal = [{"kind": "step", "agent": "vial-1", "unit": "urn:uuid:7", "event": "accepted", "node": "Filling"},
               {"kind": "step", "agent": "vial-1", "unit": "urn:uuid:7", "event": "done", "node": "Filling", "outputs": {}},
               {"kind": "step", "agent": "vial-1", "unit": "urn:uuid:7", "event": "accepted", "node": "CheckWeight"}]

    async def main():
        async with Runtime(tracer=MemoryTracer()) as runtime:
            agent = ProductAgent("vial-1", VIAL, journal=journal)
            await agent.start()
            await asyncio.wait_for(agent.finished.wait(), 10)
            return agent, runtime.tracer
    agent, tracer = run(main(), SimClock())
    assert agent.unit == "urn:uuid:7" and agent.walk.done == {"Filling"}
    assert [(d.step, d.outcome) for d in agent.history] == [("Filling", "done"), ("CheckWeight", "quarantine")]
    assert not agent.complete and tracer.where(kind="decision", what="quarantine")[0]["chosen"] == "CheckWeight"


def test_a_batch_admits_its_units_up_to_the_wip_limit():
    from aaspire_mas.line.batch import BatchAgent
    from aaspire_mas.line.product import ProductAgent
    from aaspire_mas.protocols.events import ADMITTED, BATCH_DONE

    async def main():
        async with Runtime(tracer=MemoryTracer()) as runtime:
            supervisor = Supervisor()
            await supervisor.start()
            names = [f"vial-{n}" for n in range(1, 4)]
            batch = BatchAgent("batch-1", VIAL, 3, supervisor, names, wip=1)
            stream = await Events(supervisor).subscribe(ADMITTED, BATCH_DONE)
            await batch.start()
            await asyncio.wait_for(batch.done.wait(), 600)         # nobody offers anything: each ends at once
            events = [await stream.get(1) for _ in range(4)]
            return batch, events, runtime.tracer
    batch, events, tracer = run(main(), SimClock())
    assert [u.address for u in batch.units] == ["vial-1", "vial-2", "vial-3"] and [u.context["batch"] for u in batch.units] == ["batch-1"] * 3
    assert [u.walk.count for u in batch.units] == [1, 2, 3]                # its number in the batch
    admissions = tracer.where(agent="batch-1", kind="decision", what="admission")
    assert [a["on_line"] for a in admissions] == [0, 0, 0]                  # one at a time: each after the one before
    assert [e.kind for e in events] == [ADMITTED, ADMITTED, ADMITTED, BATCH_DONE]


def test_the_back_off_doubles_while_a_child_is_not_ready():
    class Never(Agent):
        async def prepare(self):
            raise NotReady("never")

    async def main():
        async with Runtime(tracer=MemoryTracer()) as runtime:
            supervisor = Supervisor()
            await supervisor.start()
            started = supervisor.clock.monotonic()
            await supervisor.supervise(Child("never", lambda previous: Never("never"), backoff=1.0, max_backoff=8.0))
            await asyncio.sleep(40)
            times = [e["time"] for e in runtime.tracer.where(agent="supervisor", event="child not ready")]
            return [round(t - times[0]) for t in times]
    assert run(main(), SimClock())[:6] == [0, 1, 3, 7, 15, 23]                 # 1, 2, 4, 8, 8 s


def test_a_product_agent_that_crashes_mid_step_is_restarted_and_quarantines_its_unit(monkeypatch):
    """The Order crashes after a step was accepted (its result never came): its supervisor restarts it
    (transient), the new incarnation finds the step in question and sends the unit to quarantine."""
    from aaspire_mas.line import product as products
    from aaspire_mas.supervisor import TRANSIENT
    crashed = []

    async def crashing_attempt(self, name, required):
        agent = self.agent
        if not crashed:
            crashed.append(name)
            agent.current = name
            agent.trace("step", event="accepted", node=name, resource="FillingModuleAAS")
            raise RuntimeError("the agent's process faltered")
        raise AssertionError("not asked again: the unit is in quarantine")
    monkeypatch.setattr(products.Order, "attempt", crashing_attempt)

    async def main():
        async with Runtime(tracer=MemoryTracer()) as runtime:
            supervisor = Supervisor()
            await supervisor.start()
            first = await supervisor.supervise(Child("vial-1", lambda previous: products.ProductAgent(
                "vial-1", VIAL, previous=previous), restart=TRANSIENT))
            await asyncio.sleep(2)
            now = supervisor.children["vial-1"].agent
            await asyncio.wait_for(now.finished.wait(), 10)
            return first, now, runtime.tracer
    first, now, tracer = run(main(), SimClock())
    assert now is not first and now.unit == first.unit
    assert [(d.step, d.outcome) for d in now.history] == [("Filling", "quarantine")]
    assert tracer.where(agent="supervisor", kind="decision", chosen="restart")
