"""The framework on the baby line (stations with named skills, recipes, no AAS and no matching), in
this process and in simulated time, and over Zenoh: the start-up in order, units through the line
over quotes, bookings and the binding call, a described skill created only when a proposal that
needs it is accepted, a failed step planned again elsewhere, priority (a unit gives way to one above
it, at booking and at renewal), people's orders (journaled, refused without who and why), and a
unit restarted in the middle of a step sent to quarantine."""
import asyncio
import json

import pytest

from aaspire_mas import Runtime, SimClock, run
from aaspire_mas import baby
from aaspire_mas.baby import RecipeProduct, Settings, Skill, Step
from aaspire_mas.governance import PAUSE, QUARANTINE, RESUME, TAKE_OUT, order
from aaspire_mas.journal import JournalTracer, MemoryJournal
from aaspire_mas.protocols.events import RECONFIGURED, STEP_FAILED
from aaspire_mas.supervisor import TRANSIENT, Child
from aaspire_mas.trace import MemoryTracer


def runs_overlap(runs) -> bool:
    ordered = sorted(runs, key=lambda r: r.start)
    return any(a.end > b.start + 1e-9 for a, b in zip(ordered, ordered[1:]))


def test_the_line_starts_in_order_and_each_agent_describes_its_interface():
    async def main():
        async with Runtime(tracer=MemoryTracer()) as runtime:
            await baby.start(resources=baby.stations(), journal=MemoryJournal())
            interfaces = {json.loads(s.payload)["name"]: json.loads(s.payload)
                          for s in await runtime.transport.latest("agent/*/interface")}
            started = [e["agent"] for e in runtime.tracer.entries if e["kind"] == "lifecycle" and e.get("event") == "started"]
            return interfaces, started
    interfaces, started = run(main(), SimClock())
    assert started[:2] == ["supervisor", "recorder"] and set(started[2:]) == set(baby.STATIONS)
    inspector = interfaces["inspector"]
    assert inspector["state"] == "ready" and inspector["kind"] == "resource"
    assert {"cap/Inspect/inspector", "cap/Weigh/inspector", "control/inspector", "resource/inspector/bookings"} <= set(inspector["serves"])
    assert {s["name"]: s["built"] for s in inspector["skills"]} == {"Inspect": True, "Weigh": False}
    assert "take out" in inspector["controls"] and inspector["paused"] is False
    assert set(interfaces["supervisor"]["children"]) == {"recorder", *baby.STATIONS}


def test_units_go_through_the_line_over_quotes_bookings_and_the_binding_call():
    async def main():
        journal = MemoryJournal()
        async with Runtime(tracer=JournalTracer(also=MemoryTracer())) as runtime:
            line = await baby.start(resources=baby.stations(), journal=journal)
            batch = await baby.order(line, 6, wip=3)
            await batch.done.wait()
            made = [e for e in runtime.tracer.also.entries if e["agent"] != "recorder"]   # the recorder journals not itself
            for _ in range(50):
                if not runtime.tracer.pending:
                    break
                await asyncio.sleep(0.1)
            return line, batch, made, await journal.entries(), await journal.breaks()
    line, batch, made, entries, breaks = run(main(), SimClock())
    assert all(u.complete for u in batch.units)
    for unit in batch.units:                                   # each unit's steps in the recipe's order
        at = {d.step: d for d in unit.history if d.outcome == "done"}
        assert at["cap"].start >= at["fill"].end and at["label"].start >= max(at["inspect"].end, at["weigh"].end)
    for resource in line.resources.values():                   # a station runs one step at a time
        assert not runs_overlap(resource.runs)
    assert line.resources["filler-2"].runs and line.resources["capper-2"].runs      # the second ones used
    journaled = {(e["agent"], e["run"], e["seq"]) for e in entries}
    assert not breaks and all((e["agent"], e["run"], e["seq"]) in journaled for e in made)   # every entry, every chain whole
    unit = batch.units[0].unit
    kinds = {e["kind"] for e in entries if e.get("unit") == unit}
    assert {"decision", "sent", "received", "step", "event"} <= kinds
    booked = [e for e in entries if e.get("unit") == unit and e["kind"] == "sent" and e["message"]["frame"]["type"] == "book"]
    assert booked and any(e.get("what") == "next step" for e in entries if e.get("unit") == unit)


def test_a_described_skill_is_created_only_when_a_proposal_that_needs_it_is_accepted():
    """The scale weighs in 6 s, the inspector after a reconfiguration in 5 + 1.5 s: one unit prefers the
    scale; six queue there, and the reconfiguration is worth it (whichever units rank above)."""
    async def main(units):
        async with Runtime(tracer=MemoryTracer()) as runtime:
            line = await baby.start(resources={**baby.stations(), "scale": [Skill("Weigh", 6.0)]})
            seen = await line.supervisor.events.subscribe(RECONFIGURED)
            batch = await baby.order(line, units, wip=3)
            await batch.done.wait()
            reconfigured = await seen.get(0.1)
            await seen.close()
            return line, batch, runtime.tracer, reconfigured
    line, batch, tracer, reconfigured = run(main(1), SimClock())
    quoted = [e for e in tracer.entries if e["agent"] == "inspector" and e["kind"] == "sent"
              and any(c.get("value") == "AfterReconfiguration" for el in e["message"]["interactionElements"]
                      for c in el.get("value") or [] if isinstance(c, dict))]
    assert quoted and reconfigured is None                     # quoted, never chosen: nothing created
    assert not tracer.where(agent="inspector", kind="decision") and not line.resources["inspector"].skills["Weigh"].built
    line, batch, tracer, reconfigured = run(main(6), SimClock())
    decisions = tracer.where(agent="inspector", kind="decision", chosen="Weigh")
    assert len(decisions) == 1 and reconfigured is not None and reconfigured.source == "inspector"
    assert line.resources["inspector"].skills["Weigh"].built
    after = [r for r in line.resources["inspector"].runs if r.skill == "Weigh"]
    assert after[0].reconfigured and not any(r.reconfigured for r in after[1:])
    assert any(d.reconfigured for u in batch.units for d in u.history)


def test_a_failed_step_is_announced_and_planned_again_without_that_station():
    async def main():
        async with Runtime(tracer=MemoryTracer()):
            line = await baby.start(resources=baby.stations(faults={"capper-1": 1}))
            seen = await line.supervisor.events.subscribe(STEP_FAILED)
            batch = await baby.order(line, 1)
            await batch.done.wait()
            return batch.units[0], await seen.get(0.1)
    unit, failed = run(main(), SimClock())
    caps = [(d.resource, d.outcome) for d in unit.history if d.step == "cap"]
    assert caps == [("capper-1", "failed"), ("capper-2", "done")] and unit.complete
    assert failed.source == "capper-1" and failed.data["step"] == "cap"


def test_a_unit_gives_way_to_one_above_it_when_it_books_and_when_it_renews():
    """Prioritized planning (5.5, 5.6): a unit due soon ranks above one with no due time. The filler
    busy, "first" books its next free slot, then "urgent" books over it (not due yet): "first" finds it
    when it confirms its booking just before its step, and gives way. Later "high" books over the
    tentative label slot of "low", which finds it at its next renewal and plans again."""
    async def main():
        stations = {"filler": [Skill("Fill", 10.0)], "slow": [Skill("Prep", 8.0)], "labeller": [Skill("Label", 4.0)]}
        async with Runtime(tracer=MemoryTracer()) as runtime:
            await baby.start(resources=stations)
            now = runtime.clock.now()
            blocker = RecipeProduct("blocker", [Step("fill", "Fill", 10.0)], Settings())
            await blocker.start()
            await asyncio.sleep(1)
            first = RecipeProduct("first", [Step("fill", "Fill", 10.0)], Settings())
            await first.start()
            await asyncio.sleep(1)
            urgent = RecipeProduct("urgent", [Step("fill", "Fill", 10.0)], Settings(due=now + 30))
            await urgent.start()
            await asyncio.gather(blocker.finished.wait(), first.finished.wait(), urgent.finished.wait())
            filled = {u.address: u.history[0].start - now for u in (blocker, first, urgent)}
            # The label slot: "low" books it tentatively; "high" (due soon) later books over it.
            now = runtime.clock.now()
            low = RecipeProduct("low", [Step("fill", "Fill", 10.0), Step("label", "Label", 4.0, ("fill",))], Settings())
            await low.start()
            await asyncio.sleep(1)
            high = RecipeProduct("high", [Step("prep", "Prep", 8.0), Step("label", "Label", 4.0, ("prep",))],
                                 Settings(due=now + 20))
            await high.start()
            await asyncio.gather(low.finished.wait(), high.finished.wait())
            labelled = {u.address: next(d.start for d in u.history if d.step == "label") - now for u in (low, high)}
            return filled, labelled, runtime.tracer
    filled, labelled, tracer = run(main(), SimClock())
    assert filled == {"blocker": 0.0, "urgent": 10.0, "first": 20.0}
    assert tracer.where(agent="first", kind="decision", chosen="give way")
    assert labelled == {"high": 9.0, "low": 13.0}
    again = [e for e in tracer.where(agent="low", kind="plan", event="again") if "(above)" in e["why"]]
    assert again and "high" in again[0]["why"]


def test_orders_are_journaled_and_a_station_taken_out_is_not_used():
    async def main():
        async with Runtime(tracer=MemoryTracer()) as runtime:
            line = await baby.start(resources=baby.stations())
            transport = runtime.transport
            answers = [await order(transport, "filler-1", TAKE_OUT, "operator", "cleaning"),
                       await order(transport, "filler-1", TAKE_OUT, "operator", ""),
                       await order(transport, "filler-1", "explode", "operator", "why not"),
                       await order(transport, "nobody", PAUSE, "operator", "test", seconds=0.5)]
            batch = await baby.order(line, 2, wip=2)
            await batch.done.wait()
            return answers, line, batch, runtime.tracer
    answers, line, batch, tracer = run(main(), SimClock())
    assert answers[0]["accepted"] and not line.resources["filler-1"].available
    assert not answers[1]["accepted"] and "why" in answers[1]["why"]
    assert not answers[2]["accepted"] and "explode" in answers[2]["why"]
    assert not answers[3]["accepted"]
    assert not line.resources["filler-1"].runs and len(line.resources["filler-2"].runs) == 2
    assert all(u.complete for u in batch.units)
    journaled = tracer.where(agent="filler-1", kind="control")
    assert [(e["action"], e["by"], e["accepted"]) for e in journaled] == [
        ("take out", "operator", True), ("take out", "operator", False), ("explode", "operator", False)]


def test_a_paused_unit_starts_no_step_and_a_quarantined_one_gives_its_bookings_back():
    async def main():
        async with Runtime(tracer=MemoryTracer()) as runtime:
            line = await baby.start(resources=baby.stations())
            batch = await baby.order(line, 2, wip=2)
            await asyncio.sleep(0.5)
            transport, clock = runtime.transport, runtime.clock
            assert (await order(transport, "vial-1", PAUSE, "operator", "a look at it"))["accepted"]
            assert (await order(transport, "vial-2", QUARANTINE, "quality", "a suspect seal"))["accepted"]
            paused_at = clock.now()
            await asyncio.sleep(30)
            steps_while_paused = [d for d in batch.units[0].history if d.start > paused_at + 0.1]
            assert (await order(transport, "vial-1", RESUME, "operator", "fine"))["accepted"]
            await batch.done.wait()
            live = {name: [b for b in r.bookings.live(clock.now())] for name, r in line.resources.items()}
            return batch, steps_while_paused, live
    batch, steps_while_paused, live = run(main(), SimClock())
    first, second = batch.units
    assert not steps_while_paused and first.complete
    assert not second.complete and second.history[-1].outcome == "quarantine"
    assert not any(live.values())                               # every booking given back


def test_a_unit_restarted_in_the_middle_of_a_step_goes_to_quarantine():
    class Crashing(RecipeProduct):
        async def step(self, slot):
            if self.previous_runs == 0:
                self.current = slot.task.id                     # accepted, then the agent dies
                raise RuntimeError("the agent's process died")
            return await super().step(slot)

    async def main():
        async with Runtime(tracer=MemoryTracer()) as runtime:
            line = await baby.start(resources=baby.stations())

            def make(previous):
                agent = Crashing("vial-1", baby.VIAL, previous=previous)
                agent.previous_runs = 0 if previous is None else previous.previous_runs + 1
                return agent
            first = await line.supervisor.supervise(Child("vial-1", make, TRANSIENT))
            for _ in range(100):
                current = line.supervisor.children["vial-1"].agent
                if current is not first and current.finished.is_set():
                    break
                await asyncio.sleep(0.1)
            live = [b for r in line.resources.values() for b in r.bookings.live(runtime.clock.now())]
            return first, current, live, runtime.tracer
    first, again, live, tracer = run(main(), SimClock())
    assert again is not first and again.unit == first.unit
    assert again.history[-1].outcome == "quarantine" and again.history[-1].step == "fill"
    assert tracer.where(agent="vial-1", kind="decision", chosen="fill", what="quarantine")
    assert not live


def free_port():
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_the_line_over_zenoh_stations_in_one_runtime_units_in_another():
    """As two processes would: the stations and the line's supervisor on one Zenoh session, the batch and
    its units on another, the units finding the stations by capability key, in wall time."""
    pytest.importorskip("zenoh")
    from aaspire_mas.transport.zenoh import ZenohTransport

    async def main():
        endpoint = f"tcp/127.0.0.1:{free_port()}"
        scale = 0.05
        async with Runtime(ZenohTransport("baby-test", listen=[endpoint]), tracer=MemoryTracer()) as stations:
            line = await baby.start("supervisor-stations", baby.stations(scale), module_seconds=0.01)
            async with Runtime(ZenohTransport("baby-test", connect=[endpoint]), tracer=MemoryTracer()) as units:
                await asyncio.sleep(0.5)
                orders = await baby.start("supervisor-units", watch_line=False)
                settings = Settings(renew_seconds=0.25, answer_seconds=0.5, again_seconds=0.05, late_seconds=0.2)
                batch = await baby.order(orders, 3, wip=3, steps=baby.recipe(scale), settings=settings)
                await asyncio.wait_for(batch.done.wait(), 60)
                return batch, line, stations.tracer, units.tracer
    batch, line, station_trace, unit_trace = asyncio.run(main())
    assert all(u.complete for u in batch.units)
    assert sum(len(r.runs) for r in line.resources.values()) == 15
    for resource in line.resources.values():
        assert not runs_overlap(resource.runs)
    unit = batch.units[0].unit                                  # one unit's trace across both processes
    assert station_trace.where(unit=unit, kind="received") and unit_trace.where(unit=unit, kind="decision")


def test_a_held_up_unit_switches_station_once_per_step_never_back():
    """The user, 3 Dec: live, a unit switched filler three times in 9 s. Held up, it takes another station
    that finishes the step 5 % of the time left sooner, once; held up there too, it waits, even when the
    quotes now favour the one it left."""
    from types import SimpleNamespace as NS

    finish = {"filler-2": 30.0, "filler-1": 20.0}                 # first: filler-1 the sooner
    given = []

    class Planner:
        async def quotes(self, task, now, priority):
            return [NS(agent=a, doable=True) for a in finish]

        def option(self, task, q, now, at, seconds=None):
            return NS(finish=finish[q.agent] + (seconds or 0.0), quote=q, summary=lambda now: q.agent)

        async def give_back(self, step):
            given.append(step)

    unit = NS(clock=NS(now=lambda: 0.0), planner=Planner(), priority=(0,), at=None, held_up=True, held_times={},
              settings=Settings(), switched=set(), _choosing=asyncio.Lock(), decide=lambda *a, **k: None)
    unit.carrying = NS(task=NS(id="fill"), agent="filler-2")
    asyncio.run(RecipeProduct.choose_again(unit, "held up"))
    assert given == ["to:fill"] and unit.switched == {"fill"}
    unit.carrying = NS(task=NS(id="fill"), agent="filler-1")        # its new leg, held up again
    finish.update({"filler-2": 10.0})                               # and now the one it left the sooner
    asyncio.run(RecipeProduct.choose_again(unit, "held up"))
    assert given == ["to:fill"]


def test_a_held_up_unit_costs_the_travel_from_where_its_shuttle_is():
    """Live, 3 Dec: units held up by Filling2 switched to Filling, costed from the Infeed (Filling nearer),
    though their shuttles stood by Filling2, Filling behind them on the one-way ring. The table's
    times from where the shuttle is (``LegHeldUp``) are the ones counted."""
    from types import SimpleNamespace as NS

    given = []

    class Planner:
        async def quotes(self, task, now, priority):
            return [NS(agent=a, doable=True) for a in ("filler-1", "filler-2")]

        def option(self, task, q, now, at, seconds=None):
            travel = seconds if seconds is not None else {"filler-1": 2.0, "filler-2": 3.6}[q.agent]
            return NS(finish=now + travel + {"filler-1": 9.0, "filler-2": 10.0}[q.agent], quote=q,
                      summary=lambda now: q.agent)

        async def give_back(self, step):
            given.append(step)

    unit = NS(clock=NS(now=lambda: 0.0), planner=Planner(), priority=(0,), at=None, held_up=True,
              held_times={"filler-1": 9.5, "filler-2": 0.6}, settings=Settings(), switched=set(),
              _choosing=asyncio.Lock(), decide=lambda *a, **k: None)
    unit.carrying = NS(task=NS(id="fill"), agent="filler-2")
    asyncio.run(RecipeProduct.choose_again(unit, "held up"))
    assert given == []                                  # from the Infeed it would have switched (11 < 13.6)


def test_a_unit_whose_shuttle_moves_on_no_longer_chooses_again():
    """Live, 3 Dec: held up by the Infeed, then moving, a unit still chose again on its renewals, with the
    times of where it had been held, as it reached Filling2. Moving on (held=False) ends it."""
    from types import SimpleNamespace as NS
    from aaspire_mas.baby.product import HeldWatch

    chosen = []
    events = [NS(data={"unit": "u", "held": True, "agent": "filler-2", "times": {"filler-1": 2.1}}),
              NS(data={"unit": "u", "held": False})]

    async def get():
        return events.pop(0)

    async def choose_again(why):
        chosen.append(why)

    unit = NS(unit="u", carrying=NS(), held_up=False, held_times={}, _held=NS(get=get), choose_again=choose_again)
    watch = NS(agent=unit)
    asyncio.run(HeldWatch.run(watch))
    assert unit.held_up and unit.held_times == {"filler-1": 2.1} and chosen == ["held up for filler-2"]
    asyncio.run(HeldWatch.run(watch))
    assert not unit.held_up and unit.held_times == {} and len(chosen) == 1
