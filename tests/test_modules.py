"""A resource agent's module (aaspire_mas.protocols.modules), on the baby line in simulated time: brought
to Execute in the agent's start-up; a module that does not get there broadcast as ModuleFault and its
agent not ready (its supervisor tries again); while the agent runs, every change published, a fault
broadcast, the station unavailable and the units elsewhere; a person's recover order (journaled) brings it
back."""
import asyncio
import json

from aaspire_mas import Runtime, SimClock, run
from aaspire_mas import baby
from aaspire_mas.baby import Skill, SkillResource, Step
from aaspire_mas.governance import order
from aaspire_mas.protocols.events import STEP_FAILED
from aaspire_mas.protocols.modules import (ABORTED, EXECUTE, MODULE_FAULT, MODULE_STATE, STOPPED, UNREACHABLE,
                                           SimulatedModule)
from aaspire_mas.supervisor import Child, Supervisor
from aaspire_mas.trace import MemoryTracer


async def drain(stream, seconds=0.5) -> list:
    found = []
    while (event := await stream.get(seconds)) is not None:
        found.append(event)
    return found


def test_the_start_up_brings_the_module_to_execute_and_says_so():
    async def main():
        async with Runtime(tracer=MemoryTracer()) as runtime:
            watcher = baby.RecipeProduct("watcher", [Step("x", "X", 1.0)])           # only to subscribe
            events = await watcher.events.subscribe(MODULE_STATE, MODULE_FAULT)
            module = SimulatedModule(state=ABORTED)
            station = SkillResource("filler", [Skill("Fill", 4.0)], module=module)
            await station.start()
            seen = await drain(events)
            interface = json.loads((await runtime.transport.latest("agent/filler/interface"))[0].payload)
            await events.close()
            return station, module, seen, interface, runtime.tracer
    station, module, seen, interface, tracer = run(main(), SimClock())
    assert module.state == EXECUTE and station.module_state == EXECUTE and station.module_ok
    assert [(e.kind, e.data["state"], e.data.get("when")) for e in seen] == [(MODULE_STATE, "Execute", "starting")]
    assert interface["state"] == "ready" and interface["module"] == "Execute"
    started = [e.get("event") for e in tracer.where(agent="filler") if e["kind"] in ("lifecycle", "module")]
    assert started.index("in Execute") < started.index("started")           # in Execute before it is ready


def test_a_module_that_does_not_reach_execute_is_broadcast_and_its_agent_tried_again():
    async def main():
        async with Runtime(tracer=MemoryTracer()):
            supervisor = Supervisor()
            await supervisor.start()
            events = await supervisor.events.subscribe(MODULE_FAULT)
            failing = SimulatedModule(start_fails=1)
            away = SimulatedModule(reachable=False)
            first = await supervisor.supervise(Child("filler", lambda p: SkillResource("filler", [Skill("Fill", 4.0)], module=failing)))
            other = await supervisor.supervise(Child("capper", lambda p: SkillResource("capper", [Skill("Cap", 3.0)], module=away)))
            faults = await drain(events)
            await asyncio.sleep(5)                                 # the supervisor's retry: the filler starts now
            away.back()
            await asyncio.sleep(30)                                # and the capper, once its module answers
            children = {n: (c.agent.running, c.agent.module_state) for n, c in supervisor.children.items()}
            await events.close()
            return first, other, faults, children
    first, other, faults, children = run(main(), SimClock())
    assert first is None and other is None                         # neither ready at first
    assert {(e.source, e.data["state"]) for e in faults} == {("filler", "Aborted"), ("capper", "Unreachable")}
    assert "Start ended in Aborted" in next(e for e in faults if e.source == "filler").data["why"]
    assert children == {"filler": (True, EXECUTE), "capper": (True, EXECUTE)}


def test_a_fault_while_running_is_broadcast_the_units_go_elsewhere_and_a_person_recovers_it():
    async def main():
        async with Runtime(tracer=MemoryTracer()) as runtime:
            stations = {"filler-1": [Skill("Fill", 4.0)], "filler-2": [Skill("Fill", 6.0)]}
            line = await baby.start(resources=stations)
            events = await line.supervisor.events.subscribe(MODULE_FAULT, MODULE_STATE, STEP_FAILED)
            line.resources["filler-1"].module.fault(ABORTED, "the needle jammed")
            batch = await baby.order(line, 3, wip=3, steps=[Step("fill", "Fill", 4.0)])
            await batch.done.wait()
            refused = await order(runtime.transport, "filler-1", "recover", "operator", "")
            recovered = await order(runtime.transport, "filler-1", "recover", "operator", "needle cleared")
            seen = await drain(events)
            more = await baby.order(line, 1, wip=1, steps=[Step("fill", "Fill", 4.0)], batch="batch-2")
            await more.done.wait()
            await events.close()
            return line, batch, more, seen, refused, recovered, runtime.tracer
    line, batch, more, seen, refused, recovered, tracer = run(main(), SimClock())
    fills = [d.resource for u in batch.units for d in u.history if d.outcome == "done"]
    assert fills == ["filler-2"] * 3 and all(u.complete for u in batch.units)     # nobody at the faulted one
    fault = next(e for e in seen if e.kind == MODULE_FAULT)
    assert fault.source == "filler-1" and fault.data["state"] == "Aborted" and fault.data["why"] == "the needle jammed"
    assert not refused["accepted"] and recovered["accepted"]
    states = [e.data["state"] for e in seen if e.kind == MODULE_STATE and e.source == "filler-1"]
    after = states[states.index("Aborted"):]                       # (the start-up's Execute before it)
    assert after[0] == "Aborted" and after[-1] == "Execute" and "Clearing" in after
    assert [d.resource for d in more.units[0].history] == ["filler-1"]          # usable again
    assert [e["by"] for e in tracer.where(agent="filler-1", kind="control", accepted=True)] == ["operator"]


def test_a_module_that_leaves_execute_during_a_step_fails_the_step_and_the_unit_goes_elsewhere():
    async def main():
        async with Runtime(tracer=MemoryTracer()):
            stations = {"filler-1": [Skill("Fill", 4.0)], "filler-2": [Skill("Fill", 6.0)]}
            line = await baby.start(resources=stations)
            batch = await baby.order(line, 1, wip=1, steps=[Step("fill", "Fill", 4.0)])
            await asyncio.sleep(2)                                 # filling at filler-1
            line.resources["filler-1"].module.fault(STOPPED, "the emergency stop")
            await batch.done.wait()
            return batch.units[0], line
    unit, line = run(main(), SimClock())
    assert [(d.resource, d.outcome) for d in unit.history] == [("filler-1", "failed"), ("filler-2", "done")]
    assert "left Execute" in unit.history[0].detail
    assert line.resources["filler-1"].module_state == STOPPED and not line.resources["filler-1"].module_ok


def test_an_unreachable_module_is_a_fault_and_comes_back_by_a_recover_order():
    async def main():
        async with Runtime(tracer=MemoryTracer()) as runtime:
            line = await baby.start(resources={"filler": [Skill("Fill", 4.0)]})
            events = await line.supervisor.events.subscribe(MODULE_FAULT)
            module = line.resources["filler"].module
            module.fault(UNREACHABLE, "its OPC UA server is gone")
            fault = await events.get(1.0)
            while_away = await order(runtime.transport, "filler", "recover", "operator", "try it")
            module.back()
            back = await order(runtime.transport, "filler", "recover", "operator", "it is back")
            await events.close()
            return fault, while_away, back, line.resources["filler"]
    fault, while_away, back, station = run(main(), SimClock())
    assert fault.data["state"] == "Unreachable"
    assert not while_away["accepted"] and "not reachable" in while_away["why"]
    assert back["accepted"] and station.module_state == EXECUTE
