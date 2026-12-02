"""The protocols on the example line, in this process and in simulated time: the contract net reaching
resources by capability key (no directory), quotes binding nothing, bookings and their conflict sets,
line events (newest wins), and the resource agent deciding about reconfiguration: a described skill
quoted after a reconfiguration, a missing one planned, created only when a proposal that needs it is
accepted, announced as Reconfigured; the policy forbidding it."""
import asyncio
import json
from pathlib import Path
import sys

import pytest

pytest.importorskip("aas_model")

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(ROOT / "aseptic-line" / "cell" / "examples")]

import example_line                                                         # noqa: E402
from aaspire_mas import Agent, Runtime, SimClock, run                        # noqa: E402
from aaspire_mas.message import I40Message                                   # noqa: E402
from aaspire_mas.policy import Policy                                        # noqa: E402
from aaspire_mas.protocols import bidding as b                               # noqa: E402
from aaspire_mas.protocols.bookings import BOOK, BOOKED, BOOKING, BookingList  # noqa: E402
from aaspire_mas.protocols.cnp import Initiator                              # noqa: E402
from aaspire_mas.protocols.events import DOWN, RECONFIGURED, Events          # noqa: E402
from aaspire_mas.protocols.quotes import QUOTING, REQUEST, quotes_of         # noqa: E402
from aaspire_mas.line.aas import is_module, state_element                    # noqa: E402
from aaspire_mas.line.execute import SimulatedExecutor, simulated_reconfigure  # noqa: E402
from aaspire_mas.line.product import ProductAgent                            # noqa: E402
from aaspire_mas.line.resource import ResourceAgent                          # noqa: E402
from aaspire_mas.trace import MemoryTracer                                   # noqa: E402
from test_bidding import bottom_up, with_bottom_up_filling                   # noqa: E402


@pytest.fixture(scope="module")
def line():
    resources, products = example_line.build()
    return {k: v for k, v in resources.items() if is_module(v)}, products, resources


def start_resources(modules, **options):
    return [ResourceAgent(name.lower(), env, lambda env: SimulatedExecutor(1.0), **options.get(name, {}))
            for name, env in modules.items()]


def test_a_product_agent_asks_every_resource_agent_and_each_decides_whether_it_can(line):
    modules, products, _ = line

    async def main():
        async with Runtime(tracer=MemoryTracer()) as runtime:
            for agent in start_resources(modules):
                await agent.start()
            vial = ProductAgent("vial-1", products["Vial2mLAAS"])           # no directory: every resource agent
            await vial.start()
            await asyncio.wait_for(vial.finished.wait(), 600)
            interfaces = {json.loads(s.payload)["name"]: json.loads(s.payload)
                          for s in await runtime.transport.latest("agent/*/interface")}
            return vial.history, interfaces
    history, interfaces = run(main(), SimClock())
    assert [(d.step, d.resource, d.outcome) for d in history] == [
        ("Filling", "FillingModuleAAS", "done"), ("Stoppering", "StopperingModuleAAS", "done"),
        ("Capping", "CappingModuleAAS", "done"), ("Inspection", "InspectionModuleAAS", "done")]
    # every module was asked; the one that can proposed, the others refused (each decided from its AAS)
    assert all(d.proposals == 1 and d.refusals == len(modules) - 1 for d in history)
    assert interfaces["fillingmoduleaas"]["capabilities"] == ["cap/Filling/fillingmoduleaas"]
    assert {p["protocol"] for p in interfaces["fillingmoduleaas"]["protocols"]} >= {b.BIDDING, QUOTING, BOOKING}


def quote_request(agent, required, product="vial-1", arrival=0.0, duration=10.0):
    return I40Message(REQUEST, product, "*", "q", [required, state_element({"EarliestArrival": arrival, "Duration": duration})],
                      protocol=QUOTING)


def test_quotes_bind_nothing_and_say_ready_after_reconfiguration_or_why_not(line):
    modules, products, resources = line
    syringe = bottom_up(products["PrefilledSyringe1mLAAS"])
    modules = {**modules, "FillingModuleAAS": with_bottom_up_filling(resources)}

    async def main():
        async with Runtime():
            agents = start_resources(modules)
            for agent in agents:
                await agent.start()
            asker = Agent("vial-1")
            await asker.start()
            from aaspire_mas.line.bop import read
            vial_filling = next(s.required for s in __import__("aaspire_mas.line.aas", fromlist=["steps"]).steps(products["Vial2mLAAS"]))
            syringe_filling = __import__("aaspire_mas.line.aas", fromlist=["steps"]).steps(syringe)[0].required
            answers = {}
            for name, required in (("vial", vial_filling), ("syringe", syringe_filling)):
                answers[name] = quotes_of([a async for a in asker.ask("cap/**/Filling/**", quote_request(asker, required), 2.0)])
            everyone = quotes_of([a async for a in asker.ask("cap/**", quote_request(asker, syringe_filling), 2.0)])
            filling = next(a for a in agents if a.name == "FillingModuleAAS")
            return answers, everyone, filling.proposed, filling.bookings.live(asker.clock.now())
    answers, everyone, proposed, bookings = run(main(), SimClock())
    vial = answers["vial"][0]
    assert (vial.kind, vial.resource, vial.skill, vial.setup, vial.duration) == ("Ready", "FillingModuleAAS", "Dispensing", 0.0, 10.0)
    syringe = answers["syringe"][0]
    assert (syringe.kind, syringe.skill) == ("AfterReconfiguration", "BottomUpFilling") and syringe.setup > 0
    assert syringe.finish == syringe.earliest + syringe.setup + 10.0
    cannot = [q for q in everyone if q.kind == "CannotDo"]
    assert cannot and all(q.reasons for q in cannot)                   # each says why
    assert proposed == {} and bookings == []                           # a quote reserves nothing


def test_bookings_and_their_conflict_sets():
    bookings = BookingList(ttl=10)
    first, none = bookings.book("unit-1", "p1", "Filling", 100, 20, now=0)
    second, conflicts = bookings.book("unit-2", "p2", "Filling", 110, 20, now=0)
    assert none == [] and [c.unit for c in conflicts] == ["unit-1"]
    assert bookings.earliest(15, after=100, now=0, unit="unit-3") == 130  # after both
    bookings.confirm(first.id)
    assert [b.unit for b in bookings.live(now=11)] == ["unit-1"]       # the tentative one expired
    renewed, _ = bookings.book("unit-2", "p2", "Filling", 120, 20, now=11)
    assert bookings.renew(renewed.id, now=20).expires == 30 and len(bookings.live(now=25)) == 2


def test_a_booking_by_message_names_the_conflicts(line):
    modules, _, _ = line

    async def main():
        async with Runtime():
            filling = start_resources({"FillingModuleAAS": modules["FillingModuleAAS"]})[0]
            await filling.start()
            answers = []
            for unit, start in (("unit-1", 100.0), ("unit-2", 110.0)):
                product = Agent(f"p-{unit}")
                await product.start()
                with product.conversation(deadline=product.clock.deadline(2)) as c:
                    await c.send(I40Message(BOOK, product.address, filling.address, c.id, [
                        {"modelType": "Property", "idShort": "Unit", "value": unit},
                        {"modelType": "Property", "idShort": "Step", "value": "Filling"},
                        {"modelType": "Property", "idShort": "Start", "value": str(start)},
                        {"modelType": "Property", "idShort": "Duration", "value": "20"}], protocol=BOOKING))
                    answers.append(await c.receive())
            listed = json.loads((await filling.runtime.transport.query(f"resource/{filling.address}/bookings"))[0].payload)
            return answers, listed
    answers, listed = run(main(), SimClock())
    assert [a.type for a in answers] == [BOOKED, BOOKED]
    conflicts = next(e for e in answers[1].elements if e["idShort"] == "Conflicts")["value"]
    assert [next(v["value"] for v in c["value"] if v["idShort"] == "unit") for c in conflicts] == ["unit-1"]
    assert [b["unit"] for b in listed] == ["unit-1", "unit-2"]


def test_events_newest_wins_and_late_agents_learn_what_happened():
    async def main():
        async with Runtime():
            source = Agent("supervisor")
            await source.start()
            events = Events(source)
            await events.publish(DOWN, agent="fillingmoduleaas")
            late = Agent("late")
            await late.start()
            stream = await Events(late).subscribe(DOWN, RECONFIGURED)
            await events.publish(RECONFIGURED, skill="BottomUpFilling")
            got = [await stream.get(1), await stream.get(1), await stream.get(0.5)]
            await stream.close()
            return got
    first, second, none = run(main(), SimClock())
    assert (first.kind, first.data, second.kind, none) == (DOWN, {"agent": "fillingmoduleaas"}, RECONFIGURED, None)
    assert second.seq == first.seq + 1


def planner_from(planned_module: dict, skill: str):
    calls = []

    def planner(module, components, required):
        calls.append(required)
        return planned_module, skill
    return planner, calls


def test_a_missing_skill_is_planned_offered_and_created_only_when_accepted(line):
    """The syringe asks for BottomUpFilling, which the filling module neither offers nor describes: its
    agent plans the skill (a stand-in planner here, modplan on the line), proposes it after a
    reconfiguration, creates it when accepted (simulated), runs it, and tells the line."""
    modules, products, resources = line
    described = with_bottom_up_filling(resources)                       # what the planner would describe
    planner, calls = planner_from(described, "BottomUpFilling")
    syringe = bottom_up(products["PrefilledSyringe1mLAAS"])

    async def main():
        async with Runtime(tracer=MemoryTracer()) as runtime:
            agents = start_resources(modules, FillingModuleAAS={"planner": planner, "components": [],
                                                                 "reconfigurer": simulated_reconfigure})
            for agent in agents:
                await agent.start()
            filling = next(a for a in agents if a.name == "FillingModuleAAS")
            watcher = Agent("watcher")
            await watcher.start()
            stream = await Events(watcher).subscribe(RECONFIGURED)
            product = ProductAgent("syringe-1", syringe)
            await product.start()
            await asyncio.wait_for(product.finished.wait(), 600)
            event = await stream.get(1)
            return product.history, product.unit, filling.log, calls, event, runtime.tracer
    history, unit, log, calls, event, tracer = run(main(), SimClock())
    assert [(d.step, d.resource, d.skill, d.outcome, d.reconfigured) for d in history][0] == (
        "Filling", "FillingModuleAAS", "BottomUpFilling", "done", True)
    # Planned once for the syringe's filling, kept for the next call; asked for the other steps too
    # (it serves planning/*), it tried those once each and refused them.
    assert [c["idShort"] for c in calls].count("Filling") == 1 and len(calls) == len({json.dumps(c, sort_keys=True) for c in calls})
    assert any(line.startswith("planned BottomUpFilling") for line in log)
    assert event.kind == RECONFIGURED and event.data == {"skill": "BottomUpFilling", "planned": True}
    decided = tracer.where(agent="fillingmoduleaas", kind="decision", what="reconfigure for BottomUpFilling")
    assert len(decided) == 1 and decided[0]["planned"] is True and decided[0]["unit"] == unit   # under the unit


def test_the_policy_can_forbid_creating_skills_online(line):
    modules, products, resources = line
    planner, calls = planner_from(with_bottom_up_filling(resources), "BottomUpFilling")

    async def main():
        async with Runtime(tracer=MemoryTracer(), policy=Policy(online_skills=False)) as runtime:
            agents = start_resources(modules, FillingModuleAAS={"planner": planner, "components": [],
                                                                 "reconfigurer": simulated_reconfigure})
            for agent in agents:
                await agent.start()
            product = ProductAgent("syringe-1", bottom_up(products["PrefilledSyringe1mLAAS"]))
            await product.start()
            await asyncio.wait_for(product.finished.wait(), 600)
            return product.history, runtime.tracer
    history, tracer = run(main(), SimClock())
    assert history[0].outcome == "nobody" and calls == []
    assert tracer.where(kind="policy", action="reconfigure")[0]["refused"] == "the line's policy: no skill is created online"


SYRINGE = {"FillVolume": (1.0, "mL"), "InnerDiameter": (6.35, "mm"), "InnerBottomHeight": (11.0, "mm"),
           "RimHeight": (66.0, "mm"), "MinImmersion": (-2.0, "mm"), "MaxImmersion": (3.0, "mm")}


def test_modplan_plans_the_missing_skill_or_says_why_not(line):
    """The real planner (modplan) behind the filling module's agent. A syringe's BottomUpFilling with its
    bounds and geometry is planned (PlannedBottomUpFilling); matching then still refuses it, because it
    reads the immersion bounds as values the capability must offer, while they are bounds its constraints
    keep (open, aaspire-tools' matching: execution-plan 4.6's containment), and the refusal says so.
    Without the bounds, modplan's own reason comes back. Nothing is created by a quote."""
    from modsync.aasjson import parts, submodel
    from aaspire_mas.line.aas import request
    from aaspire_mas.line.resource import plan_skill
    modules, _, _ = line
    module = modules["FillingModuleAAS"]
    mine = {n.get("globalAssetId") for n in parts(submodel(module, "HierarchicalStructures"))}
    components = [e for e in example_line.components().values()
                  if e["assetAdministrationShells"][0]["assetInformation"].get("globalAssetId") in mine]

    async def main():
        async with Runtime():
            filling = ResourceAgent("fillingmoduleaas", module, lambda env: SimulatedExecutor(1.0), planner=plan_skill,
                                    components=components)
            await filling.start()
            asker = Agent("syringe-1")
            await asker.start()
            found = {}
            for case, required in (("bounded", request("BottomUpFilling", SYRINGE)), ("bare", request("BottomUpFilling"))):
                first = quotes_of([a async for a in asker.ask("planning/*", quote_request(asker, required), 5)])
                assert first[0].kind == "Busy" and "planning a skill for it: ask again" in first[0].reasons
                await filling.plans_made()                               # planned in the background
                found[case] = quotes_of([a async for a in asker.ask("planning/*", quote_request(asker, required), 5)])
            return found, filling.module is module, filling.log
    found, unchanged, log = run(main(), SimClock())
    bounded, bare = found["bounded"][0], found["bare"][0]
    assert "planned PlannedBottomUpFilling" in log
    assert bounded.kind == "CannotDo" and any(r.startswith("PlannedBottomUpFilling planned, and still:") and
                                              "MinImmersion: a state the capability's constraints are about" in r
                                              for r in bounded.reasons), bounded.reasons
    assert bare.kind == "CannotDo" and any("no skill planned: NoPlan" in r for r in bare.reasons), bare.reasons
    assert unchanged                                                     # a quote created nothing


def test_a_resource_serving_two_keys_of_one_call_answers_it_once(line):
    """A query meeting two of a resource's keys reaches it twice: it proposes once, so the initiator
    never takes a busy refusal for its answer while the resource holds a proposal."""
    modules, products, _ = line
    from aaspire_mas.line.aas import steps

    async def main():
        async with Runtime():
            filling = start_resources({"FillingModuleAAS": modules["FillingModuleAAS"]})[0]
            await filling.start()
            from aaspire_mas.protocols.cnp import serve_calls
            await serve_calls(filling, "cap/Filling/Second/fillingmoduleaas")      # a second key the call meets
            product = Agent("vial-1")
            await product.start()
            required = steps(products["Vial2mLAAS"])[0].required
            rounds = []
            for _ in range(20):
                round_ = await Initiator(product).call([required, state_element({})], key="cap/**/Filling/**", seconds=2)
                rounds.append((len(round_.proposals), len(round_.refusals)))
                await round_.reject()
            await asyncio.sleep(0.1)                                         # the last rejection delivered
            return rounds, filling.proposed
    rounds, held = run(main(), SimClock())
    assert rounds == [(1, 0)] * 20 and held == {}
