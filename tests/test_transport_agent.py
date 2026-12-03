"""The transport agent (aaspire_mas.baby.transport_agent): the units negotiate their stations, the planar
table (planar-controller's planned mode, in this process on its simulated driver) carries them, in
simulated time. Skipped where planar-controller is not beside this repository."""
import pytest

pytest.importorskip("aaspire_mas.baby.planar_port", reason="planar-controller is not beside aaspire-mas",
                    exc_type=ImportError)

from aaspire_mas import Runtime, SimClock, run  # noqa: E402
from aaspire_mas.baby import order  # noqa: E402
from aaspire_mas.baby.planned_line import measures, start_planned  # noqa: E402
from aaspire_mas.protocols.events import STEP_FAILED  # noqa: E402
from aaspire_mas.protocols.travel import TableTravel  # noqa: E402
from aaspire_mas.trace import MemoryTracer  # noqa: E402


def line_run(units=3, shuttles=3, rule="state", fail_fill=0, table="lab", paths="auto"):
    async def main():
        async with Runtime(tracer=MemoryTracer()) as runtime:
            planned = await start_planned(table, shuttles, rule=rule, motion_options={"paths": paths})
            if fail_fill:
                planned.line.resources["filler-1"].skills["Fill"].fails = fail_fill
            events = await planned.line.supervisor.events.subscribe(STEP_FAILED)
            t0 = runtime.clock.now()
            batch = await order(planned.line, units, wip=shuttles, steps=planned.steps, settings=planned.settings)
            await batch.done.wait()
            failed = []
            while (e := await events.get(0.1)) is not None:
                failed.append(e)
            return planned, batch, t0, runtime.tracer, failed
    return run(main(), SimClock())


def test_the_units_negotiate_their_stations_and_the_table_carries_them_without_a_collision():
    planned, batch, t0, tracer, _ = line_run()
    assert all(u.complete for u in batch.units)
    assert planned.port.driver.collisions == []
    legs = [bk for bk in planned.transport.bookings.bookings.values() if bk.step.startswith("to:")]
    for u in batch.units:
        # each step called for only once its shuttle had carried it to the station booked: the leg called
        # for at the transport agent (binding) like a step, its result the shuttle docked
        carried = [e["to"] for e in tracer.where(agent=u.address, kind="transport") if e.get("event") == "carried"]
        accepted = [e for e in tracer.where(agent=u.address, kind="step") if e.get("event") == "accepted"]
        assert [t for t in carried if t not in ("wait", "Outfeed")] == [e["resource"] for e in accepted]
        assert carried[-1] == "Outfeed"                                     # unloaded at the end
        assert [d.step for d in u.history] == ["fill", "stopper", "cap", "inspect"]
        # they cost their plans with the table's own travel times (published by the transport agent)
        assert isinstance(u.planner.travel, TableTravel) and u.planner.travel.times
        # they found the transport agent as they find a station: asked every resource agent for Transporting
        carrier = [e for e in tracer.where(agent=u.address, kind="decision") if e.get("what") == "carrier"]
        assert carrier and carrier[0]["chosen"] == "transport" and u.carrier == "transport"
        # and booked their legs there, as they booked their steps at the stations
        assert {bk.step for bk in legs if bk.unit == u.unit} >= {"to:fill", "to:stopper", "to:cap", "to:inspect"}
    found = measures(batch, t0, planned.transport.loaded_at)
    assert all(x["open"] > 0 and x["waiting filled open"] >= 0 for x in found["units"])
    # the fillers side by side: both used
    assert {x["filler"] for x in found["units"]} == {"filler-1", "filler-2"}


def test_a_step_failing_at_a_filler_sends_the_unit_to_the_other_filler_on_the_same_shuttle():
    planned, batch, t0, tracer, failed = line_run(units=2, shuttles=2, fail_fill=1)
    assert failed and all(u.complete for u in batch.units)
    unit = next(u for u in batch.units if any(d.outcome == "failed" for d in u.history))
    assert [(d.resource, d.outcome) for d in unit.history if d.step == "fill"] == [("filler-1", "failed"),
                                                                                 ("filler-2", "done")]
    assert planned.port.driver.collisions == []


def test_a_shuttle_carries_one_unit_after_another():
    planned, batch, t0, tracer, _ = line_run(units=4, shuttles=2)
    assert all(u.complete for u in batch.units)
    shuttles = [u.shuttle for u in batch.units]
    assert len(set(shuttles)) == 2 and sorted(shuttles.count(s) for s in set(shuttles)) == [2, 2]
    assert planned.port.driver.collisions == []


def test_a_shuttle_out_of_service_puts_its_unit_in_quarantine_and_the_rest_go_on_without_it():
    import asyncio

    async def main():
        async with Runtime(tracer=MemoryTracer()) as runtime:
            planned = await start_planned("lab", 3)
            port = planned.port
            batch = await order(planned.line, 5, wip=3, steps=planned.steps, settings=planned.settings)
            await runtime.clock.sleep(12.0)
            # one shuttle hits something, on a filler's dock: there is another filler. (Elsewhere on the lab's
            # table a shuttle switched off can cut the only way, by the Infeed say: the line stops, rightly.)
            while True:
                victim = next((u for u in batch.units if u.shuttle is not None and not u.complete
                               and port.docked.get(u.shuttle, (0, (None, None)))[1][1] in ("Filling", "Filling2")),
                              None)
                if victim is not None:
                    break
                await runtime.clock.sleep(0.1)
            port.driver.accident(victim.shuttle)
            await asyncio.wait_for(batch.done.wait(), 900.0)    # (simulated: fails, not hangs)
            return planned, batch, victim
    planned, batch, victim = run(main(), SimClock())
    assert victim.quarantined and "out of service" in victim.quarantined and not victim.complete
    others = [u for u in batch.units if u is not victim]
    assert all(u.complete for u in others) and len(others) == 4
    assert all(u.shuttle != victim.shuttle for u in others if u.released_at > victim.released_at)
    assert victim.shuttle in planned.port.out and planned.port.driver.collisions == []


def test_the_transport_agent_restarted_after_a_crash_carries_on_with_what_it_carried():
    from aaspire_mas import OneShot

    class Crash(OneShot):
        async def run(self):
            raise RuntimeError("a crash (the test's)")

    async def main():
        async with Runtime(tracer=MemoryTracer()) as runtime:
            planned = await start_planned("lab", 3)
            batch = await order(planned.line, 4, wip=3, steps=planned.steps, settings=planned.settings)
            await runtime.clock.sleep(15.0)
            carrying = dict(planned.transport.units)
            planned.transport.add_behaviour(Crash())
            await runtime.clock.sleep(10.0)                     # restarted by its supervisor (after its back-off)
            again = planned.line.supervisor.children["transport"].agent
            running, kept = again.running, dict(again.units)
            await batch.done.wait()
            return planned, batch, carrying, again, running, kept
    planned, batch, carrying, again, running, kept = run(main(), SimClock())
    assert carrying and again is not planned.transport and running
    assert all(kept.get(u) == s for u, s in carrying.items() if u in kept) and kept     # the same shuttles
    assert all(u.complete for u in batch.units) and planned.port.driver.collisions == []


def test_the_route_layout_is_the_one_made_for_the_table_the_pmc_has():
    from planar.layout import Layout
    from aaspire_mas.baby.planned_line import routes_for
    assert routes_for(Layout(cols=4, rows=3)) == "sim-full"
    assert routes_for(Layout(cols=4, rows=3, holes=frozenset({(2, 1)}))) == "sim"
    assert routes_for(Layout(cols=3, rows=4)) == "lab"                       # the lab's table, every flyway
    with pytest.raises(ValueError, match="no route layout"):
        routes_for(Layout(cols=5, rows=5))


def test_the_windowed_planner_finds_the_paths_on_the_full_table():
    planned, batch, t0, tracer, _ = line_run(table="sim-full", paths="windowed")
    assert all(u.complete for u in batch.units)
    assert planned.port.driver.collisions == []
    assert planned.port.coord.plans > 3                  # routed again as it went


def test_by_default_the_windowed_planner_on_a_free_layout_and_the_coordinator_when_asked():
    from aaspire_mas.baby.planar_port import CoordinatedTablePort
    from aaspire_mas.baby.planned_line import layout, routes
    from planar.coordinator import Coordinator
    from planar.sim_driver import SimDriver
    from planar.windowed import WindowedTable
    for table in ("sim-full", "sim", "lab"):
        port = CoordinatedTablePort(layout(table), routes(table), SimDriver(layout(table), {1: (0.06, 0.18, 0.0)}))
        assert isinstance(port.coord, WindowedTable), table
    port = CoordinatedTablePort(layout("lab"), routes("lab"), SimDriver(layout("lab"), {1: (0.06, 0.18, 0.0)}),
                                paths="coordinator")
    assert isinstance(port.coord, Coordinator)


def test_the_travel_from_where_a_shuttle_is_counts_the_way_the_table_goes():
    """Held up by Filling2 (corner-clear-turned): Filling2 is the nearer, though from the Infeed (the unit's
    last station, what it would count) Filling is."""
    import math
    from aaspire_mas.baby.planar_port import CoordinatedTablePort
    from aaspire_mas.baby.planned_line import layout, routes
    from planar.sim_driver import SimDriver
    t = "sim-full-corner-clear-turned"
    port = CoordinatedTablePort(layout(t), routes(t), SimDriver(layout(t), {1: (0.18, 0.54, math.pi / 2)}), visits=True)
    here = port.travel_from(1)
    infeed = {leg["toStation"]: leg["seconds"] for leg in port.travel() if leg["fromStation"] == "Infeed"}
    assert here["Filling2"] < here["Filling"] and infeed["Filling"] < infeed["Filling2"]
    assert set(here) == set(port.graph.stations)


def test_with_turn_out_a_shuttle_leaving_a_module_backs_out_to_the_flyway_centre_and_turns_there():
    """The user's way: off Filling (turned 90) to Stoppering (0), first to the turn spot in front of Filling's
    dock, turned 0 there; not so off the Infeed's dock (no module, no spot of its own in front)."""
    import math
    from aaspire_mas.baby.planar_port import CoordinatedTablePort
    from aaspire_mas.baby.planned_line import layout, routes
    from planar.sim_driver import SimDriver
    t = "sim-full-corner"
    port = CoordinatedTablePort(layout(t), routes(t), SimDriver(layout(t), {1: (0.06, 0.36, math.pi / 2),
                                                                          2: (0.06, 0.06, 0.0)}),
                                visits=True, turn_out=True)
    port.start(0.0)
    sent = []
    port._send = lambda x, place, rz, t, **k: sent.append((x, place, rz, k.get("turned")))
    assert port._turn_out(1, "D:Filling", "Stoppering", 0.0)
    spot = port.graph.places[sent[0][1]]
    assert sent == [(1, sent[0][1], 0.0, True)] and spot.kind == "spot"
    assert math.isclose(spot.y, 0.36) and math.isclose(spot.x, 0.12)        # straight out in front of it
    assert not port._turn_out(2, "D:Infeed", "Filling", 0.0)


def test_calls_at_the_same_time_on_the_wall_clock_get_different_shuttles():
    """On the wall clock the table answers on its thread, so calls for proposals overlap: two units
    asking at once must not be promised the same free shuttle (seen live: three units, one shuttle)."""
    import asyncio
    import time
    from aaspire_mas.baby.transport_agent import TransportAgent
    from aaspire_mas.message import I40Message
    from aaspire_mas.protocols import bidding as b
    from aaspire_mas.baby.resource import required

    class SlowTable:
        shuttles = [1, 2, 3]

        def idle(self, s):
            time.sleep(0.05)                       # the table's answer takes a while (on its thread)
            return True

        def queue_rank(self, s):
            return s

    async def main():
        async with Runtime():
            agent = TransportAgent("transport", SlowTable(), {}, threaded=True)
            calls = [I40Message(b.CALL, f"vial-{k}", "transport", f"c{k}",
                                [required("Transporting"), {"modelType": "Property", "idShort": "To",
                                                            "valueType": "xs:string", "value": "wait"}],
                                b.REQUESTER, b.PROVIDER, reply_by=(agent.clock.now() + 60) * 1000)
                     for k in range(3)]
            for k, c in enumerate(calls):
                c.context["unit"] = f"unit-{k}"
            return await asyncio.gather(*(agent.propose(c) for c in calls)), agent
    answers, agent = asyncio.run(main())
    shuttles = [int(e["value"]) for a in answers for c in a.elements for e in c.get("value", []) if e.get("idShort") == "Shuttle"]
    assert sorted(shuttles) == [1, 2, 3]


def test_the_shuttle_nearest_the_infeed_goes_first_even_while_it_is_still_moving_up_the_queue():
    """Seen live (the Infeed's queue straight along the edge): shuttle 6 moving up to the 3rd place was not
    free, so a unit got shuttle 2 from the 4th, which then had to pass it. The nearest it is, moving up or
    there. (Refusing while it moved up, live 3 Dec: the shuttles waiting in the queue still had their goal,
    the dock, so none was free and a unit booked soonest waited 6 s for one.)"""
    import asyncio
    from aaspire_mas.baby.transport_agent import TransportAgent

    class Table:
        shuttles = [2, 5, 6]
        moving = {6}

        def idle(self, s):
            return s not in self.moving

        def settling(self, s):
            return s in self.moving

        def queue_rank(self, s):
            return {6: 3, 2: 4, 5: 5}[s]

    async def main():
        async with Runtime():
            table = Table()
            agent = TransportAgent("transport", table, {})
            first = await agent._free_shuttle("unit-1")
            table.moving = set()
            return first, await agent._free_shuttle("unit-1")
    assert asyncio.run(main()) == (6, 6)


def test_the_unit_booked_soonest_gets_the_shuttle_nearest_the_infeed_swapped_while_they_wait_there():
    """Seen live: the units on the three shuttles at the front of the Infeed's queue all booked Filling, the
    first one for Filling2 on the 4th, and the queue going in its order, Filling2 stood empty until it came.
    While they wait there empty, the shuttles are swapped so that the soonest booked is nearest the dock."""
    import asyncio
    from aaspire_mas.baby.transport_agent import TransportAgent

    class Table:
        shuttles = [1, 2, 3]
        place = {1: 1, 2: 2, 3: 3}                 # their places in the Infeed's queue
        swaps = []

        def swappable(self, s):
            return self.place[s]

        def swap(self, a, b):
            self.swaps.append((a, b))

    async def main():
        async with Runtime():
            table = Table()
            agent = TransportAgent("transport", table, {})
            agent.units = {"u-late": 1, "u-soon": 2, "u-mid": 3}
            agent.first_start = {"u-late": 30.0, "u-soon": 5.0, "u-mid": 12.0}
            await agent._in_order()
            return agent.units, table.swaps
    units, swaps = asyncio.run(main())
    assert units == {"u-soon": 1, "u-mid": 2, "u-late": 3} and len(swaps) == 2


def test_before_a_live_run_the_shuttles_are_turned_to_the_first_station_and_brought_to_the_infeed():
    """With the PMC's auto routing: those not turned as the fillers want (90) brought each to a flyway centre
    of its own, turned there, then all to the Infeed's dock and queue; already turned: only the last."""
    import math
    from types import SimpleNamespace
    from aaspire_mas.baby.planned_line import arrange, routes, start_heading
    spec = routes("sim-full-centred-straight")
    assert start_heading(spec) == 90.0

    class Pmc:
        def __init__(self, rz):
            self.at = {x: SimpleNamespace(x=0.06 + 0.12 * x, y=0.06, rz=math.radians(rz), state="idle", detail="")
                       for x in range(1, 4)}
            self.calls = []

        def read(self):
            return self.at

        def auto_drive(self, xids, targets, speed, accel):
            self.calls.append(("auto", tuple(xids), tuple((round(x * 1000), round(y * 1000)) for x, y in targets)))

        def rotate(self, xid, rz):
            self.calls.append(("rotate", xid, round(math.degrees(rz))))
            self.at[xid].rz = rz

    pmc = Pmc(-90)
    arrange(pmc, spec, [1, 2, 3], settle_s=1.0)
    first, *turns, last = pmc.calls
    centres = first[2]
    assert first[0] == "auto" and len(set(centres)) == 3
    assert all(x % 240 == 120 and y % 240 == 120 for x, y in centres)          # flyway centres
    assert sorted(turns) == [("rotate", x, 90) for x in (1, 2, 3)]
    assert last == ("auto", (1, 2, 3), ((60, 180), (60, 60), (180, 60)))        # the Infeed's dock and queue
    pmc = Pmc(90)
    arrange(pmc, spec, [1, 2, 3], settle_s=1.0)
    assert pmc.calls == [("auto", (1, 2, 3), ((60, 180), (60, 60), (180, 60)))]


def test_a_leg_whose_booking_its_unit_gives_back_is_stopped_where_its_shuttle_is():
    """The user, 3 Dec: a unit whose shuttle waits for the station it booked (Filling2, taken) while another
    that can do the step is free chooses again. It gives its leg's booking back: the transport agent stops
    the leg (the shuttle stays where it is) and the leg fails, saying why, so the unit plans again."""
    import asyncio
    from aaspire_mas.baby.transport_agent import TransportAgent
    from aaspire_mas.message import I40Message
    from aaspire_mas.protocols.bookings import BOOKING, CANCEL, CANCELLED

    class Table:
        shuttles = [3]
        rerouted = []

        def reroute(self, shuttle, legs, end, now):
            self.rerouted.append((shuttle, list(legs)))
            return []

    async def main():
        async with Runtime():
            table = Table()
            agent = TransportAgent("transport", table, {})
            booking, _ = agent.bookings.book("unit-1", "vial-1", "to fill", 0.0, 5.0, 0.0, tentative=False)
            agent.bookings.mark("unit-1", "to fill", "started")
            ended = asyncio.get_running_loop().create_future()
            agent.legs["unit-1"], agent.units["unit-1"] = ("Filling2", ended), 3
            agent.performing["unit-1"] = (None, "Filling2", "to fill")
            await agent.booking(I40Message(CANCEL, "vial-1", "transport", "c", [
                {"modelType": "Property", "idShort": "BookingId", "valueType": "xs:string", "value": booking.id}],
                protocol=BOOKING))
            with pytest.raises(Exception, match="gave the leg back"):
                await ended
            return table.rerouted, booking.state
    assert asyncio.run(main()) == ([(3, [])], CANCELLED)


def test_a_shuttle_s_go_counts_only_while_it_is_docked():
    """A unit that chose again (its leg given back) is not docked when it asks for its next leg; the go that
    comes with that leg must not stay, or the shuttle would leave its next station at once, the step not done."""
    from types import SimpleNamespace
    from aaspire_mas.baby.planar_port import CoordinatedTablePort

    port = SimpleNamespace(docked={}, gone=set(), events=[], t0=0.0)
    CoordinatedTablePort.go(port, 3, 1.0)
    assert port.gone == set()
    port.docked[3] = (0.0, ("k", "Filling", 0.0, 8.0, True))
    CoordinatedTablePort.go(port, 3, 2.0)
    assert port.gone == {3}



def test_a_shuttle_held_up_for_the_outfeed_is_not_said_there_is_no_other():
    import asyncio
    from types import SimpleNamespace as NS
    from aaspire_mas.baby.transport_agent import TransportAgent

    said = []

    async def publish(kind, **data):
        said.append(data["station"])

    async def table(f, *a):
        return f(*a)

    stations = {1: "Outfeed", 2: "Filling2"}
    agent = NS(port=NS(held_up=stations.get), legs={"u1": None, "u2": None}, units={"u1": 1, "u2": 2},
               held=set(), _table=table, trace=lambda *a, **k: None, events=NS(publish=publish), agents={})
    asyncio.run(TransportAgent._held_up(agent))
    assert said == ["Filling2"]


def test_a_held_up_shuttle_moving_on_is_said_once():
    """Live, 3 Dec: a unit held up by the Infeed chose again 3 s after its shuttle moved on, as it reached
    Filling2, from where it had been held. Moving on is said (held=False), once."""
    import asyncio
    from types import SimpleNamespace as NS
    from aaspire_mas.baby.transport_agent import TransportAgent

    said = []

    async def publish(kind, **data):
        said.append((data["unit"], data["held"]))

    async def table(f, *a):
        return f(*a)

    stations = {1: "Filling2"}
    agent = NS(port=NS(held_up=stations.get, travel_from=lambda x: {}), legs={"u1": None}, units={"u1": 1},
               held=set(), _table=table, trace=lambda *a, **k: None, events=NS(publish=publish), agents={})
    asyncio.run(TransportAgent._held_up(agent))
    asyncio.run(TransportAgent._held_up(agent))
    stations.clear()                                            # it moves on
    asyncio.run(TransportAgent._held_up(agent))
    asyncio.run(TransportAgent._held_up(agent))
    assert said == [("u1", True), ("u1", False)]
    stations[1] = "Filling2"                                    # held up again, its leg then ended
    asyncio.run(TransportAgent._held_up(agent))
    agent.legs.clear()
    asyncio.run(TransportAgent._held_up(agent))
    assert agent.held == set() and said[-1] == ("u1", True)
