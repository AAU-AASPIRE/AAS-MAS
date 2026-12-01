"""Choosing stations by position (plan-planar-test.md, section 4), on the baby line around the lab's 3 x 4
table in simulated time: the policies compared on two filling stations, the look-ahead over the horizon,
the unit's moves, the choice journaled with every candidate, a station moved during a batch."""
import asyncio
from collections import Counter

from aaspire_mas import Runtime, SimClock, run
from aaspire_mas import baby
from aaspire_mas.baby import RecipeProduct, Settings, Skill, Step
from aaspire_mas.protocols.events import RELOCATED
from aaspire_mas.protocols.travel import MANHATTAN, TravelModel
from aaspire_mas.trace import MemoryTracer


def lab_batch(layout: str, policy: str, units: int = 6, move=None):
    async def main():
        async with Runtime(tracer=MemoryTracer()) as runtime:
            skills, poses, steps, settings = baby.lab(layout, policy=policy)
            line = await baby.start(resources=skills, stations=poses)
            t0 = runtime.clock.now()
            batch = await baby.order(line, units, wip=3, steps=steps, settings=settings)
            if move is not None:
                await move(line, runtime)
            await batch.done.wait()
            return line, batch, t0, runtime.tracer
    return run(main(), SimClock())


def fills(batch) -> Counter:
    return Counter(d.resource for u in batch.units for d in u.history if d.step == "fill" and d.outcome == "done")


def finished(batch, t0) -> float:
    return max(u.moves[-1].end for u in batch.units) - t0


def test_the_earliest_finish_uses_both_fillers_where_the_nearest_queues_at_one():
    line, best, t0, _ = lab_batch("asymmetric", "earliest-finish")
    _, near, n0, _ = lab_batch("asymmetric", "nearest")
    assert all(u.complete for u in best.units + near.units)
    assert set(fills(best)) == {"filler-1", "filler-2"} and fills(near) == {"filler-1": 6}
    assert finished(best, t0) < finished(near, n0) - 5.0          # the far filler is worth the travel
    for resource in line.resources.values():                      # a station runs one step at a time
        runs = sorted(resource.runs, key=lambda r: r.start)
        assert all(a.end <= b.start + 1e-9 for a, b in zip(runs, runs[1:]))


def test_with_the_fillers_as_far_the_policies_come_out_even():
    _, best, t0, _ = lab_batch("symmetric", "earliest-finish")
    _, near, n0, _ = lab_batch("symmetric", "nearest")
    assert abs(finished(best, t0) - finished(near, n0)) < 1e-6 and set(fills(best)) == {"filler-1", "filler-2"}


def test_a_unit_looks_ahead_to_the_station_after_the_filler():
    """Two fillers as far from the entry and as fast; the one nearer the stoppering wins over the horizon,
    and only by name (a tie) when the unit looks one step ahead."""
    stations = {"filler-a": [Skill("Fill", 8.0)], "filler-z": [Skill("Fill", 8.0)], "stopper": [Skill("Stopper", 3.0)]}
    poses = {"filler-a": (660.0, 480.0, -90.0), "filler-z": (60.0, 480.0, 90.0), "stopper": (120.0, 900.0, 0.0)}
    steps = [Step("fill", "Fill", 8.0), Step("stopper", "Stopper", 3.0, ("fill",))]

    async def main(horizon):
        async with Runtime(tracer=MemoryTracer()):
            await baby.start(resources=stations, stations=poses)
            unit = RecipeProduct("vial-1", steps, Settings(horizon=horizon, travel=TravelModel(MANHATTAN),
                                                          enter=(360.0, 60.0, 0.0)))
            await unit.start()
            await unit.finished.wait()
            return unit
    ahead, one = run(main(3), SimClock()), run(main(0), SimClock())
    assert [d.resource for d in ahead.history] == ["filler-z", "stopper"]
    assert [d.resource for d in one.history] == ["filler-a", "stopper"]
    assert sum(m.distance for m in ahead.moves) < sum(m.distance for m in one.moves)


def test_the_unit_moves_station_to_station_and_its_choice_is_journaled_with_every_candidate():
    _, batch, t0, tracer = lab_batch("asymmetric", "earliest-finish", units=1)
    unit = batch.units[0]
    travel = TravelModel(MANHATTAN)
    poses = baby.LAB["asymmetric"]
    assert [m.to for m in unit.moves] == ["filler-1", "stopper", "capper", "exit"]
    assert unit.moves[0].distance == travel.distance(poses["enter"], poses["filler-1"])
    assert unit.history[0].start >= unit.moves[0].end                   # there before it starts
    choice = tracer.where(agent="vial-1", kind="decision", what="next step")[0]
    assert "earliest-finish" in choice["criteria"] and len(choice["plan"]) == 3
    candidates = {c["agent"]: c for c in choice["alternatives"]}
    assert set(candidates) == {"filler-1", "filler-2"}
    assert candidates["filler-2"]["distance"] > candidates["filler-1"]["distance"]
    assert {"arrival", "start", "finish", "distance", "load"} <= set(candidates["filler-1"])


def test_a_station_moved_during_the_batch_is_announced_and_the_units_go_to_where_it_is_now():
    moved_to = (60.0, 360.0, 90.0)
    seen = []

    async def move(line, runtime):
        events = await line.supervisor.events.subscribe(RELOCATED)
        await asyncio.sleep(10)
        assert await line.resources["filler-2"].relocate(moved_to)
        seen.append(await events.get(1.0))
        interface = await runtime.transport.latest("agent/filler-2/interface")
        seen.append(interface)
        await events.close()
    line, batch, t0, tracer = lab_batch("asymmetric", "earliest-finish", move=move)
    event, interface = seen
    assert event is not None and event.source == "filler-2" and line.resources["filler-2"].station == moved_to
    import json
    assert json.loads(interface[0].payload)["station"] == list(moved_to)
    later = [m for u in batch.units for m in u.moves if m.to == "filler-2" and m.start > t0 + 10]
    enter = baby.LAB["asymmetric"]["enter"]                       # from the entry to where it stands now
    assert later and all(m.distance == TravelModel(MANHATTAN).distance(enter, moved_to) for m in later)
    assert all(u.complete for u in batch.units)
