"""The negotiated line on the planar table, in simulated time, over a set of scenarios (the lab's table and
the simulator's; 6 and 9 units on 3 shuttles; shuttles as fast as planned and 1.5 times slower; a filler
failing): each run 5 times (the units' ids break priority ties), one line of means each. How the transport
agent's refinements were judged (the design log, 1 Dec).

    python -m aaspire_mas.baby.planned_bench [label]       # appends to planned-bench.jsonl
    BENCH_MOTION='{"speed": 1.0, "accel": 4.0}' python -m aaspire_mas.baby.planned_bench fast

Measures: makespan; mean flow time; how long a filled vial waits open; metres travelled; seconds shuttles
wait with stations still to go, and of it standing on a station's dock; faults recovered (obstacle stops).
"""
import asyncio
import json
import math
import statistics
import sys
import time

from aaspire_mas import Runtime, SimClock, run
from aaspire_mas.baby import order
from aaspire_mas.baby import planned_line as pl
from aaspire_mas.trace import MemoryTracer
import aaspire_mas.baby.planar_port  # noqa: F401  (finds planar-controller)
from planar.sim_driver import SimDriver, _travel_time

SCENARIOS = [  # (table, units, shuttles, slow, fail_fill)
    ("lab", 6, 3, 1.0, 0), ("lab", 9, 3, 1.0, 0), ("lab", 6, 3, 1.5, 0),
    ("sim", 6, 3, 1.0, 0), ("sim", 9, 3, 1.0, 0), ("sim", 6, 3, 1.5, 0),
    ("sim", 6, 3, 1.0, 2),
]


def driver_for(table, shuttles, slow):
    spec = pl.routes(table)
    inf = spec["stations"]["Infeed"]
    places = [inf["dock"][:2]] + inf.get("queue", [])
    poses = {k + 1: (p[0] / 1000, p[1] / 1000, 0.0) for k, p in enumerate(places[:shuttles])}

    class Slow(SimDriver):
        def move(self, xid, x, y, speed, accel):
            xb = self.xbots[xid]
            d = math.hypot(x - xb.x, y - xb.y)
            super().move(xid, x, y, speed / slow, accel / slow ** 2)
            return _travel_time(d, speed, accel)       # says the time the plan would (as the PMC's driver)
    return Slow(pl.layout(table), poses, turn_speed=3.0 / slow, turn_accel=10.0 / slow ** 2)


async def scenario(table, units, shuttles, slow, fail_fill):
    async with Runtime(tracer=MemoryTracer()) as runtime:
        driver = driver_for(table, shuttles, slow)
        import os
        opts = json.loads(os.environ.get('BENCH_MOTION', '{}'))
        planned = await pl.start_planned(table, shuttles, driver, motion_options=opts)
        if fail_fill:
            planned.line.resources["filler-1"].skills["Fill"].fails = fail_fill
        port = planned.port
        t0 = runtime.clock.now()
        batch = await order(planned.line, units, wip=shuttles, steps=planned.steps, settings=planned.settings)
        travelled = {x: 0.0 for x in port.shuttles}
        last = {x: (r.x, r.y) for x, r in driver.read().items()}

        async def sample():
            while True:
                await runtime.clock.sleep(0.1)
                for x, r in driver.read().items():
                    travelled[x] += math.dist(last[x], (r.x, r.y))
                    last[x] = (r.x, r.y)
        task = asyncio.ensure_future(sample())
        stalled = False
        try:
            await asyncio.wait_for(batch.done.wait(), 900)
        except asyncio.TimeoutError:
            stalled = True
        home = None
        for _ in range(600):
            if all(port.idle(x) for x in port.shuttles):
                home = runtime.clock.now() - t0
                break
            await runtime.clock.sleep(0.5)
        task.cancel()
        m = pl.measures(batch, t0, planned.transport.loaded_at)
        events = getattr(port, "events", [])
        return {"complete": sum(u.complete for u in batch.units), "units": units, "stalled": stalled,
                "makespan": m.get("makespan", 0.0), "flow": m.get("flow", 0.0),
                "filled_open": m.get("waiting filled open", 0.0), "filled_open_max": m.get("waiting filled open max", 0.0),
                "metres": sum(travelled.values()), "home": home,
                "faults": sum(1 for e in events if e[2] in ("stopped", "fault", "refused")),
                "collisions": len(driver.collisions),
                "waited": sum(getattr(port, "waited", {}).values()), "blocking": sum(getattr(port, "blocking", {}).values())}


REPEATS = 5
KEYS = ("makespan", "flow", "filled_open", "metres", "waited", "blocking", "faults")


def main():
    label = sys.argv[1] if len(sys.argv) > 1 else "run"
    rows, clean, total = [], 0, 0
    for sc in SCENARIOS:
        runs = [run(scenario(*sc), SimClock()) for _ in range(REPEATS)]
        total += len(runs)
        good = [r for r in runs if not r["stalled"] and r["complete"] == r["units"] and r["home"] is not None]
        clean += len(good)
        mean = {k: statistics.mean(r[k] for r in runs) for k in KEYS}
        rows.append((sc, mean, len(good)))
        table, units, shuttles, slow, fail = sc
        print(f"{label:10} {table:3} {units}u slow {slow:.1f} fail {fail}: clean {len(good)}/{len(runs)} "
              f"makespan {mean['makespan']:6.1f} flow {mean['flow']:5.1f} filled-open {mean['filled_open']:4.1f} "
              f"{mean['metres']:5.1f} m wait {mean['waited']:5.1f} block {mean['blocking']:5.1f} faults {mean['faults']:4.1f}",
              flush=True)
    print(f"{label:10} TOTAL clean {clean}/{total}; makespan {sum(m['makespan'] for _, m, _ in rows):.1f}; "
          f"metres {sum(m['metres'] for _, m, _ in rows):.1f}; wait {sum(m['waited'] for _, m, _ in rows):.1f}; "
          f"block {sum(m['blocking'] for _, m, _ in rows):.1f}; filled-open {statistics.mean(m['filled_open'] for _, m, _ in rows):.2f}",
          flush=True)
    with open("planned-bench.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"label": label, "rows": [[list(sc), m, g] for sc, m, g in rows]}) + chr(10))


if __name__ == "__main__":
    main()
