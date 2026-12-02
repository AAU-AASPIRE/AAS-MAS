"""A centralized baseline for the negotiated line on the planar table: no agents, no bookings, no queue
rules. One planner knows every vial's recipe and plans the whole batch up front in space and time
(planar-controller's SIPP, ``planar.planned``), trip by trip in the vials' order: each trip (load at the
Infeed, fill, stopper, cap, inspect, unload at the Outfeed, back to the shuttle's own place by the Infeed)
routed around every trip planned before it, its filler the one that gets it done first; vial v on shuttle
v % n. With ``--tries`` more, random swaps in the vials' order are planned too and the shortest kept. The
plan is then driven on the simulated table by the executor (by dependencies, as the windowed planner's
routes are), and measured as ``planned_bench`` measures the line (the makespan: the last step's end).

    python -m aaspire_mas.baby.central_bench [--table sim-full-turnaware] [--shuttles 6] [--vials 12]
                                             [--tries 30] [--speed 0.5]

What it showed (the design log, 2 Dec): a few per cent shorter than the agents, at 0.5 m/s; at 1 m/s
no shorter. The line is bound by the shuttles' round trips, not by how they are planned.
"""
import argparse
import math
import random
import time

import aaspire_mas.baby.planar_port  # noqa: F401  (finds planar-controller)
from aaspire_mas.baby import planned_bench as pb, planned_line as pl
from planar.planned import INF, Executor, Planner, Request, Reservations, RouteGraph, Step, Timeline, Timing, Visit

RECIPE = [("Infeed", 2.0), ("Fill", 8.0), ("Stoppering", 3.0), ("Capping", 3.0), ("Inspection", 2.0), ("Outfeed", 2.0)]
FILLERS = ("Filling", "Filling2")


class Central:
    def __init__(self, table, shuttles, vials, speed=0.5):
        self.table, self.shuttles, self.vials = table, shuttles, vials
        self.timing = Timing(speed=speed, accel=4.0 * speed)      # (the port's: 0.5 m/s, 2 m/s^2)
        self.spec = pl.routes(table)
        self.graph = g = RouteGraph(pl.layout(table), self.spec)
        readings = pb.driver_for(table, shuttles, 1.0).read()
        self.starts = {x: (g.place_at(r.x, r.y), math.degrees(r.rz)) for x, r in readings.items()}
        self.xids = sorted(self.starts)            # 1 on the Infeed's dock, the others in its queue
        inf = g.stations["Infeed"]
        # each shuttle's own place between trips: where it stands at first in the Infeed's queue, but for
        # the one on the dock and the one next to it (reached only through the dock): a free place of the
        # queue, else a buffer
        free = [p for p in inf.queue if p not in {s[0] for s in self.starts.values()}] + \
            [g.place_at(b[0] / 1000, b[1] / 1000) for b in self.spec.get("buffers", [])]
        self.home = {x: self.starts[x][0] if self.starts[x][0] not in (inf.dock, inf.queue[0]) else free.pop(0)
                     for x in self.xids}

    def plan(self, order):
        """The vials in ``order``: (makespan, {xid: Timeline}, {vial: filler}), or None if a trip could not
        be routed."""
        g = self.graph
        planner = Planner(g, self.timing, node_limit=50_000)
        res = Reservations(planner.margin)
        at = {x: (self.starts[x][0], self.starts[x][1], 0.0) for x in self.xids}    # where, turned, from when
        steps = {x: [] for x in self.xids}
        for x in self.xids:
            res.add(x, g.places[self.starts[x][0]].cells, 0.0, INF, static=True)
        chosen, inspected = {}, []
        for v in order:
            x = self.xids[v % len(self.xids)]
            place, rz, t0 = at[x]
            res.drop_static(x)
            best = None
            for filler in FILLERS:
                visits = [Visit(filler if s == "Fill" else s, d, 0.0, hold=False) for s, d in RECIPE]
                tl = planner._route(Request(x, 0, place, rz, visits, end="Infeed", t0=t0), res, self.home[x])
                if tl is not None and (best is None or tl.end < best[1].end):
                    best = (filler, tl)
            if best is None:
                return None
            filler, tl = best
            chosen[v] = filler
            trip, last = tl.steps[:-1], tl.steps[-1]       # (its stay at the end: until its next trip)
            res.add_timeline(Timeline(x, 0, trip))
            res.add(x, last.cells, last.t0, INF, static=True)
            steps[x] += trip
            at[x] = (last.to, last.rz, last.t0)
            inspected += [end for visit, _, _, end in tl.visits() if visit.station == "Inspection"]
        timelines = {x: Timeline(x, 0, steps[x] + [Step("stay", p, p, t0, INF, rz, g.places[p].cells)])
                     for x, (p, rz, t0) in at.items()}
        return max(inspected), timelines, chosen

    def search(self, tries, seed=1):
        """The vials in order, then random swaps of the best order so far: (makespan, order, timelines)."""
        rnd = random.Random(seed)
        order = list(range(self.vials))
        found = self.plan(order)
        if found is None:
            raise SystemExit("the vials in order could not all be routed")
        best = (found[0], order, found[1])
        for _ in range(1, tries):
            o = list(best[1])
            for _ in range(rnd.randint(1, 2)):
                i, j = rnd.sample(range(self.vials), 2)
                o[i], o[j] = o[j], o[i]
            found = self.plan(o)
            if found is not None and found[0] < best[0]:
                best = (found[0], o, found[1])
        return best

    def drive(self, timelines, limit=600.0, tick=0.05):
        """The plan driven on the simulated table, the executor ticked every ``tick`` s (the transport
        agent's period): {makespan (None: not all inspected), home, motions, metres, collisions}."""
        driver = pb.driver_for(self.table, self.shuttles, 1.0)
        events = []
        ex = Executor(self.graph, driver, self.timing, lambda now, x, what, d="": events.append((now, x, what, d)))
        ex.load(timelines, 0.0)
        t, metres = 0.0, 0.0
        last = {x: (r.x, r.y) for x, r in driver.read().items()}
        while t < limit:
            t += tick
            driver.advance(t)
            ex.tick(t)
            for x, r in driver.read().items():
                metres += math.dist(last[x], (r.x, r.y))
                last[x] = (r.x, r.y)
            if all(tr.k >= len(tr.timeline.steps) - 1 and not tr.running for tr in ex.tracks.values()):
                break
        left = [e[0] for e in events if e[2] == "left" and e[3] == "Inspection"]
        return {"makespan": max(left) if len(left) == self.vials else None, "home": t,
                "motions": sum(1 for c in driver.commands if c[2] in ("move", "blend")), "metres": metres,
                "collisions": len(driver.collisions)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--table", default="sim-full-turnaware")
    ap.add_argument("--shuttles", type=int, default=6)
    ap.add_argument("--vials", type=int, default=12)
    ap.add_argument("--tries", type=int, default=30)
    ap.add_argument("--speed", type=float, default=0.5, help="m/s (the acceleration 4 times that, per s)")
    a = ap.parse_args()
    c = Central(a.table, a.shuttles, a.vials, a.speed)
    t = time.perf_counter()
    planned, order, timelines = c.search(a.tries)
    d = c.drive(timelines)
    print(f"{a.table}: {a.shuttles} shuttles, {a.vials} vials, {a.speed} m/s, centralized ({a.tries} plans, "
          f"{time.perf_counter() - t:.0f} s): planned {planned:.1f} s, driven "
          f"{'-' if d['makespan'] is None else round(d['makespan'], 1)} s, all home {d['home']:.1f} s, "
          f"{d['motions']} motions, {d['metres']:.1f} m, {d['collisions']} collisions")


if __name__ == "__main__":
    main()
