"""The golden batch: the best the line on the planar table can do, bracketed from both sides.

* **A lower bound, proven.** The batch as a scheduling problem, solved exactly (OR-Tools' CP-SAT): which
  shuttle carries which vial and in which order, each vial's filler, and when every step starts.
  * Each station does one step at a time.
  * A shuttle does one trip at a time: load at the Infeed, fill, stopper, cap, inspect, unload at the
    Outfeed, back to the Infeed.
  * Between two steps a shuttle needs at least its travel time alone on the table: the route graph's
    quickest, turns included (``planar.planned``'s search with nobody else there). Where a station has
    no turn of its own (the Infeed, the Outfeed) the way it is turned there depends on how it came: so
    the stretch from the Inspection through the Outfeed and the Infeed to the filler, and from where a
    shuttle stands at first through the Infeed to the filler, are bounded as a whole too.
  * At a dock one shuttle's step ends and the next one's starts at least a move off, the margin and a
    move on apart (one slot each way: the planner's model of a dock handed over).

  Left out: shuttles getting in each other's way on the way. So no run on the table, however
  planned, can finish sooner than this bound. (Under the planner's motion model; the simulated table
  drives the same moves.)
* **The golden batch.** That schedule planned on the table without collisions: the trips in the order
  they are loaded, each routed in space and time (SIPP) around the ones before it, its steps not
  started before the schedule says, on from the Outfeed straight into the shuttle's next trip (home to
  its own place by the Infeed after its last); then driven by the dependency executor on the simulated
  table.
  Its makespan minus the bound is the most it can be off the true optimum.

    python -m aaspire_mas.baby.golden_batch [--table sim-full-turnaware] [--shuttles 6] [--vials 12]
                                            [--speed 0.5] [--seconds 120] [--gap 0 0.5 1] [--slack 1 1.15 1.3]
                                            [--infeed 0] [--tick 0.05]

What it showed (the design log, 2 Dec): 3 shuttles, 6 vials: bound 66.8 s, golden batch 70.7 s driven
(the agents 75.7 s). 6 shuttles, 12 vials: bound 80.5 s, but the schedule planned on the table loses
about 10 s to the shuttles getting in each other's way (93.5 s driven, as the agents): the optimum lies
between, not found.

Needs ``ortools`` (``pip install ortools``). The schedule planned on the table is made a little looser than
the bound's, the driven best kept: ``--gap`` s more between two shuttles at a dock, ``--slack`` times the
travel times, ``--infeed`` s more at the Infeed's dock; ``--tick``: the executor's period when driven (the
transport agent's, 50 ms: a finer one drives the same plan about 2 s quicker).
"""
import argparse
import math
import time

import aaspire_mas.baby.planar_port  # noqa: F401  (finds planar-controller)
from aaspire_mas.baby import planned_bench as pb, planned_line as pl
from aaspire_mas.baby.central_bench import RECIPE, FILLERS
from planar.planned import (HEADINGS, INF, Planner, Request, Reservations, RouteGraph, Step, Timeline,
                            Timing, Visit)

UNIT = 0.1          # the schedule's time unit, s


class Golden:
    def __init__(self, table, shuttles, vials, speed=0.5):
        self.table, self.shuttles, self.vials = table, shuttles, vials
        self.timing = Timing(speed=speed, accel=4.0 * speed)
        self.spec = pl.routes(table)
        self.graph = g = RouteGraph(pl.layout(table), self.spec)
        readings = pb.driver_for(table, shuttles, 1.0).read()
        self.starts = {x: (g.place_at(r.x, r.y), math.degrees(r.rz)) for x, r in readings.items()}
        self.xids = sorted(self.starts)
        inf = g.stations["Infeed"]
        free = [p for p in inf.queue if p not in {s[0] for s in self.starts.values()}] + \
            [g.place_at(b[0] / 1000, b[1] / 1000) for b in self.spec.get("buffers", [])]
        self.home = {x: self.starts[x][0] if self.starts[x][0] not in (inf.dock, inf.queue[0]) else free.pop(0)
                     for x in self.xids}
        self.stations = sorted({FILLERS[0], FILLERS[1]} | {s for s, _ in RECIPE if s != "Fill"})

    # travel times, alone on the table ------------------------------------------------------------

    def _alone(self, place, rz, station):
        """The quickest time from ``place`` (turned ``rz``, at rest) to the start of a step at ``station``."""
        planner = Planner(self.graph, self.timing, node_limit=200_000)
        req = Request(0, 0, place, rz, [Visit(station, 0.0, 0.0, hold=False)], end=None, t0=0.0)
        tl = planner._route(req, Reservations(planner.margin), None)
        if tl is None:
            return INF
        return min(start for _, _, start, _ in tl.visits())

    def chain(self, place, rz, stations):
        """The quickest time from ``place`` (turned ``rz``) through ``stations`` (no time at any) to the
        start at the last."""
        planner = Planner(self.graph, self.timing, node_limit=400_000)
        req = Request(0, 0, place, rz, [Visit(s, 0.0, 0.0, hold=False) for s in stations], end=None, t0=0.0)
        tl = planner._route(req, Reservations(planner.margin), None)
        return INF if tl is None else max(start for _, _, start, _ in tl.visits())

    def chains(self):
        """{name: s}: Inspection > Outfeed > Infeed, Inspection > Outfeed > Infeed > each filler, and from
        each shuttle's place at first > Infeed > each filler."""
        insp = self.graph.stations["Inspection"]
        out = {"back": self.chain(insp.dock, insp.rz, ["Outfeed", "Infeed"])}
        for f in FILLERS:
            out["back", f] = self.chain(insp.dock, insp.rz, ["Outfeed", "Infeed", f])
            for x, (p, rz) in self.starts.items():
                out["first", x, f] = self.chain(p, rz, ["Infeed", f])
        return out

    def handover(self):
        """The least time between two shuttles' steps at a dock: the one there moves off (a slot, from
        rest), the margin, the next moves on (a slot, at speed)."""
        from planar.planned import MARGIN_S
        return self.timing.move(0.12, from_rest=True) + MARGIN_S + self.timing.move(0.12, from_rest=False)

    def travel(self):
        """{(from, to): s} between the stations (from a dock turned as its station, or any way for a
        station with no turn: the quickest of the four), and {xid: s} from each shuttle to the Infeed."""
        g = self.graph
        t = {}
        for a in self.stations:
            st = g.stations[a]
            turns = [st.rz] if st.rz is not None else HEADINGS
            for b in self.stations:
                if a != b:
                    t[a, b] = min(self._alone(st.dock, rz, b) for rz in turns)
        first = {x: self._alone(p, rz, "Infeed") for x, (p, rz) in self.starts.items()}
        return t, first

    # the schedule, exactly ------------------------------------------------------------------------

    def schedule(self, travel, first, chains, seconds=120.0, gap=0.0, slack=1.0, infeed=0.0, bound=False):
        """The batch scheduled with the least makespan. ``bound``: times rounded down, nothing more (a lower
        bound). Else, a schedule to be planned on the table: times rounded up and multiplied by ``slack``,
        ``gap`` s more between two at a dock (``infeed`` s more again at the Infeed's, where the one leaving
        turns to its filler close by as the next comes in), and the shuttles' first trips loaded in the order they stand
        in the Infeed's queue (none driving round the ones ahead). (makespan s, proven lower bound s,
        optimal?, [{vial, shuttle, filler, starts: {station: s}}])."""
        from ortools.sat.python import cp_model
        rnd = (math.floor if bound else math.ceil)
        f = 1.0 if bound else slack
        tau = {k: int(rnd(f * v / UNIT)) for k, v in travel.items()}
        tau0 = {x: int(rnd(f * v / UNIT)) for x, v in first.items()}
        chain = {k: int(rnd(f * v / UNIT)) for k, v in chains.items()}
        gap_u = int(rnd((self.handover() + (0.0 if bound else gap)) / UNIT))
        extra = {st: 0 for st in self.stations}
        if not bound:
            extra["Infeed"] = int(math.ceil(infeed / UNIT))
        dur = {s: int(round(d / UNIT)) for s, d in RECIPE}
        horizon = int(400 / UNIT)
        m = cp_model.CpModel()
        at = {st: [] for st in self.stations}          # the station's intervals (with the gap)
        trips = {x: [] for x in self.xids}
        ends = []
        loads = []
        back = tau["Outfeed", "Infeed"]
        for v in range(self.vials):
            start, end = {}, {}
            for s, _ in RECIPE:
                if s == "Fill":
                    continue
                start[s] = m.NewIntVar(0, horizon, f"s{v}{s}")
                end[s] = start[s] + dur[s]
                g_s = gap_u + extra[s]
                at[s].append(m.NewIntervalVar(start[s], dur[s] + g_s, end[s] + g_s, f"i{v}{s}"))
            fs = m.NewIntVar(0, horizon, f"s{v}Fill")
            use = {f: m.NewBoolVar(f"u{v}{f}") for f in FILLERS}
            m.AddExactlyOne(use.values())
            for f in FILLERS:
                at[f].append(m.NewOptionalIntervalVar(fs, dur["Fill"] + gap_u, fs + dur["Fill"] + gap_u, use[f],
                                                      f"i{v}{f}"))
                m.Add(fs >= end["Infeed"] + tau["Infeed", f]).OnlyEnforceIf(use[f])
                m.Add(start["Stoppering"] >= fs + dur["Fill"] + tau[f, "Stoppering"]).OnlyEnforceIf(use[f])
            for a, b in (("Stoppering", "Capping"), ("Capping", "Inspection"), ("Inspection", "Outfeed")):
                m.Add(start[b] >= end[a] + tau[a, b])
            carry = {x: m.NewBoolVar(f"c{v}{x}") for x in self.xids}
            m.AddExactlyOne(carry.values())
            if not bound and v < len(self.xids):  # (the shuttles are numbered in the queue's order)
                m.Add(carry[self.xids[v]] == 1)
            for x in self.xids:
                tend = end["Outfeed"] + back
                trips[x].append(m.NewOptionalIntervalVar(start["Infeed"], m.NewIntVar(0, horizon, f"d{v}{x}"),
                                                         tend, carry[x], f"t{v}{x}"))
                m.Add(start["Infeed"] >= tau0[x]).OnlyEnforceIf(carry[x])
            for x in self.xids:
                for f in FILLERS:                  # from where it stands at first, as a whole
                    m.Add(fs >= chain["first", x, f] + dur["Infeed"]).OnlyEnforceIf([carry[x], use[f]])
            ends.append(end["Inspection"])
            loads.append(start["Infeed"])
            self._vars = getattr(self, "_vars", {})
            self._vars[v] = (start, fs, use, carry)
        for v in range(self.vials):                # a trip after another on the same shuttle, as a whole
            start, fs, use, carry = self._vars[v]
            for u in range(v):
                su, _, _, cu = self._vars[u]
                done = su["Inspection"] + dur["Inspection"] + dur["Outfeed"]
                for x in self.xids:
                    both = [cu[x], carry[x]]
                    m.Add(start["Infeed"] >= done + chain["back"]).OnlyEnforceIf(both)
                    for f in FILLERS:
                        m.Add(fs >= done + chain["back", f] + dur["Infeed"]).OnlyEnforceIf(both + [use[f]])
        for st, ivs in at.items():
            m.AddNoOverlap(ivs)
        for x, ivs in trips.items():
            m.AddNoOverlap(ivs)
        for v in range(self.vials - 1):            # the vials are alike: loaded in their order
            m.Add(loads[v] <= loads[v + 1])
        makespan = m.NewIntVar(0, horizon, "makespan")
        m.AddMaxEquality(makespan, ends)
        m.Minimize(makespan)
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = seconds
        solver.parameters.num_workers = 8
        status = solver.Solve(m)
        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            raise SystemExit(f"no schedule found ({solver.StatusName(status)})")
        plan = []
        for v in range(self.vials):
            start, fs, use, carry = self._vars[v]
            filler = next(f for f in FILLERS if solver.Value(use[f]))
            starts = {s: solver.Value(var) * UNIT for s, var in start.items()}
            starts[filler] = solver.Value(fs) * UNIT
            plan.append({"vial": v, "shuttle": next(x for x in self.xids if solver.Value(carry[x])),
                         "filler": filler, "starts": starts})
        self._vars = {}
        return (solver.ObjectiveValue() * UNIT, solver.BestObjectiveBound() * UNIT,
                status == cp_model.OPTIMAL, plan)

    # the schedule on the table ----------------------------------------------------------------------

    def realize(self, plan, leave=1.0):
        """The schedule's trips routed in space and time, in the order they are loaded, each around the ones
        before it, its steps not started before the schedule's times. A shuttle's trip ends on the Outfeed's
        dock, held ``leave`` s after its step there for its next trip to start from (planned later, around
        the trips planned in between); after its last trip, home to its own place by the Infeed.
        (makespan planned, {xid: Timeline}) or None."""
        g = self.graph
        planner = Planner(g, self.timing, node_limit=200_000)
        res = Reservations(planner.margin)
        at = {x: (self.starts[x][0], self.starts[x][1], 0.0) for x in self.xids}
        steps = {x: [] for x in self.xids}
        for x in self.xids:
            res.add(x, g.places[self.starts[x][0]].cells, 0.0, INF, static=True)
        inspected = []
        trips = sorted(plan, key=lambda p: p["starts"]["Infeed"])
        for k, trip in enumerate(trips):
            x = trip["shuttle"]
            more = any(t["shuttle"] == x for t in trips[k + 1:])
            place, rz, t0 = at[x]
            res.drop_static(x)
            visits = []
            for s, d in RECIPE:
                station = trip["filler"] if s == "Fill" else s
                visits.append(Visit(station, d, trip["starts"][station], hold=False))
            if more:
                tl = planner._route(Request(x, 0, place, rz, visits, end=None, t0=t0), res, None, open_end=True)
            else:
                tl = planner._route(Request(x, 0, place, rz, visits, end="Infeed", t0=t0), res, self.home[x])
            if tl is None:
                return None
            body, last = tl.steps[:-1], tl.steps[-1]
            res.add_timeline(Timeline(x, 0, body))
            res.add(x, last.cells, last.t0, last.t0 + leave if more else INF, static=True)
            steps[x] += body
            at[x] = (last.to, last.rz, last.t0)
            inspected += [end for visit, _, _, end in tl.visits() if visit.station == "Inspection"]
        timelines = {x: Timeline(x, 0, steps[x] + [Step("stay", p, p, t0, INF, rz, g.places[p].cells)])
                     for x, (p, rz, t0) in at.items()}
        return max(inspected), timelines

    def drive(self, timelines, limit=600.0, tick=0.05):
        from aaspire_mas.baby.central_bench import Central
        c = Central.__new__(Central)
        c.table, c.shuttles, c.vials, c.graph, c.timing = self.table, self.shuttles, self.vials, self.graph, self.timing
        return Central.drive(c, timelines, limit, tick)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--table", default="sim-full-turnaware")
    ap.add_argument("--shuttles", type=int, default=6)
    ap.add_argument("--vials", type=int, default=12)
    ap.add_argument("--speed", type=float, default=0.5)
    ap.add_argument("--seconds", type=float, default=120.0, help="the solver's time for each schedule")
    ap.add_argument("--tick", type=float, default=0.05, help="s between the executor's ticks when driven")
    ap.add_argument("--gap", type=float, nargs="*", default=[0.0, 0.5, 1.0],
                    help="gaps at a dock to plan the table with (the best driven kept)")
    ap.add_argument("--slack", type=float, nargs="*", default=[1.0, 1.15, 1.3],
                    help="travel times multiplied by these to plan the table with (the best driven kept)")
    ap.add_argument("--infeed", type=float, nargs="*", default=[0.0],
                    help="s more between two at the Infeed's dock to plan the table with (the best driven kept)")
    a = ap.parse_args()
    gb = Golden(a.table, a.shuttles, a.vials, a.speed)
    t = time.perf_counter()
    travel, first = gb.travel()
    print(f"travel times alone ({time.perf_counter() - t:.1f} s): " +
          ", ".join(f"{p}>{q} {s:.1f}" for (p, q), s in sorted(travel.items()) if (p, q) in
                    {("Infeed", "Filling"), ("Infeed", "Filling2"), ("Filling", "Stoppering"),
                     ("Filling2", "Stoppering"), ("Stoppering", "Capping"), ("Capping", "Inspection"),
                     ("Inspection", "Outfeed"), ("Outfeed", "Infeed")}), flush=True)
    t = time.perf_counter()
    t = time.perf_counter()
    chains = gb.chains()
    print(f"stretches alone ({time.perf_counter() - t:.1f} s): Inspection>Outfeed>Infeed {chains['back']:.1f}, "
          f">Filling {chains['back', 'Filling']:.1f}, >Filling2 {chains['back', 'Filling2']:.1f}; "
          f"handover at a dock {gb.handover():.2f}", flush=True)
    t = time.perf_counter()
    lb, proven, optimal, _ = gb.schedule(travel, first, chains, a.seconds, bound=True)
    print(f"lower bound: {proven:.1f} s ({'optimal' if optimal else f'best found {lb:.1f} s'}, "
          f"{time.perf_counter() - t:.0f} s)", flush=True)
    best = None
    for gap, slack, infeed in [(g, f, i) for f in a.slack for g in a.gap for i in a.infeed]:
        ms, _, opt, plan = gb.schedule(travel, first, chains, a.seconds, gap=gap, slack=slack, infeed=infeed)
        found = gb.realize(plan)
        if found is None:
            print(f"  gap {gap} s, slack {slack}, Infeed +{infeed} s: schedule {ms:.1f} s, not routed on the table", flush=True)
            continue
        planned, timelines = found
        d = gb.drive(timelines, tick=a.tick)
        print(f"  gap {gap} s, slack {slack}, Infeed +{infeed} s: schedule {ms:.1f} s{'' if opt else ' (not proven)'}, planned on the table "
              f"{planned:.1f} s, driven {'-' if d['makespan'] is None else round(d['makespan'], 1)} s, "
              f"{d['motions']} motions, {d['metres']:.1f} m, {d['collisions']} collisions", flush=True)
        if d["makespan"] is not None and d["collisions"] == 0 and (best is None or d["makespan"] < best[0]):
            best = (d["makespan"], planned, f"gap {gap} s, slack {slack}, Infeed +{infeed} s")
    if best:
        print(f"golden batch: driven {best[0]:.1f} s (planned {best[1]:.1f} s; {best[2]}); bound {proven:.1f} s: at most "
              f"{best[0] - proven:.1f} s ({100 * (best[0] - proven) / proven:.0f}%) off the optimum")


if __name__ == "__main__":
    main()
