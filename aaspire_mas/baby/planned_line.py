"""The baby line carried by the planar table in planned mode: the product agents negotiate their stations
with the resource agents (quotes, bookings by priority), the transport agent has the table route their
shuttles (planar-controller's ``planar.planned``, in this process), and each unit is carried from station
to station on its shuttle.

    python -m aaspire_mas.baby.planned_line --units 6 --shuttles 3              # the lab's table, simulated
    python -m aaspire_mas.baby.planned_line --priority slack                    # the rule to compare
    python -m aaspire_mas.baby.planned_line --table sim --driver pmc --units 6 --shuttles 3 --live
                                                     # on Planar Motor's simulator, in a window as it goes

To stop a live run cleanly (it disconnects from the PMC; killed, it would leave its connection open), create
a file named ``stop`` in its ``--out`` folder. It also stops by itself when nothing has moved on for two
minutes, or after 15 minutes.

With ``--driver pmc`` the line takes the route layout made for the table the PMC has (``--table auto``, the
default; a layout named for another table is refused): each layout says which table it is for (columns,
rows, missing flyways), and the PMC says which it has.

With ``--driver pmc`` the line runs on the agents' real clock and the table is Planar Motor's PMC (or its
simulator, ``--pmc-ip``); ``--live`` shows it in a window as it goes (planar-controller's
``tools/demo_planned.py`` draws it): the shuttles on the table, each one's way ahead, the stations'
timeline, and the log of the negotiations: each unit's choice of station (the policy, the offers it
chose from), giving way to a unit above, the table's times for its plan, docking, the step, go.

It prints each unit's times and the measures the priority rules are compared by: how long a vial is open,
how long it waits filled and open (from the end of its filling to the start of its stoppering), its flow
time, and the batch's makespan.
"""
from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import statistics
import sys

from aaspire_mas import Runtime, SimClock, run
from aaspire_mas.protocols.planning import OPEN
from aaspire_mas.protocols.travel import MANHATTAN, TravelModel
from aaspire_mas.supervisor import PERMANENT, Child
from aaspire_mas.trace import MemoryTracer

from . import LAB_INSPECT, LAB_SKILLS, LAB_STATES, LAB_VIAL, Settings, order, start
from .transport_agent import TransportAgent

# The resource agents and the table's stations they stand at (planar-controller config/routes/*.json).
AGENTS = {"filler-1": "Filling", "filler-2": "Filling2", "stopper": "Stoppering", "capper": "Capping",
          "inspector": "Inspection"}


def _routes_dir() -> Path:
    from .planar_port import RouteGraph  # noqa: F401  (finds planar-controller)
    import planar
    return Path(planar.__file__).resolve().parent.parent / "config" / "routes"


def routes(table: str) -> dict:
    """A route layout by name (planar-controller's ``config/routes/<name>.json``)."""
    return json.loads((_routes_dir() / f"{table}.json").read_text(encoding="utf-8"))


def layout(table: str):
    """The table a route layout is for (its ``table``)."""
    from planar.planned import layout_of
    return layout_of(routes(table))


def routes_for(found) -> str:
    """The route layout made for this table (a ``Layout``, as the PMC says it is): its name. ValueError
    if there is none, or more than one. A layout marked ``variant`` (a policy to compare) is taken only
    when it is named (``--table``)."""
    from planar.planned import table_of
    table = (found.cols, found.rows, frozenset(found.holes))
    names = sorted(p.stem for p in _routes_dir().glob("*.json")
                   if "table" in (spec := json.loads(p.read_text(encoding="utf-8"))) and table_of(spec) == table
                   and not spec.get("variant"))
    if len(names) != 1:
        missing = ", ".join(map(str, sorted(found.holes))) or "none"
        raise ValueError(f"{'no' if not names else 'more than one'} route layout for a table of {found.cols} x "
                         f"{found.rows} flyways (missing: {missing}){': ' + ', '.join(names) if names else ''}")
    return names[0]


def poses(spec: dict) -> dict[str, tuple[float, float, float]]:
    """Each station's dock as a pose (x, y, rz: mm, degrees; any orientation: 0)."""
    return {name: tuple(float(v or 0.0) for v in st["dock"]) for name, st in spec["stations"].items()}


def start_heading(spec: dict) -> float | None:
    """The way the shuttles face at the start (degrees): as the Infeed's dock wants them, where it says;
    else as the stations of the line's first step want them (the fillers': both 90), so the first trip needs
    no turn; None where they differ or say nothing."""
    infeed = spec["stations"].get("Infeed", {}).get("dock", [None, None, None])
    if len(infeed) > 2 and infeed[2] is not None:
        return float(infeed[2])
    skill = LAB_VIAL[0].skill
    stations = {AGENTS[a] for a, skills in LAB_SKILLS.items() if a in AGENTS and any(k.name == skill for k in skills)}
    rzs = {spec["stations"][s]["dock"][2] for s in stations if s in spec["stations"]}
    return float(rzs.pop()) if len(rzs) == 1 and None not in rzs else None


def arrange(driver, spec: dict, ids: list, settle_s: float = 90.0) -> None:
    """Before a live run, with the PMC's own auto routing: every shuttle turned to face the first station
    (``start_heading``), then all of them to the Infeed's dock and queue. The PMC turns a shuttle only on a
    flyway's centre: those to be turned are first brought, all together, each to a centre of its own."""
    import time
    from planar.planned import layout_of
    lay = layout_of(spec)

    def settle(limit):
        end = time.monotonic() + limit
        time.sleep(0.3)
        while time.monotonic() < end:
            r = driver.read()
            if all(r[i].state == "idle" for i in ids):
                return r
            bad = [i for i in ids if r[i].state in ("fault", "off")]
            if bad:
                raise SystemExit(f"shuttles {bad} in a fault while setting up: {[r[i].detail for i in bad]}")
            time.sleep(0.1)
        raise SystemExit("the shuttles did not come to rest while setting up")

    infeed = spec["stations"]["Infeed"]
    places = [infeed["dock"][:2]] + infeed.get("queue", [])
    if len(places) < len(ids):
        raise SystemExit(f"the Infeed's dock and queue hold {len(places)} shuttles; there are {len(ids)}")
    rz = start_heading(spec)
    r = driver.read()
    turn = [] if rz is None else [i for i in ids if abs(math.remainder(r[i].rz - math.radians(rz), 2 * math.pi)) > 0.01]
    if turn:
        dock = (infeed["dock"][0] / 1000, infeed["dock"][1] / 1000)
        centres = sorted((lay.flyway_center(f) for f in lay.flyways), key=lambda c: math.dist(c, dock))
        if len(centres) < len(ids):
            raise SystemExit(f"{len(ids)} shuttles to turn, {len(centres)} flyway centres to turn them on")
        print(f"setting up: {len(turn)} shuttles turned {rz:g} on flyway centres", flush=True)
        driver.auto_drive(ids, centres[:len(ids)], 0.5, 2.0)
        r = settle(settle_s)
        for i in turn:
            driver.rotate(i, math.radians(rz))
        settle(settle_s)
    print(f"setting up: {len(ids)} shuttles to the Infeed's dock and queue", flush=True)
    driver.auto_drive(ids, [(p[0] / 1000, p[1] / 1000) for p in places[:len(ids)]], 0.5, 2.0)
    settle(settle_s)


@dataclass
class Planned:
    line: object
    transport: TransportAgent
    port: object
    steps: list
    settings: Settings


async def start_planned(table: str = "lab", shuttles: int = 3, driver=None, rule: str = "state",
                        policy: str = "earliest-finish", settings: Settings | None = None,
                        threaded: bool = False, motion: str = "coordinated", motion_options: dict | None = None,
                        period: float = 0.05) -> Planned:
    """The line on the table: resource agents at the stations, the transport agent on the table (``driver``:
    planar's simulated one by default, the shuttles in the Infeed's queue), ticking the table every ``period`` s
    (shorter: each move sent sooner after the one before it ends; 20 ms about 2% quicker in simulation)."""
    from .planar_port import CoordinatedTablePort, PlannedTablePort
    spec = routes(table)
    at = poses(spec)
    if driver is None:
        from planar.sim_driver import SimDriver
        infeed = spec["stations"]["Infeed"]
        places = [infeed["dock"][:2]] + infeed.get("queue", [])
        driver = SimDriver(layout(table), {k + 1: (p[0] / 1000, p[1] / 1000, 0.0) for k, p in enumerate(places[:shuttles])})
    # coordinated: the controller's own planner finds the paths, the port only sequences (the default);
    # timed: the table plans every path in space and time (planar.planned; gets stuck: see the design log)
    port = (CoordinatedTablePort(layout(table), spec, driver, **(motion_options or {})) if motion == "coordinated"
            else PlannedTablePort(layout(table), spec, driver))
    agents = {a: s for a, s in AGENTS.items() if s in at}
    line = await start(resources={a: LAB_SKILLS[a] for a in agents}, stations={a: at[s] for a, s in agents.items()})
    transport = await line.supervisor.supervise(Child("transport", lambda previous: TransportAgent("transport", port, agents,
                                                                                         threaded=threaded,
                                                                                         period=period,
                                                                                         previous=previous),
                                                      PERMANENT))
    steps = LAB_VIAL + ([LAB_INSPECT] if "inspector" in agents else [])
    settings = replace(settings or Settings(), transport="transport", policy=policy, priority_rule=rule,
                       travel=TravelModel(MANHATTAN), enter=at["Infeed"], exit=at["Outfeed"],
                       states=dict(LAB_STATES), start_state=OPEN)
    return Planned(line, transport, port, steps, settings)


def measures(batch, t0: float, loaded_at: dict | None = None) -> dict:
    """Per unit: how long open (loaded at the Infeed to stoppered: a vial is open from its loading), how
    long filled and open waiting (filled to the stoppering's start), its flow time (admitted to its last
    step's end, the wait for a shuttle included); and the batch's makespan."""
    units = []
    for u in batch.units:
        done = {d.step: d for d in u.history if d.outcome == "done"}
        if "fill" not in done or "stopper" not in done:
            continue
        last = max(d.end for d in done.values())
        loaded = (loaded_at or {}).get(u.unit, u.released_at)
        units.append({"unit": u.address, "open": done["stopper"].end - loaded,
                      "waiting filled open": done["stopper"].start - done["fill"].end,
                      "flow": last - u.released_at, "end": last - t0,
                      "filler": done["fill"].resource})
    if not units:
        return {"units": []}
    mean = lambda k: statistics.mean(x[k] for x in units)
    return {"units": units, "makespan": max(x["end"] for x in units), "open": mean("open"),
            "open max": max(x["open"] for x in units), "waiting filled open": mean("waiting filled open"),
            "waiting filled open max": max(x["waiting filled open"] for x in units), "flow": mean("flow")}


async def batch_run(table: str, units: int, shuttles: int, rule: str, policy: str, driver=None,
                    paths: str = "auto", period: float = 0.05) -> dict:
    async with Runtime(tracer=MemoryTracer()) as runtime:
        planned = await start_planned(table, shuttles, driver, rule, policy, motion_options={"paths": paths},
                                      period=period)
        t0 = runtime.clock.now()
        batch = await order(planned.line, units, wip=shuttles, steps=planned.steps, settings=planned.settings)
        await batch.done.wait()
        found = measures(batch, t0, planned.transport.loaded_at)
        found["complete"] = sum(u.complete for u in batch.units)
        found["replans"] = planned.port.table.replans
        found["tracer"] = runtime.tracer
        return found


class NegotiationLog:
    """The agents' trace as lines for the live window: what each unit chose and why, where it gave way,
    the table's times for its plan, its steps; and the table's re-plans."""

    def __init__(self, tracer, port, xids):
        self.tracer, self.port, self.xids = tracer, port, xids
        self.seen = 0
        self._lines: list[str] = []

    @property
    def lines(self) -> list[str]:
        entries = self.tracer.entries
        for e in entries[self.seen:]:
            line = self._line(e)
            if line:
                self._lines.append(f"{e.get('time', 0) - self.port.t0:6.1f} s  {line}")
        self.seen = len(entries)
        return self._lines

    def _line(self, e: dict) -> str | None:
        who, kind = e.get("agent", ""), e.get("kind")
        if kind == "decision":
            what = e.get("what", "")
            if what == "next step":
                offers = e.get("alternatives") or []
                head = ", ".join(f"{o['agent']} {o['finish']:+.0f}" for o in offers[:4])
                return f"{who}: {e.get('chosen')} ({e.get('criteria', '')}; offers: {head})"
            if what.startswith("give way"):
                return f"{who}: {what} to {', '.join(e.get('to') or [])}"
            if what == "the table's times":
                late = e.get("late") or []
                return f"{who}: table's times {', '.join(e.get('chosen') or [])}" + (f"; late at {', '.join(late)}" if late else "")
            if what == "shuttle":
                return f"{who}: shuttle {self.xids.get(e.get('chosen'), e.get('chosen'))} for {str(e.get('unit', ''))[-6:]}"
            return None
        if kind == "transport" and e.get("event") in ("carried", "not carried"):
            shuttle = self.xids.get(e.get("shuttle"), e.get("shuttle"))
            if e.get("event") == "carried":
                return f"{who}: carried to {e.get('to')} on shuttle {shuttle}"
            return f"{who}: not carried to {e.get('to')}: {str(e.get('why', ''))[:60]}"
        if kind == "step" and e.get("event") in ("accepted", "done", "failed"):
            return f"{who}: {e.get('node')} at {e.get('resource')} {e.get('event')}"
        if kind == "table" and e.get("event") in ("late", "unplanned", "rerouted", "fault"):
            return f"table: {e.get('event')} shuttle {self.xids.get(e.get('shuttle'), e.get('shuttle'))} {e.get('detail', '')}"
        return None


class Record:
    """Everything of a run, to look at after: each shuttle's position (every 0.1 s), each plan the table
    made (why, and each shuttle's route then), the table's events, the agents' trace."""

    def __init__(self, port):
        self.port, self.positions, self.plans = port, {x: [] for x in port.shuttles}, []
        table, replan = port.table, port.table.replan

        def recording(now, dropped=None):
            replan(now, dropped)
            routes = {}
            for xid, tl in table.timelines.items():
                track = table.executor.tracks.get(xid)
                k = track.k if track else 0
                routes[xid] = {"path": [s.frm for s in tl.steps[k:k + 1]] + [s.to for s in tl.steps[k:] if s.kind == "move"],
                               "stations": [s.visit.station for s in tl.steps[k:] if s.kind == "dwell"],
                               "end": tl.steps[-1].to}
            self.plans.append({"t": now, "why": [list(map(str, e)) for e in table.events[-3:]], "routes": routes})
        table.replan = recording

    def sample(self, now, readings):
        for x, r in readings.items():
            if x in self.positions:
                self.positions[x].append((round(now, 2), round(r.x * 1000), round(r.y * 1000), round(math.degrees(r.rz))))

    def save(self, path, tracer, batch, ended):
        t0 = self.port.t0
        found = {"positions": self.positions, "plans": self.plans, "ended": ended,
                 "events": [[t, x, w, str(d)] for t, x, w, d in self.port.table.events],
                 "final": {x: self.port.graph.place_at(r.x, r.y) for x, r in self.port.driver.read().items()},
                 "trace": [{k: (v - t0 if k == "time" else v) for k, v in e.items()
                            if isinstance(v, (str, int, float, bool, list, type(None)))}
                           for e in tracer.entries if e.get("kind") in ("decision", "step", "table", "transport", "plan")],
                 "units": [{"unit": u.address, "shuttle": u.shuttle,
                            "history": [(d.step, d.resource, d.outcome) for d in u.history]} for u in batch.units]}
        path.write_text(json.dumps(found, default=str), encoding="utf-8")


STALL_S = 120.0        # a live run with no step done and no shuttle docked for this long stops (and disconnects)


async def live_run(table: str, units: int, shuttles: int, rule: str, policy: str, driver, out: Path,
                   limit_s: float = 900.0, paths: str = "auto", period: float = 0.05, shown: dict | None = None) -> dict:
    """The line on the agents' real clock, recorded as it goes. ``shown``: what the live window draws (the
    port, the shuttles' numbers, their tracks, the re-plans, the latest readings), kept up to date here and
    drawn on another thread (``live``)."""
    shown = {} if shown is None else shown
    async with Runtime(tracer=MemoryTracer()) as runtime:
        clock = runtime.clock
        planned = await start_planned(table, shuttles, driver, rule, policy, threaded=True,
                                      motion_options={"paths": paths}, period=period)
        port = planned.port
        xids = {x: k + 1 for k, x in enumerate(port.shuttles)}
        port.table.log = NegotiationLog(runtime.tracer, port, xids)
        record = Record(port)
        t0 = clock.now()
        batch = await order(planned.line, units, wip=shuttles, steps=planned.steps, settings=planned.settings)
        track_xy, replans, seen = {x: [] for x in xids}, [], 0
        home_by, saved, progress, stopped = None, 0.0, (0.0, -1), ""
        out.mkdir(parents=True, exist_ok=True)
        shown.update(port=port, xids=xids, track_xy=track_xy, replans=replans)
        while True:
            readings = port.driver.read()
            now = clock.now() - port.t0
            for x in xids:
                track_xy[x].append((now, readings[x].x * 1000, readings[x].y * 1000))
            record.sample(now, readings)
            replans += [t for t, _, w, _ in port.table.events[seen:] if w == "planned" and t is not None]
            seen = len(port.table.events)
            shown.update(now=now, readings=readings)
            if now - saved > 10.0:              # the record kept up to date: a run stopped is still there to see
                saved = now
                record.save(out / "record.json", runtime.tracer, batch, now)
            steps = sum(len(u.history) for u in batch.units) + sum(1 for e in port.table.events if e[2] == "arrived")
            if steps != progress[1]:
                progress = (now, steps)
            if now - progress[0] > STALL_S:
                stopped = f"nothing moved on for {STALL_S:.0f} s: stopped"
            elif now > limit_s:
                stopped = f"the time limit ({limit_s:.0f} s): stopped"
            elif (out / "stop").exists():               # a clean stop asked for: disconnected, not killed
                (out / "stop").unlink()
                stopped = "asked to stop (the file stop): stopped"
            if batch.done.is_set():
                # the last unit out: the table goes on until every shuttle is back in the Infeed's queue
                home_by = home_by if home_by is not None else now + 120.0
                if all(port.idle(x) for x in port.shuttles) or now > home_by:
                    break
            if stopped:
                print(stopped, flush=True)
                break
            await asyncio.sleep(0.1)
        shown.update(now=clock.now() - port.t0, readings=port.driver.read())
        found = measures(batch, t0, planned.transport.loaded_at)
        found["complete"] = sum(u.complete for u in batch.units)
        found["replans"] = port.table.replans
        out.mkdir(parents=True, exist_ok=True)
        (out / "negotiation-log.txt").write_text("\n".join(port.table.log.lines) + "\n", encoding="utf-8")
        record.save(out / "record.json", runtime.tracer, batch, clock.now() - port.t0)
        found["home"] = {x: port.graph.place_at(r.x, r.y) for x, r in port.driver.read().items()}
        found["stopped"] = stopped
    return found


def live(args, driver) -> dict:
    """``live_run`` on a thread of its own (the agents' event loop), its live window (planar-controller's
    demo) drawn here, on the main thread. A redraw takes about 0.1 s: drawn in the agents' event loop it held
    every agent up (live, 4 Dec: the port ticked every 120 ms instead of 36 ms; 117.5 s against 100.8 s
    without the window, two runs each)."""
    import threading
    import types
    import planar
    sys.path.insert(0, str(Path(planar.__file__).resolve().parent.parent / "tools"))
    import demo_planned as demo                     # planar-controller's live window
    shown, ended = {}, {}

    def agents():
        try:
            ended["found"] = asyncio.run(live_run(args.table, args.units, args.shuttles, args.priority, args.policy,
                                                  driver, args.out, paths=args.paths, period=args.period,
                                                  shown=shown))
        except BaseException as e:  # noqa: BLE001 (raised again on the main thread)
            ended["error"] = e
    thread = threading.Thread(target=agents, name="agents", daemon=True)
    thread.start()
    view = None
    while thread.is_alive():
        if view is None and "now" in shown:
            view = demo.LiveView(shown["port"].graph, shown["xids"], types.SimpleNamespace(gif=args.gif))
        if view is not None:
            try:
                view.update(shown["now"], shown["port"].table, shown["readings"], shown["track_xy"], shown["replans"])
            except Exception:  # noqa: BLE001 (the window closed, or the table changed while drawn: drawn again)
                pass
        thread.join(0.1)
    if "error" in ended:
        raise ended["error"]
    found = ended["found"]
    if view is not None:
        view.update(shown["now"], shown["port"].table, shown["readings"], shown["track_xy"], shown["replans"],
                    force=True)
    found["view"] = view
    return found


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m aaspire_mas.baby.planned_line", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--table", default="auto",
                   help="the route layout (planar-controller config/routes/<name>.json: lab, sim, sim-full); auto: "
                        "with --driver pmc the one made for the table the PMC has, else lab")
    p.add_argument("--units", type=int, default=6)
    p.add_argument("--shuttles", type=int, default=3)
    p.add_argument("--priority", choices=("state", "slack", "fifo"), default="state")
    p.add_argument("--policy", default="earliest-finish")
    p.add_argument("--paths", choices=("auto", "coordinator", "windowed"), default="auto",
                   help="who finds the shuttles' paths: planar's windowed space-time search, or the controller's "
                        "coordinator (LaCAM with PIBT); auto: the windowed one where the route layout is free "
                        "(lab, sim, sim-full), else the coordinator")
    p.add_argument("--driver", choices=("sim", "pmc"), default="sim",
                   help="sim: planar's simulated driver, in simulated time; pmc: Planar Motor's PMC, real time")
    p.add_argument("--pmc-ip", default="127.0.0.1")
    p.add_argument("--period", type=float, default=0.05,
                   help="s between the transport agent's ticks of the table (each reads every shuttle)")
    p.add_argument("--live", action="store_true", help="with --driver pmc: show it in a window as it goes")
    p.add_argument("--gif", action="store_true", help="with --live: save the window as live.gif")
    p.add_argument("--hold", type=float, default=900.0,
                   help="with --live: s the window stays open after the run unless closed (a batch of runs: a few)")
    p.add_argument("--out", type=Path, default=Path("planned-line"))
    p.add_argument("--grid", action="store_true",
                   help="every priority rule on 6 and 9 units, 3 and 4 shuttles: one line each")
    args = p.parse_args(argv)
    if args.grid and args.table == "auto":
        args.table = "lab"
    if args.grid:
        print(f"{'units':>5} {'shuttles':>8} {'rule':>6} {'done':>5} {'makespan':>9} {'open':>6} {'max':>6} "
              f"{'filled open':>11} {'max':>6} {'flow':>6} {'plans':>6}")
        for units in (6, 9):
            for shuttles in (3, 4):
                for rule in ("state", "slack", "fifo"):
                    f = run(batch_run(args.table, units, shuttles, rule, args.policy), SimClock())
                    print(f"{units:5d} {shuttles:8d} {rule:>6} {f['complete']:5d} {f.get('makespan', 0):9.1f} "
                          f"{f.get('open', 0):6.1f} {f.get('open max', 0):6.1f} {f.get('waiting filled open', 0):11.1f} "
                          f"{f.get('waiting filled open max', 0):6.1f} {f.get('flow', 0):6.1f} {f['replans']:6d}", flush=True)
        return 0
    if args.driver == "pmc":
        if args.live:
            import matplotlib
            matplotlib.use("TkAgg")
        from .planar_port import RouteGraph  # noqa: F401  (finds planar-controller)
        from planar.pmc_driver import PmcDriver
        import time
        from planar.driver import DriverError
        driver = PmcDriver(args.pmc_ip)
        for attempt in range(3):                    # right after another's disconnect it may fail once
            try:
                found_table = driver.connect()      # the table as the PMC has it
                break
            except DriverError:
                if attempt == 2:
                    raise
                time.sleep(2.0)
        try:
            # The route layout for the table the PMC has: chosen by it (auto), or checked against it.
            from planar.planned import table_of
            if args.table == "auto":
                args.table = routes_for(found_table)
            elif table_of(routes(args.table)) != (found_table.cols, found_table.rows, frozenset(found_table.holes)):
                raise SystemExit(f"the route layout {args.table} is not for the table the PMC has "
                                 f"({found_table.cols} x {found_table.rows}, missing: {sorted(found_table.holes)}); "
                                 f"the one for it: {routes_for(found_table)}")
            print(f"the PMC's table: {found_table.cols} x {found_table.rows} flyways, missing: "
                  f"{sorted(found_table.holes) or 'none'}; the route layout: {args.table}", flush=True)
            arrange(driver, routes(args.table), sorted(driver.read())[:args.shuttles])
            if args.live:
                found = live(args, driver)
            else:
                found = run(batch_run(args.table, args.units, args.shuttles, args.priority, args.policy, driver,
                                      paths=args.paths, period=args.period))
        finally:
            driver.close()                          # every pmclib program must (planar-controller's pmc-sim.ps1)
    else:
        args.table = "lab" if args.table == "auto" else args.table
        found = run(batch_run(args.table, args.units, args.shuttles, args.priority, args.policy, paths=args.paths,
                              period=args.period), SimClock())
    for u in found["units"]:
        print(f"{u['unit']:8} {u['filler']:9} open {u['open']:6.1f} s  waiting filled open {u['waiting filled open']:5.1f} s"
              f"  flow {u['flow']:6.1f} s")
    print(f"{found['complete']} of {args.units} done; makespan {found.get('makespan', 0):.1f} s; open {found.get('open', 0):.1f} s "
          f"(max {found.get('open max', 0):.1f}); waiting filled open {found.get('waiting filled open', 0):.1f} s "
          f"(max {found.get('waiting filled open max', 0):.1f}); flow {found.get('flow', 0):.1f} s; "
          f"{found['replans']} table plans")
    if "home" in found:
        print(f"the shuttles at the end: {found['home']}", flush=True)
    if found.get("view") is not None:
        print(f"the log and the figures in {args.out.resolve()}", flush=True)
        done = f"{found['complete']} of {args.units} done in {found.get('makespan', 0):.1f} s"
        outcome = (f"Stopped ({found['stopped'].removesuffix(': stopped')}): {done}" if found.get("stopped")
                   else f"Finished: {done}; the table is free")
        found["view"].finish(args.out, outcome=outcome, hold_s=args.hold)
    code = 0 if found["complete"] == args.units else 1
    if args.driver == "pmc" and args.live:
        # Everything is written and the PMC let go: ended here, not by pythonnet's shutdown, which with the
        # agents on a thread of their own crashed once in ten runs (4 Dec: an access violation in
        # Runtime.Shutdown, after the run).
        import os
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
    return code


if __name__ == "__main__":
    sys.exit(main())
