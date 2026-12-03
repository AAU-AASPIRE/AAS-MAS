"""The transport agent's table in this process: planar-controller's planned mode (``planar.planned``) on its
simulated driver or on Planar Motor's PMC (``planar.pmc_driver``). An optional link to planar-controller:
imported only when a line runs with the table in the loop (the side-by-side workspace has it installed);
the controller's OPC UA interface is the way for a deployed line.

Times: the agents' clock in, the table's own (seconds since ``start``) inside; a station's booked start is
the earliest its visit may begin on the table.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import sys


def _find_planar() -> None:
    """planar-controller's package: importable already, or in ``deps/planar-controller``, beside this
    repository (``../planar-controller``), or where ``PLANAR_CONTROLLER`` says (repository-dependencies.md,
    rule 4)."""
    try:
        import planar  # noqa: F401
        return
    except ImportError:
        pass
    root = Path(__file__).resolve().parents[2]
    for where in (root / "deps" / "planar-controller", root.parent / "planar-controller",
                  Path(os.environ.get("PLANAR_CONTROLLER", "/nonexistent"))):
        if (where / "planar" / "planned.py").is_file():
            sys.path.insert(0, str(where))
            return


_find_planar()
try:
    from planar.planned import Order, PlannedTable, Planner, Request, RouteGraph, Visit
except ImportError as e:                                       # pragma: no cover (planar-controller not there)
    raise ImportError("the planar table in this process needs planar-controller (its planar package): in "
                      "deps/planar-controller, beside aaspire-mas, or where PLANAR_CONTROLLER says") from e

IDLE = (math.inf,)                    # a shuttle carrying no unit: below every unit
WAIT = "wait"                         # a leg to a waiting place (a buffer), off the stations' way
HELD_S = 1.0                          # sent to a station with no route there this long: held up (``held_up``)
OUT_AFTER_S = 3.0                     # a shuttle in a fault (not an obstacle stop) this long: out of service


class PlannedTablePort:
    """``TablePort`` on planar's PlannedTable. ``driver``: planar's ``SimDriver`` (advanced by ``tick``) or a
    connected ``PmcDriver`` (real time). ``end``: where a shuttle carrying no unit waits (the Infeed)."""

    def __init__(self, layout, route_spec, driver, end: str = "Infeed"):
        self.graph = RouteGraph(layout, route_spec)
        self.driver = driver
        self.table = PlannedTable(self.graph, driver)
        self.simulated = hasattr(driver, "advance")
        self.shuttles = sorted(driver.read())
        self.end = end
        self.t0 = 0.0
        self.seen = 0
        self.visits: dict[tuple[int, str], Visit] = {}    # (shuttle, key): its visit, the same one while planned

    def start(self, now: float) -> None:
        self.t0 = now
        for xid in self.shuttles:
            self.table.orders[xid] = Order(xid, IDLE, [], self.end)
        self.table.replan(0.0)

    def _visits(self, shuttle: int, legs: list[tuple]) -> list[Visit]:
        found = []
        for key, station, earliest, duration, hold in legs:
            visit = self.visits.get((shuttle, key))
            if visit is None or visit.station != station:
                visit = self.visits[(shuttle, key)] = Visit(station, duration, hold=hold)
            visit.duration, visit.hold = duration, hold
            visit.earliest = max(0.0, earliest - self.t0) if earliest else 0.0
            found.append(visit)
        return found

    def _schedule(self, shuttle: int) -> list[tuple]:
        return [(station, a + self.t0, b + self.t0, c + self.t0) for station, a, b, c in self.table.schedule(shuttle)]

    def submit(self, shuttle: int, priority: tuple, legs: list[tuple], end: str | None, now: float) -> list[tuple]:
        self._waits(shuttle, legs, now)
        self.table.submit(shuttle, tuple(priority), self._visits(shuttle, [g for g in legs if g[1] != WAIT]), end,
                          now - self.t0)
        return self._schedule(shuttle)

    def reroute(self, shuttle: int, legs: list[tuple], end: str | None, now: float) -> list[tuple]:
        self._waits(shuttle, legs, now)
        self.table.reroute(shuttle, self._visits(shuttle, [g for g in legs if g[1] != WAIT]), now - self.t0, end=end)
        return self._schedule(shuttle)

    def _waits(self, shuttle: int, legs: list[tuple], now: float) -> None:
        """A waiting leg: no visit of the planner's (the shuttle stays where it is routed to): there at once."""
        if any(g[1] == WAIT for g in legs):
            self._pending = getattr(self, "_pending", []) + [(now, shuttle, "arrived", WAIT)]

    def go(self, shuttle: int, now: float) -> None:
        self.table.go(shuttle, now - self.t0)

    def tick(self, now: float) -> list[tuple]:
        t = now - self.t0
        if self.simulated:
            self.driver.advance(t)
        self.table.tick(t)
        events = self.table.events[self.seen:]
        self.seen = len(self.table.events)
        pending, self._pending = getattr(self, "_pending", []), []
        return pending + [((when if when is not None else t) + self.t0, xid, what, detail)
                          for when, xid, what, detail in events]

    def idle(self, shuttle: int) -> bool:
        """At the end of its route (in the Infeed's queue), with nothing left to do."""
        order = self.table.orders.get(shuttle)
        track = self.table.executor.tracks.get(shuttle)
        if track is None:
            return not (order and order.visits)
        steps = track.timeline.steps
        done = {s.visit for s in steps[:track.k] if s.kind == "dwell"}
        left = [v for v in (order.visits if order else []) if v not in done]
        return not left and track.k >= len(steps) - 1 and not track.running

    def queue_rank(self, shuttle: int) -> int:
        """0 at the end station's dock, k in its queue's k-th place, more elsewhere."""
        r = self.driver.read().get(shuttle)
        place = self.graph.place_at(r.x, r.y) if r is not None else None
        st = self.graph.stations.get(self.end)
        if place is None or st is None:
            return 99
        if place == st.dock:
            return 0
        return st.queue.index(place) + 1 if place in st.queue else 99

    def travel(self) -> list[dict]:
        """The table's travel times between every two stations, for the units' quotes: each way routed
        alone (along the lanes, with its turns), from one dock to the other."""
        g, planner = self.graph, Planner(self.graph)
        found = []
        for a, sa in g.stations.items():
            pa = g.places[sa.dock]
            for b, sb in g.stations.items():
                if a == b or g.travel(sa.dock, sb.dock, station=b) == math.inf:
                    continue                                   # no way there (the Infeed: only from the Outfeed)
                route = planner.route(Request(0, 0, sa.dock, sa.rz or 0.0, [Visit(b, 0.0, hold=False)]), _Empty())
                if route is None:
                    continue
                pb = g.places[sb.dock]
                arrive = next(s.t0 for s in route.steps if s.kind == "dwell")
                mm = sum(1000 * math.dist((g.places[s.frm].x, g.places[s.frm].y), (g.places[s.to].x, g.places[s.to].y))
                         for s in route.steps if s.kind == "move")
                found.append({"from": [pa.x * 1000, pa.y * 1000, sa.rz or 0.0], "to": [pb.x * 1000, pb.y * 1000, sb.rz or 0.0],
                              "seconds": round(arrive, 3), "mm": round(mm, 1), "fromStation": a, "toStation": b})
        return found


def _Empty():
    from planar.planned import Reservations
    return Reservations()


class CoordinatedTablePort:
    """``TablePort`` that only sequences the shuttles: the agents decide who goes where and in which order
    (their bookings); the paths, collision-free, and the turns come from a planner of planar-controller's
    (``paths``): its windowed space-time search (``planar.windowed``), the default where the route layout
    is free (planar-controller's layouts all are), or its reactive coordinator (``planar.coordinator``:
    LaCAM with PIBT), the default on a layout of lanes only.

    Each shuttle, carrying a unit, goes through the stations of its legs in order:

    * to its next station's **dock** when the dock is free and it is the next there: of the shuttles whose
      next station that is, the one with the earliest booked start (then the higher priority);
    * else into that station's **queue**, the free place nearest the dock (closer than where it is);
    * else it waits where it is (the coordinator moves a waiting shuttle aside when another must pass, and
      back after);
    * docked, it is held (pinned) for the station's step: until the product agent's go (``hold``), or for
      the leg's time (the Infeed's loading, the Outfeed's unloading);
    * its legs done, home: into the end station's queue (the Infeed's), the free place nearest its dock,
      moving up as places ahead free, never past another.

    With ``visits`` (the windowed planner only) a station visit is one goal: the dock by way of the
    queue, the same rules applied by the planner at each re-plan (``WindowedTable.visit``), so a shuttle
    moving up a queue is routed on as soon as the place ahead frees instead of stopping at each place.

    The times it gives back are estimates from the route graph (``travel``), with slack: nothing is held
    to them. Events, as ``PlannedTable``'s: (time, shuttle, what, station).
    """

    def __init__(self, layout, route_spec, driver, end: str = "Infeed", slack: float = 1.3, slack_s: float = 1.0,
                 speed: float = 0.5, accel: float = 2.0, paths: str = "auto", window_s: float = 5.0,
                 replan_s: float = 1.0, stable_s: float = 0.5, simple: bool = False, joint: bool = False,
                 joint_nodes: int = 60, visits: bool = False, keep_clear: bool = False, keep_s: float = 0.0,
                 lookahead: bool = False, home_rz: float | None = None, trips: int = 0, turn_out: bool = False):
        import threading
        from planar.coordinator import Coordinator, Pose
        self._Pose = Pose
        self.graph = RouteGraph(layout, route_spec)
        self.driver = driver = _OneRead(driver)          # (the planner's and its executor's reads too)
        self.simulated = hasattr(driver, "advance")
        self.end = end
        self.slack, self.slack_s = slack, slack_s
        self._now = 0.0
        if paths == "auto":                        # the windowed planner where the layout is free (it needs it)
            paths = "windowed" if getattr(self.graph, "free", False) else "coordinator"
        if paths == "windowed":                    # space-time search with a short horizon (planar.windowed)
            from planar.planned import Timing
            from planar.windowed import WindowedTable
            self.coord = WindowedTable(self.graph, driver, timing=Timing(speed=speed, accel=accel),
                                       window_s=window_s, replan_s=replan_s, stable_s=stable_s, simple=simple,
                                       joint=joint, joint_nodes=joint_nodes, keep_clear=keep_clear,
                                       keep_s=keep_s)
            self.coord.priority = lambda x: (self._due(x), self.priority[x], x)    # the port's own order
        elif paths == "coordinator":
            self.coord = Coordinator(driver, threading.RLock(), clock=lambda: self._now, plan_timeout=0.3,
                                     speed=speed, accel=accel)   # (the controller's defaults: 0.5 m/s, 2 m/s^2)
        else:
            raise ValueError(f"paths: auto, coordinator or windowed, not {paths}")
        self.paths = paths
        self.visits = visits and paths == "windowed"
        # lookahead: sent to a place that does not say how to be turned there (the Infeed, the Outfeed, a
        # buffer, home), turned as its next station wants (the planner turns it on the way, where it costs
        # least); home_rz: so turned at home (deg: as the first station of a trip wants, say)
        self.lookahead = lookahead and paths == "windowed"
        # trips: each shuttle routed with its next ``trips`` stations in mind (the stations booked after the
        # place it is sent to): where that place does not say how to be turned, it gets there turned as the
        # way on is quickest (the turn made where it is on the way, as in the hand-made run)
        self.trips = trips if paths == "windowed" else 0
        # turn_out: off a station's dock, to a station that wants it turned another way, first back out to
        # the turn spot in front of the dock (the flyway's centre) and turned there, then on (the user's way)
        self.turn_out = turn_out and paths == "windowed"
        self.home_rz = home_rz
        self.visiting: dict[int, str] = {}     # shuttle: the station it is on its way to (``visits``)
        self.shuttles = sorted(driver.read())
        self.t0 = 0.0
        self.events: list[tuple] = []
        self.replans = 0                       # (the live window shows it: here, moves sent)
        self.legs: dict[int, list] = {x: [] for x in self.shuttles}
        self.priority: dict[int, tuple] = {x: IDLE for x in self.shuttles}
        self.at: dict[int, str | None] = {}
        self.moving: dict[int, str] = {}       # shuttle: the place it was sent to
        self.docked: dict[int, tuple] = {}     # shuttle: (since when, the leg) it is docked for
        self.retry_at: dict[int, float] = {}   # a move refused (a fault cleared): not sent again before
        self.waited = {x: 0.0 for x in self.shuttles}    # s standing with stations still to go (not at one)
        self.blocking = {x: 0.0 for x in self.shuttles}  # of it, s standing on a station's dock (others kept out)
        self._held_since: dict[int, float] = {}          # sent to a station, with no route there since
        self._last_t = 0.0
        self.out: set[int] = set()             # shuttles out of service (switched off, a fault not cleared)
        self._faulted: dict[int, float] = {}   # since when a shuttle reads in a fault
        lay = self.graph.layout
        if getattr(self.graph, "buffers", None):    # the layout's own (free mode: every slot is a place)
            cells = [next(iter(self.graph.places[b].cells)) for b in self.graph.buffers]
        else:                                        # the slots of no place (not the ones left unused)
            owned = {c for p in self.graph.places.values() if p.kind != "spot" for c in p.cells}
            cells = sorted(lay.cells - owned - getattr(self.graph, "unused_cells", frozenset()))
        self.buffers = {f"B:{c[0]},{c[1]}": tuple(v * 1.0 for v in lay.center(c)) for c in cells}   # name: (x, y) m
        self.gone: set[int] = set()            # its product agent said go
        self.waiting: dict[int, bool] = {}     # at a waiting place, said so (a leg to ``wait``)
        self._times = None
        self.table = self                      # what the live window reads (events, replans, log)
        self._coord_seen = 0                   # the planner's own events passed on so far
        self.timelines, self.executor = {}, _NoTracks()

    # the port ------------------------------------------------------------------------------------------

    def start(self, now: float) -> None:
        if self.coord.connected:                   # the transport agent restarted: the table goes on as it is
            return
        self.t0 = now
        error = self.coord.connect(self.shuttles)
        if getattr(error, "value", error):
            raise RuntimeError(f"the table did not connect: {error}")
        readings = self.driver.read()
        for x in self.shuttles:
            self.at[x] = self._where(readings[x].x, readings[x].y)

    def submit(self, shuttle, priority, legs, end, now):
        if shuttle in self.out:
            return []
        self.priority[shuttle] = tuple(priority)
        self.legs[shuttle] = [list(leg) for leg in legs]
        self.waiting[shuttle] = False
        return self._schedule(shuttle, now - self.t0)

    def reroute(self, shuttle, legs, end, now):
        if shuttle in self.out:                    # it cannot move: it goes nowhere (a person takes it off)
            return []
        self.legs[shuttle] = [list(leg) for leg in legs]
        self.waiting[shuttle] = False
        going = self.visiting.get(shuttle)
        if going is not None and (not self.legs[shuttle] or self.legs[shuttle][0][1] != going):
            self._cancel(shuttle)                  # on its way to a station it is no longer to go to next
        if shuttle in self.docked:                 # held at a station it is not to finish at: let go
            self._leave(shuttle, now - self.t0, abandoned=True)
        return self._schedule(shuttle, now - self.t0)

    def go(self, shuttle, now):
        if shuttle in self.docked:                 # (not docked: nothing to leave, and kept it would let it go
            self.gone.add(shuttle)                 # at once from the next station it is held at)
        self.events.append((now - self.t0, shuttle, "go", ""))

    def idle(self, shuttle) -> bool:
        if shuttle in self.out or self.legs[shuttle] or shuttle in self.moving or shuttle in self.docked:
            return False
        return self.at.get(shuttle) in self._chain(self.end)

    def held_up(self, shuttle) -> str | None:
        """The station a shuttle is sent to but waits to get into, with no route there for ``HELD_S`` (its
        dock taken, no place free in its queue), else None. (Not on its way to the Infeed: to be loaded.)"""
        since = self._held_since.get(shuttle)
        if since is None or getattr(self, "_now", 0.0) - since < HELD_S or not self.legs[shuttle]:
            return None
        return self.legs[shuttle][0][1]

    def travel_from(self, shuttle) -> dict[str, float]:
        """{station: s} from where the shuttle is now to each station's dock, routed alone as ``travel`` (with
        its slack): for a unit choosing again on the way, whose travel from its last station would be wrong
        (on a one-way ring, a station just passed is behind it: against the ring, or round)."""
        g = self.graph
        r = self.driver.read().get(shuttle)
        if r is None:
            return {}
        here = min(g.places.values(), key=lambda p: math.hypot(p.x - r.x, p.y - r.y)).name
        planner, found = Planner(g), {}
        for b, sb in g.stations.items():
            if g.travel(here, sb.dock, station=b) == math.inf:
                continue
            route = planner.route(Request(0, 0, here, math.degrees(r.rz), [Visit(b, 0.0, hold=False)]), _Empty())
            arrive = next((s.t0 for s in route.steps if s.kind == "dwell"), None) if route is not None else None
            if arrive is not None:
                found[b] = round(arrive * self.slack + self.slack_s, 3)
        return found

    def settling(self, shuttle) -> bool:
        """Nothing left to do, moving up the end station's queue (home)."""
        return (shuttle not in self.out and not self.legs[shuttle] and shuttle in self.moving
                and self._going_to(shuttle) in self._chain(self.end))

    def swappable(self, shuttle) -> int | None:
        """Standing still in the end station's queue (not on its dock), to be loaded there next: empty, so
        one such shuttle is as good as another for a unit. Its place in the queue (1: next to the dock), or
        None."""
        if shuttle in self.out or shuttle in self.docked or not self.legs[shuttle]:
            return None
        if self.legs[shuttle][0][1] != self.end:
            return None
        r = self.driver.read().get(shuttle)
        place = self.graph.place_at(r.x, r.y) if r is not None else None
        chain = self._chain(self.end)
        if place not in chain[1:]:
            return None
        p = self.graph.places[place]
        track = getattr(getattr(self.coord, "executor", None), "tracks", {}).get(shuttle)
        if math.hypot(r.x - p.x, r.y - p.y) >= 0.002 or (track is not None and track.running):
            return None
        return chain.index(place)

    def swap(self, a, b) -> None:
        """Two swappable shuttles' units exchanged (their legs and priorities): each sent on afresh."""
        for d in (self.legs, self.priority, self.waiting):
            d[a], d[b] = d[b], d[a]
        ga, gb = a in self.gone, b in self.gone
        for x, g in ((a, gb), (b, ga)):
            (self.gone.add if g else self.gone.discard)(x)
        for x in (a, b):
            if x in self.visiting or x in self.moving:
                self._cancel(x)

    def queue_rank(self, shuttle) -> int:
        """Its place in the end station's chain (0: the dock); moving up it, the place it is going to."""
        chain = self._chain(self.end)
        place = self._going_to(shuttle) if shuttle in self.moving else self.at.get(shuttle)
        return chain.index(place) if place in chain else 99

    def travel(self) -> list[dict]:
        """The route graph's travel times between the stations, with the same slack as the times given back:
        the units book with them, and a booking a little late is better than one the table cannot keep."""
        found = PlannedTablePort.travel(self)
        for leg in found:
            leg["seconds"] = round(leg["seconds"] * self.slack + self.slack_s, 3)
        return found

    def replan(self, now, dropped=None):          # (the record wraps it; nothing to plan here)
        pass

    # sequencing ------------------------------------------------------------------------------------

    def tick(self, now: float) -> list[tuple]:
        t = self._now = now - self.t0
        seen = len(self.events)
        dt, self._last_t = t - self._last_t, t
        docks = {st.dock for st in self.graph.stations.values()}
        for x in self.shuttles:
            if self.legs[x] and x not in self.moving and x not in self.docked:
                self.waited[x] += dt
                if self.at.get(x) in docks:
                    self.blocking[x] += dt
        if self.simulated:
            self.driver.advance(t)
        self.driver.hold()                             # the table read once for the whole tick
        try:
            return self._tick(t, seen)
        finally:
            self.driver.release()

    def _tick(self, t: float, seen: int) -> list[tuple]:
        self.coord.tick(t)
        self._from_coord()
        way = getattr(self.coord, "way", None)
        for x in self.shuttles:
            station = self.legs[x][0][1] if self.legs[x] else None
            if way is not None and x in self.moving and station not in (None, self.end, WAIT) and not list(way(x)):
                self._held_since.setdefault(x, t)
            else:
                self._held_since.pop(x, None)
        self._out_of_service(t)
        for x in sorted(self.shuttles, key=lambda s: (self._due(s), self.priority[s], s)):
            if x in self.moving or x in self.out:
                continue
            if x in self.docked:
                self._dwell(x, t)
                continue
            if self.legs[x]:
                self._onwards(x, t)
                if x not in self.moving and x not in self.docked:   # (not one that has just docked)
                    self._out_of_the_way(x, t)
            else:
                self._home(x, t)
        return [((when if when is not None else t) + self.t0, x, what, d) for when, x, what, d in self.events[seen:]]

    def _from_coord(self):
        """The planner's and its executor's troubles passed on as the port's events (into the record and the
        trace): a motion the PMC refused or stopped, a fault, a goal with no route (``unrouted``: not the
        port's ``blocked``, which is a station blocked)."""
        found = getattr(self.coord, "events", None)
        if not isinstance(found, list):
            return
        for e in found[self._coord_seen:]:
            if len(e) == 4 and e[2] in ("refused", "fault", "stopped", "blocked"):
                when, x, what, detail = e
                self.events.append((when, x, "unrouted" if what == "blocked" else what, f"table: {detail}"))
        self._coord_seen = len(found)

    def _out_of_service(self, t):
        """A shuttle switched off (an accident), or in a fault that stays (not an obstacle stop, which is
        cleared): out of service, its legs dropped (its unit is told: ``out``), the others go on without it."""
        for x, r in self.driver.read().items():
            if x in self.out or x not in self.legs:
                continue
            bad = r.state == "off" or (r.state == "fault" and "OBSTACLE" not in r.detail)
            if not bad:
                self._faulted.pop(x, None)
                continue
            since = self._faulted.setdefault(x, t)
            if r.state == "off" or t - since > OUT_AFTER_S:
                self.out.add(x)
                if x in self.visiting:
                    self._cancel(x)
                self.moving.pop(x, None)
                self.docked.pop(x, None)
                self.legs[x] = []
                self.at[x] = self._where(r.x, r.y) or f"lost:{x}"
                self.events.append((t, x, "out", r.detail or r.state))
                for name, st in self.graph.stations.items():
                    if self.at[x] == st.dock:              # on a station's dock: that station blocked
                        self.events.append((t, x, "blocked", name))

    def _chain(self, station: str) -> list[str]:
        st = self.graph.stations.get(station)
        return [] if st is None else [st.dock, *st.queue]

    def _taken(self, place: str, but: int | None = None) -> bool:
        return any(self._going_to(x) == place for x in self.moving if x != but) or \
            any(p == place for x, p in self.at.items() if x != but and x not in self.moving)

    def _going_to(self, x):
        """Where a moving shuttle is going: on a visit, where the planner has it go for now (by the port's
        name: a buffer by its own)."""
        if x not in self.visiting:
            return self.moving[x]
        target = self.coord.targets.get(x)
        if target is None:
            return self.moving[x]
        p = self.graph.places[target]
        return self._buffer_at(p.x, p.y) or target

    def _cancel(self, x):
        self.coord.cancel(x)
        self.visiting.pop(x, None)
        self.moving.pop(x, None)
        r = self.driver.read()[x]
        self.at[x] = self._where(r.x, r.y)

    def _due(self, x) -> float:
        return self.legs[x][0][2] if self.legs[x] else math.inf

    def _onwards(self, x, t):
        key, station, earliest, duration, hold = self.legs[x][0]
        if station == WAIT:
            self._wait_off(x, t)
            return
        chain = self._chain(station)
        dock, here = chain[0], self.at.get(x)
        if here == dock:
            self.docked[x] = (t, tuple(self.legs[x][0]))
            self.coord.pin(x, True)
            self.events.append((t, x, "arrived", station))
            return
        if self.turn_out and self._turn_out(x, here, station, t):
            return
        if self.visits:                            # one goal: the planner takes it up the queue
            self._send(x, dock, self.graph.stations[station].rz, t, visit=station, then=self._then(x, 1))
            return
        nexts = [s for s in self.shuttles if s not in self.docked and s not in self.out and self.legs[s]
                 and self.legs[s][0][1] == station]
        first = min(nexts, key=lambda s: (self._due(s), self.priority[s], s))
        if first == x and not self._taken(dock, x):
            self._send(x, dock, self.graph.stations[station].rz, t, heading=self._next_rz(x),
                       then=self._then(x, 1))
            return
        place = self._up_to(chain, here, x, first=1)    # into the queue (not the dock: not its turn)
        if place is not None:
            self._send(x, place, self.graph.stations[station].rz, t, heading=self._next_rz(x),
                       then=self._then(x, 0))

    def _turn_out(self, x, here, station, t) -> bool:
        """On a station's dock, to a station that wants it turned another way: to the turn spot in front of
        the dock, turned so (sent: True)."""
        rz = self.graph.stations[station].rz
        p = self.graph.places.get(here)
        if rz is None or p is None or p.kind != "dock" or self.graph.stations[p.station].rz is None:
            return False                           # (a module's dock only: not the Infeed's, the Outfeed's)
        r = self.driver.read()[x]
        if abs((math.degrees(r.rz) - rz + 180) % 360 - 180) < 1:
            return False
        spots = [e.to for e in self.graph.out[here] if self.graph.places[e.to].kind == "spot"]
        if not spots:
            return False
        self._send(x, spots[0], rz, t, heading=rz, then=self._then(x, 0), turned=True)
        return True

    def _wait_off(self, x, t):
        """A leg to a waiting place: to the free buffer nearest where it is (where it is, if it is on one or
        none is free); there it stays until its next leg. Said once (``arrived``, ``wait``)."""
        here = self.at.get(x)
        free = [b for b in self.buffers if not self._taken(b, x)]
        if here in self.buffers or not free:
            if not self.waiting.get(x):
                self.waiting[x] = True
                self.events.append((t, x, "arrived", WAIT))
            return
        r = self.driver.read()[x]
        best = min(free, key=lambda b: abs(self.buffers[b][0] - r.x) + abs(self.buffers[b][1] - r.y))
        self._send(x, best, None, t, heading=self._next_rz(x), then=self._then(x, 1))

    def _out_of_the_way(self, x, t):
        """Waiting on a station's dock that another shuttle is to go to next: to the free buffer slot
        nearest its own next station (no hold and wait on a station)."""
        here = self.at.get(x)
        station = next((n for n, st in self.graph.stations.items() if st.dock == here), None)
        if station is None:
            return
        wanted = any(s != x and s not in self.docked and self.legs[s] and self.legs[s][0][1] == station
                     for s in self.shuttles)
        if station == self.end:
            wanted = wanted or any(s != x and not self.legs[s] for s in self.shuttles)
        if not wanted or not self.buffers:
            return
        nxt = self.graph.places[self.graph.stations[self.legs[x][0][1]].dock]
        free = [b for b in self.buffers if not self._taken(b, x)]
        if not free:
            return
        best = min(free, key=lambda b: abs(self.buffers[b][0] - nxt.x) + abs(self.buffers[b][1] - nxt.y))
        self._send(x, best, None, t, heading=self.graph.stations[self.legs[x][0][1]].rz, then=self._then(x, 0))

    def _dwell(self, x, t):
        since, (key, station, earliest, duration, hold) = self.docked[x]
        if (hold and x in self.gone) or (not hold and t - since >= duration):
            self._leave(x, t)

    def _leave(self, x, t, abandoned=False):
        # The leg it was docked for, done: off its legs (its unit's next plan may have taken it off already).
        since, leg = self.docked.get(x, (t, ("", "", 0.0, 0.0, False)))
        station = leg[1]
        self.legs[x] = [g for g in self.legs[x] if (g[0], g[1]) != (leg[0], leg[1])]   # (a step failed there is
        # planned again at another station under the same name: that one stays)
        self.docked.pop(x, None)
        self.gone.discard(x)
        self.coord.pin(x, False)
        self.events.append((t, x, "abandoned" if abandoned else "left", station))

    def _home(self, x, t):
        chain = self._chain(self.end)
        place = self._up_to(chain, self.at.get(x), x, first=0)
        if place is not None:
            self._send(x, place, self.graph.stations[self.end].rz, t, heading=self.home_rz)

    def _up_to(self, chain, here, x, first):
        """In ``chain`` (a dock, then its queue), the place nearest the dock (from ``first`` on) that ``x``
        can get to without passing another: from where it is (its tail if it is not in it) forwards as long
        as the places are free. None: no nearer place free."""
        rank = chain.index(here) if here in chain else len(chain)
        best = None
        for i in range(rank - 1, first - 1, -1):
            if self._taken(chain[i], x):
                break
            best = i
        return None if best is None else chain[best]

    def _then(self, x, after=0):
        """The stations of the shuttle's legs after its leg ``after`` (``trips`` of them at most)."""
        if not self.trips:
            return ()
        return tuple(leg[1] for leg in self.legs[x][after:] if leg[1] in self.graph.stations)[:self.trips]

    def _next_rz(self, x, after=0):
        """The way the shuttle's next station after its leg ``after`` wants it turned (deg), or None."""
        for leg in self.legs[x][after + 1:]:
            st = self.graph.stations.get(leg[1])
            if st is not None:
                return st.rz
        return None

    def _send(self, x, place, rz_deg, t, visit=None, heading=None, then=(), turned=False):
        if t < self.retry_at.get(x, 0.0):
            return
        p = self.graph.places[place] if place in self.graph.places else _At(*self.buffers[place])
        r = self.driver.read()[x]
        if r.state == "fault":
            # Stopped by the PMC (an obstacle): the stop cleared, its fault forgotten, sent again in a second.
            self.events.append((t, x, "stopped", r.detail))
            try:
                self.driver.stop(x)
            except Exception as e:  # noqa: BLE001
                self.events.append((t, x, "fault", f"not cleared: {e}"))
            self.retry_at[x] = t + 1.0
            return
        self.coord.check_xbot(x, clear=True)
        rz = math.radians(rz_deg) if rz_deg is not None else r.rz
        self.moving[x] = place

        def finished(ok, error, results, x=x, place=place):
            self.moving.pop(x, None)
            self.visiting.pop(x, None)
            if ok:
                self.at[x] = place
            else:
                rd = self.driver.read()[x]
                self.at[x] = self._where(rd.x, rd.y)
                self.retry_at[x] = self._now + 1.0        # not sent again at once
                self.events.append((self._now, x, "fault", f"to {place}: {getattr(error, 'name', error)}"))
        if visit is not None:
            aside = [self.graph.place_at(bx, by) for bx, by in self.buffers.values()]
            more = {"then": then} if then else {}
            error = self.coord.visit(x, self._chain(visit), finished, aside=[a for a in aside if a], **more)
            self.visiting[x] = visit
        else:
            more = {"heading": heading} if (self.lookahead or turned) and heading is not None else {}
            if then:
                more["then"] = then
            error = self.coord.submit(x, self._Pose(p.x, p.y, rz), finished, **more)
        if getattr(error, "value", error):
            self.moving.pop(x, None)
            self.visiting.pop(x, None)
            self.events.append((t, x, "refused", f"to {place}: {getattr(error, 'name', error)}"))
            self.retry_at[x] = t + 1.0
            return
        self.at[x] = None
        self.replans += 1

    def _where(self, x, y):
        """The place a shuttle standing here is on: a buffer by its buffer name (in free mode a buffer is a
        slot of the graph too), else the graph's place, else None."""
        return self._buffer_at(x, y) or self.graph.place_at(x, y)

    def _buffer_at(self, x, y):
        return next((b for b, (bx, by) in self.buffers.items() if abs(bx - x) < 0.002 and abs(by - y) < 0.002), None)

    @property
    def ways(self) -> dict:
        """Each shuttle's way ahead as the coordinator plans it now (mm), for the live window."""
        found = {}
        for x in self.shuttles:
            if hasattr(self.coord, "way"):
                pts = list(self.coord.way(x))
            else:
                agent = self.coord.agents.get(x)
                if agent is None:
                    continue
                pts = [self.coord.layout.center(a.to) for a in agent.actions]
            found[x] = [(px * 1000, py * 1000) for px, py in pts]
        return found

    @property
    def goals(self) -> dict:
        """Where each moving shuttle is sent (mm), routed there yet or not, for the live window."""
        found = {}
        for x, to in self.moving.items():            # (a buffer is no place of the graph's: its own name)
            px, py = self.buffers[to] if to in self.buffers else (self.graph.places[to].x, self.graph.places[to].y)
            found[x] = (px * 1000, py * 1000)
        return found

    def _schedule(self, x, t):
        """The times the table expects (the route graph's travel times, with slack)."""
        if self._times is None:
            self._times = {(leg["fromStation"], leg["toStation"]): leg["seconds"] for leg in PlannedTablePort.travel(self)}
        out, when, here = [], t, None
        place = self.at.get(x) or self.moving.get(x)
        here = next((n for n, st in self.graph.stations.items() if place in self._chain(n)), None)
        for key, station, earliest, duration, hold in self.legs[x]:
            go = self._times.get((here, station), 5.0) if here else 5.0
            arrive = when + go * self.slack + self.slack_s
            start = max(arrive, earliest - self.t0 if earliest else 0.0)
            out.append((station, arrive + self.t0, start + self.t0, start + duration + self.t0))
            when, here = start + duration, station
        return out


class _OneRead:
    """The table's driver, read once a tick: every read in the port's tick (its own, the planner's and its
    executor's) is the reading taken at its start. Live a PMC read takes about 16 ms and a tick read it two to
    three times (4 Dec: the port ticked every 36 ms, not every 20 ms as asked). Outside a tick, a read is the
    table's as it is."""

    def __init__(self, driver):
        self._driver = driver
        self._held = None

    def __getattr__(self, name):
        return getattr(self._driver, name)

    def hold(self) -> None:
        self._held = self._driver.read()

    def release(self) -> None:
        self._held = None

    def read(self):
        held = self._held
        return held if held is not None else self._driver.read()


class _At:
    """A buffer slot as a place (its centre, m)."""

    def __init__(self, x, y):
        self.x, self.y = x, y


class _NoTracks:
    tracks: dict = {}

    def current(self, x):
        return None
