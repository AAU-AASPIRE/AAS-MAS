"""The planar table's transport agent (mas-framework.md 5.8, the planned mode of planar-controller's
``planar/planned.py``): it carries the units between the stations they negotiated.

The product agents negotiate their stations with the resource agents as before (quotes, bookings by
priority). Then each hands its booked plan to the transport agent, which has the table route the unit's
shuttle along it, around every other shuttle, and gives back the times the table expects:

| Key (served) | Asked by | Gives |
| --- | --- | --- |
| ``transport/<name>/shuttle`` | a product agent, once: ``{unit}`` | the shuttle it carries the unit on (one free in the Infeed's queue), or none yet |
| ``transport/<name>/plan`` | a product agent, after each plan: ``{unit, priority, legs: [{step, agent, start, duration}], last}`` | the table's times for each station: ``{schedule: [{agent, station, arrive, start, end}]}`` |
| ``transport/<name>/go`` | a product agent: ``{unit}``, its step at the station done (or failed) | the shuttle leaves the station |
| ``transport/<name>/release`` | a product agent at its end: ``{unit}`` | the shuttle is free once back in the Infeed's queue (a unit that did not finish: to the Outfeed first) |
| ``transport/<name>/travel`` (published, kept) | the product agents, for their quotes | the table's travel times between the stations (``TableTravel``) |

Events: ``Docked`` (``unit``, ``agent``, ``station``, ``shuttle``) when a shuttle is at a station's dock: the
product agent then calls for proposals there. The unit's priority (its key: product state first) ranks
its shuttle on the table: a filled open vial's route is made before a closed one's.

The table itself is behind a ``TablePort``: in this process (``PlannedTablePort``, planar's library on its
simulated driver or Planar Motor's PMC), or later over OPC UA from the controller.
"""
from __future__ import annotations

import asyncio
import json
import math
from typing import Protocol

from aaspire_mas import Agent, Periodic
from aaspire_mas.agent import NOTHING
from aaspire_mas.protocols.events import Events

DOCKED = "Docked"
SHUTTLE_FAULT = "ShuttleFault"        # a unit's shuttle is out of service: its unit cannot go on
STATION_BLOCKED = "StationBlocked"    # a shuttle out of service stands on a station's dock: no one can dock there
INFEED, OUTFEED = "Infeed", "Outfeed"


class TablePort(Protocol):
    """What the transport agent needs of the table (times in the agent's clock, seconds)."""
    shuttles: list[int]

    def start(self, now: float) -> None: ...                                     # pragma: no cover

    def submit(self, shuttle: int, priority: tuple, legs: list[tuple], end: str | None, now: float) -> list[tuple]:
        """legs: (key, station, earliest, duration, hold); the shuttle's (station, arrive, start, end)."""

    def reroute(self, shuttle: int, legs: list[tuple], end: str | None, now: float) -> list[tuple]: ...  # pragma: no cover

    def go(self, shuttle: int, now: float) -> None: ...                          # pragma: no cover

    def tick(self, now: float) -> list[tuple]:
        """Move the shuttles on; what happened since: (time, shuttle, what, station)."""

    def idle(self, shuttle: int) -> bool: ...                                    # pragma: no cover

    def queue_rank(self, shuttle: int) -> int: ...                               # pragma: no cover

    def travel(self) -> list[dict]: ...                                          # pragma: no cover


class TransportAgent(Agent):
    kind = "transport"

    def __init__(self, address: str, port: TablePort, stations: dict[str, str], load_s: float = 2.0,
                 unload_s: float = 2.0, period: float = 0.05, threaded: bool = False, previous=None, runtime=None):
        """``stations``: resource agent -> the table's station it stands at. ``threaded``: the table on a
        thread of its own, one call at a time (on the wall clock: a plan that takes seconds must not stop
        the agents' clock; in simulated time not, its clock would run on meanwhile)."""
        super().__init__(address, runtime)
        self.threaded = threaded
        self._lock = asyncio.Lock()
        self.port, self.stations, self.period = port, dict(stations), period
        self.agents = {s: a for a, s in self.stations.items()}
        self.load_s, self.unload_s = load_s, unload_s
        self.units: dict[str, int] = {}              # unit -> its shuttle
        self.loaded: set[str] = set()                # units through the Infeed
        self.loaded_at: dict[str, float] = {}        # when each was loaded (it left the Infeed: open from then)
        if previous is not None:                     # restarted after a crash: what it carried, it carries still
            self.units, self.loaded, self.loaded_at = previous.units, previous.loaded, previous.loaded_at
        self.events = Events(self)
        self.context.update(resource=address)

    def describe(self) -> dict:
        return {"shuttles": self.port.shuttles, "units": self.units, "stations": self.stations}

    async def prepare(self) -> None:
        self.port.start(self.clock.now())

    async def setup(self) -> None:
        for action, handler in (("shuttle", self._shuttle), ("plan", self._plan), ("go", self._go),
                                ("release", self._release)):
            await self.serve(f"transport/{self.address}/{action}", handler)
        self.publishes(f"transport/{self.address}/travel", f"events/{DOCKED}/{self.address}",
                       f"events/{SHUTTLE_FAULT}/{self.address}", f"events/{STATION_BLOCKED}/{self.address}")
        await self.runtime.transport.publish(f"transport/{self.address}/travel", json.dumps(self.port.travel()).encode(),
                                             keep=True, history=1)
        self.add_behaviour(Tick(self.period))

    async def _table(self, call, *args):
        """A call on the table: here, or on its thread (one at a time)."""
        if not self.threaded:
            return call(*args)
        async with self._lock:
            return await asyncio.to_thread(call, *args)

    # served -------------------------------------------------------------------------------------------

    def _owner(self, shuttle: int) -> str | None:
        return next((u for u, s in self.units.items() if s == shuttle), None)

    async def _shuttle(self, request) -> bytes:
        unit = json.loads(request.payload or b"{}").get("unit", "")
        if unit not in self.units:
            idle = await self._table(lambda: {s: self.port.idle(s) for s in self.port.shuttles})
            ranks = await self._table(lambda: {s: self.port.queue_rank(s) for s in self.port.shuttles})
            free = [s for s in self.port.shuttles if self._owner(s) is None and idle[s]]
            if not free:
                return json.dumps({"shuttle": None, "why": "no shuttle free"}).encode()
            self.units[unit] = min(free, key=ranks.get)                  # the one nearest the Infeed's dock
            self.decide("shuttle", self.units[unit], alternatives=free, criteria="free, nearest the Infeed's dock",
                        unit=unit)
        return json.dumps({"shuttle": self.units[unit]}).encode()

    def _legs(self, unit: str, legs: list[dict], last: bool) -> list[tuple]:
        """The table's visits for the unit (each named by unit and step: the table keeps a visit while it is
        planned, and a shuttle carries one unit after another)."""
        found = [] if unit in self.loaded else [(f"{unit}:infeed", INFEED, 0.0, self.load_s, False)]   # loading: timed
        for leg in legs:
            station = self.stations.get(leg["agent"])
            if station is None:
                raise KeyError(f"{leg['agent']} is at no station of the table")
            found.append((f"{unit}:{leg['step']}", station, float(leg["start"]), float(leg["duration"]), True))
        if last:
            found.append((f"{unit}:outfeed", OUTFEED, 0.0, self.unload_s, False))
        return found

    async def _plan(self, request) -> bytes:
        asked = json.loads(request.payload or b"{}")
        unit = asked["unit"]
        shuttle = self.units.get(unit)
        if shuttle is None:
            return json.dumps({"error": f"{unit} has no shuttle"}).encode()
        legs = self._legs(unit, asked.get("legs", []), bool(asked.get("last")))
        priority = tuple(asked.get("priority") or (math.inf,))
        schedule = await self._table(self.port.submit, shuttle, priority, legs, INFEED, self.clock.now())
        answer = [{"agent": self.agents.get(station, station), "station": station, "arrive": a, "start": b, "end": c}
                  for station, a, b, c in schedule]
        self.trace("table", event="routed", unit=unit, shuttle=shuttle,
                   route=" > ".join(f"{s['station']} {s['arrive'] - self.clock.now():+.1f}" for s in answer))
        return json.dumps({"schedule": answer}).encode()

    async def _go(self, request) -> bytes:
        unit = json.loads(request.payload or b"{}").get("unit", "")
        if unit in self.units:
            await self._table(self.port.go, self.units[unit], self.clock.now())
        return b"{}"

    async def _release(self, request) -> bytes:
        asked = json.loads(request.payload or b"{}")
        unit = asked.get("unit", "")
        shuttle = self.units.pop(unit, None)
        self.loaded.discard(unit)
        if shuttle is not None and not asked.get("complete", True):
            # It did not finish (failed, quarantined): the shuttle takes it off the line at the Outfeed.
            await self._table(self.port.reroute, shuttle, [(f"{unit}:outfeed", OUTFEED, 0.0, self.unload_s, False)],
                              INFEED, self.clock.now())
            self.trace("table", event="rerouted", unit=unit, shuttle=shuttle, to=OUTFEED)
        return b"{}"

    # the table moving ---------------------------------------------------------------------------------

    async def tick(self) -> None:
        if self.threaded and self._lock.locked():
            return                                        # the table busy (a plan): this tick passed over
        for when, shuttle, what, station in await self._table(self.port.tick, self.clock.now()):
            unit = self._owner(shuttle)
            if what == "arrived":
                self.trace("table", event="docked", shuttle=shuttle, station=station, unit=unit)
                if unit is not None and station in self.agents:          # (not the Infeed, the Outfeed)
                    await self.events.publish(DOCKED, unit=unit, shuttle=shuttle, station=station,
                                              agent=self.agents[station])
            elif what == "left":
                if station == INFEED and unit is not None:
                    self.loaded.add(unit)
                    self.loaded_at.setdefault(unit, when)
                self.trace("table", event="left", shuttle=shuttle, station=station, unit=unit)
            elif what == "blocked":
                self.trace("table", event="blocked", shuttle=shuttle, station=station)
                if station in self.agents:
                    await self.events.publish(STATION_BLOCKED, agent=self.agents[station], station=station,
                                              shuttle=shuttle)
            elif what == "out":
                self.trace("table", event="out", shuttle=shuttle, detail=str(station), unit=unit)
                if unit is not None:
                    await self.events.publish(SHUTTLE_FAULT, unit=unit, shuttle=shuttle, detail=str(station))
            elif what in ("late", "planned", "unplanned", "fault", "refused", "abandoned"):
                self.trace("table", event=what, shuttle=shuttle, detail=str(station), unit=unit)


class Tick(Periodic):
    matches = NOTHING
    critical = False

    async def run(self) -> None:
        await self.agent.tick()
