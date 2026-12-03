"""The planar table's transport agent (mas-framework.md 5.8; plan-mas-demo.md, section 3): one for the
table, a resource like the others. It offers **Transporting** (``cap/Transporting/<name>``); its shuttles
are its means and the units' carriers.

A product agent asks it as it asks a station:

| Message | From the product agent | The transport agent |
| --- | --- | --- |
| quote (``requestQuote``) | Transporting from a station to another | **Ready** with the travel time (the route graph's, with slack) and the earliest pickup; **Unavailable** with no shuttle in service |
| ``book`` / ``renew`` / ``confirm`` / ``cancel`` | the leg to each step's station, beside the step's booking (firm for the next, tentative after) | its booking list; legs do not conflict (each unit has its shuttle) |
| call for proposals (binding) | the leg due: to a station (``To``: its agent), to a waiting place (``wait``) or off the line (``Outfeed``), with the station's booked start and the unit's priority | a **proposal** naming the unit's shuttle (a free one on its first leg, the one nearest the Infeed's dock); a **refusal**: no shuttle free (busy: ask again), the unit's shuttle out of service, the station blocked |
| accept | | the shuttle sets off (from the station it was held at, if any), routed among the others by priority; **informConfirm** when it is docked at the station (or waiting, or unloaded at the Outfeed), **failure** if it cannot get there |

It publishes the travel times between the stations (``transport/<name>/travel``, kept; ``TableTravel``): each
the quickest way in time from one dock to the other, routed alone on the route graph with its turns (a
shortest path, as Dijkstra's), with slack; a unit costs its plans with them without asking for every pair. A unit released
(``Released``) gives its shuttle back. Events: ``ShuttleFault`` (``unit``, ``shuttle``) when a shuttle goes
out of service, ``StationBlocked`` when one stands on a station's dock for good.

A shuttle holds its unit at a station from docking until its unit's next leg is accepted: the unit's
step there happens in between. The table itself is behind a ``TablePort`` (``planar_port.py``): planar's
library in this process, on its simulated driver or Planar Motor's PMC.
"""
from __future__ import annotations

import asyncio
import json
import math
from typing import Protocol

from aaspire_mas import Agent, Cyclic, Periodic
from aaspire_mas.agent import NOTHING
from aaspire_mas.message import I40Message
from aaspire_mas.protocols import bidding as b
from aaspire_mas.protocols.bookings import (BOOKING, CANCEL, BookingList, Bookings, answer as booking_answer,
                                            values_of as booking_values)
from aaspire_mas.protocols.cnp import Awards, Calls, serve_calls
from aaspire_mas.protocols.events import RELEASED, Events
from aaspire_mas.protocols.planning import timing_of
from aaspire_mas.protocols.quotes import CANNOT_DO, QUOTE, QUOTING, READY, REQUEST, UNAVAILABLE, Quote

from .resource import required_of

TRANSPORTING = "Transporting"
DOCKED = "Docked"                     # (no longer published: the leg's informConfirm says it)
SHUTTLE_FAULT = "ShuttleFault"        # a unit's shuttle is out of service: its unit cannot go on
STATION_BLOCKED = "StationBlocked"    # a shuttle out of service stands on a station's dock: no one can dock there
LEG_HELD_UP = "LegHeldUp"             # a unit's shuttle waits to get into the station of its leg (its dock taken);
                                      # held=False: it moves on again
INFEED, OUTFEED, WAIT = "Infeed", "Outfeed", "wait"
QUOTE_SECONDS = 60.0
DECISION_SECONDS = 60.0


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

    def settling(self, shuttle: int) -> bool:
        """Nothing left to do, but still moving up the end station's queue (ranked where it is going)."""
        return False

    def travel(self) -> list[dict]: ...                                          # pragma: no cover


class LegFailed(Exception):
    pass


def _values(elements: list[dict]) -> dict:
    return {e.get("idShort"): e.get("value") for e in elements if e.get("modelType") == "Property"}


def _reason(why: str, busy: bool = False) -> list[dict]:
    found = [{"modelType": "MultiLanguageProperty", "idShort": "Reason", "value": [{"language": "en", "text": why}]}]
    if busy:
        found.append({"modelType": "Property", "idShort": "Busy", "valueType": "xs:boolean", "value": "true"})
    return found


def _prop(name: str, value) -> dict:
    kind = "xs:double" if isinstance(value, float) else "xs:integer" if isinstance(value, int) else "xs:string"
    return {"modelType": "Property", "idShort": name, "valueType": kind, "value": str(value)}


class TransportAgent(Agent):
    kind = "transport"
    protocols = ((b.BIDDING, b.PROVIDER), (QUOTING, b.PROVIDER), (BOOKING, b.PROVIDER))

    def __init__(self, address: str, port: TablePort, stations: dict[str, str], load_s: float = 2.0,
                 unload_s: float = 2.0, period: float = 0.05, threaded: bool = False, previous=None, runtime=None):
        """``stations``: resource agent -> the table's station it stands at. ``threaded``: the table on a
        thread of its own, one call at a time (on the wall clock: a plan that takes seconds must not stop
        the agents' clock; in simulated time not, its clock would run on meanwhile)."""
        super().__init__(address, runtime)
        self.threaded = threaded
        self._lock = asyncio.Lock()
        self._choosing = asyncio.Lock()              # a shuttle chosen and promised in one go (calls overlap)
        self.port, self.stations, self.period = port, dict(stations), period
        self.agents = {s: a for a, s in self.stations.items()}
        self.load_s, self.unload_s = load_s, unload_s
        self.units: dict[str, int] = {}              # unit -> its shuttle
        self.loaded: set[str] = set()                # units through the Infeed
        self.loaded_at: dict[str, float] = {}        # when each was loaded (it left the Infeed: open from then)
        self.first_start: dict[str, float] = {}      # not loaded yet: its first station's booked start
        self.bookings = BookingList()
        self.performing: dict[str, tuple[I40Message, str, str]] = {}   # unit: (its leg's accept, station, step)
        self.held: set[str] = set()                                       # units whose shuttle is held up (said)
        self._resume: dict[str, tuple[I40Message, str, str]] = {}
        if previous is not None:                     # restarted after a crash: what it carried, it carries still
            self.units, self.loaded, self.loaded_at = previous.units, previous.loaded, previous.loaded_at
            self.bookings = previous.bookings
            self._resume = dict(previous.performing)  # the legs under way: answered when they end
        self.proposed: dict[str, tuple[str, int, float, dict]] = {}   # by conversation: (unit, shuttle, until, the call)
        self.legs: dict[str, tuple[str, asyncio.Future]] = {}    # unit: (the station its leg goes to, its end)
        self.out: set[int] = set()                   # shuttles out of service
        self.blocked: set[str] = set()               # stations blocked for good
        self.events = Events(self)
        self.context.update(resource=address)

    def key(self) -> str:
        return f"cap/{TRANSPORTING}/{self.address}"

    def describe(self) -> dict:
        return {"offers": [TRANSPORTING], "shuttles": self.port.shuttles, "units": self.units,
                "stations": self.stations, "out": sorted(self.out)}

    async def prepare(self) -> None:
        self.port.start(self.clock.now())

    async def setup(self) -> None:
        for behaviour in (Calls(), Awards(), Bookings(), Tick(self.period), Released()):
            self.add_behaviour(behaviour)
        await serve_calls(self, self.key())
        self._released = await self.events.subscribe(RELEASED, history=False)
        self.publishes(f"transport/{self.address}/travel", f"events/{SHUTTLE_FAULT}/{self.address}",
                       f"events/{STATION_BLOCKED}/{self.address}", f"events/{LEG_HELD_UP}/{self.address}")
        await self.runtime.transport.publish(f"transport/{self.address}/travel", json.dumps(self.port.travel()).encode(),
                                             keep=True, history=1)
        for unit, (accept, station, step) in self._resume.items():   # the table carries them on meanwhile
            self.spawn(self._answer_when_there(unit, accept, station, step), f"leg of {unit}")
        self._resume = {}

    async def _table(self, call, *args):
        """A call on the table: here, or on its thread (one at a time)."""
        if not self.threaded:
            return call(*args)
        async with self._lock:
            return await asyncio.to_thread(call, *args)

    def _owner(self, shuttle: int) -> str | None:
        return next((u for u, s in self.units.items() if s == shuttle), None)

    def _station(self, to: str) -> str:
        if to in (OUTFEED, WAIT, INFEED):
            return to
        station = self.stations.get(to)
        if station is None:
            raise LegFailed(f"{to} is at no station of the table")
        return station

    # Quotes and bookings ------------------------------------------------------------------------------

    async def answer(self, message: I40Message) -> I40Message | None:
        """A quote request (served under its key beside the calls)."""
        if message.type != REQUEST:
            return message.answer(b.NOT_UNDERSTOOD, [], b.PROVIDER)
        values, now = _values(message.elements), self.clock.now()
        in_service = [s for s in self.port.shuttles if s not in self.out]
        if required_of(message.elements) != TRANSPORTING:          # asked of every resource: not for it
            quote = Quote(CANNOT_DO, self.address, self.address, valid_until=now + QUOTE_SECONDS,
                          reasons=[f"{self.address} offers {TRANSPORTING} only"])
        elif not in_service:
            quote = Quote(UNAVAILABLE, self.address, self.address, valid_until=now + QUOTE_SECONDS,
                          reasons=["no shuttle in service"])
        else:
            after, _, _ = timing_of(message.elements)
            times = {(t["fromStation"], t["toStation"]): t["seconds"] for t in self.port.travel()}
            frm, to = str(values.get("From") or INFEED), str(values.get("To") or "")
            seconds = times.get((self.stations.get(frm, frm), self.stations.get(to, to)), 5.0)
            quote = Quote(READY, self.address, self.address, valid_until=now + QUOTE_SECONDS)
            quote.skill, quote.duration, quote.earliest = TRANSPORTING, seconds, max(after, now)
        return message.answer(QUOTE, [quote.element()], b.PROVIDER)

    async def booking(self, message: I40Message) -> I40Message:
        """A leg booked like a step at a station, but legs do not conflict: each unit has its shuttle (the
        shuttles are the WIP limit), and the table routes them among each other. A leg under way whose booking
        its unit gives back (it chose another station while its shuttle waited) is stopped: its shuttle stays
        where it is, the leg fails with the reason, and the unit asks for its next leg."""
        if message.type == CANCEL:
            booking = self.bookings.bookings.get(str(booking_values(message.elements).get("BookingId")))
            if booking is not None and self.performing.get(booking.unit, (None, None, None))[2] == booking.step:
                await self._give_back(booking.unit)
        found = booking_answer(self.bookings, message, self.clock.now())
        for element in found.elements:
            if element.get("idShort") == "Conflicts":
                element["value"] = []
        return found

    # The contract net ---------------------------------------------------------------------------------

    async def propose(self, call: I40Message) -> I40Message | None:
        if b.expired(call, self.clock.now()):
            return None
        if required_of(call.elements) != TRANSPORTING:              # asked of every resource: not for it
            return call.answer(b.REFUSE, _reason(f"{self.address} offers {TRANSPORTING} only"), b.PROVIDER)
        values = _values(call.elements)
        unit = str(call.context.get("unit") or call.sender)
        to = str(values.get("To") or "")
        try:
            station = self._station(to)
        except LegFailed as e:
            return call.answer(b.REFUSE, _reason(str(e)), b.PROVIDER)
        if station in self.blocked:
            return call.answer(b.REFUSE, _reason(f"{to} is blocked (a shuttle out of service on its dock)"), b.PROVIDER)
        shuttle = self.units.get(unit)
        if shuttle is not None and shuttle in self.out:
            return call.answer(b.REFUSE, _reason(f"its shuttle {shuttle} is out of service"), b.PROVIDER)
        if shuttle is None and station == OUTFEED:     # never loaded: nothing to carry off
            return call.answer(b.REFUSE, _reason("it is on no shuttle"), b.PROVIDER)
        async with self._choosing:
            # Chosen and promised (proposed) in one go: on the wall clock the table answers on its thread,
            # and another call coming meanwhile must not be given the same free shuttle.
            if shuttle is None:
                shuttle = await self._free_shuttle(unit)
                if shuttle is None:
                    return call.answer(b.REFUSE, _reason("no shuttle free", busy=True), b.PROVIDER)
            self.proposed[call.conversation] = (unit, shuttle, self.clock.now() + DECISION_SECONDS, values)
        return call.answer(b.PROPOSAL, [{"modelType": "SubmodelElementCollection", "idShort": "Offer", "value": [
            _prop("Resource", self.address), _prop("Skill", TRANSPORTING), _prop("Shuttle", int(shuttle)),
            _prop("To", to)]}], b.PROVIDER)

    async def _free_shuttle(self, unit: str) -> int | None:
        """A shuttle for a unit's first leg: empty, in service, nearest the Infeed's dock (taken now, so
        that two units asking at once do not get the same one). The queue goes in its order: one still moving
        up it (home) counts by the place it is going to, and is as free as one standing there; none further
        back is given before it, which would have to pass it. Refused (busy: the unit asks again) only when
        none is empty."""
        taken = {p[1] for p in self.proposed.values()} | set(self.units.values()) | self.out
        idle = await self._table(lambda: {s: self.port.idle(s) for s in self.port.shuttles})
        settling = await self._table(lambda: {s: getattr(self.port, "settling", lambda _: False)(s)
                                              for s in self.port.shuttles})
        ranks = await self._table(lambda: {s: self.port.queue_rank(s) for s in self.port.shuttles})
        free = [s for s in self.port.shuttles if s not in taken and (idle[s] or settling[s])]
        if not free:
            return None
        chosen = min(free, key=ranks.get)
        self.decide("shuttle", chosen, alternatives=free, criteria="free, nearest the Infeed's dock", unit=unit)
        return chosen

    async def rejected(self, decision: I40Message) -> None:
        self.proposed.pop(decision.conversation, None)

    async def perform(self, accept: I40Message) -> list[dict]:
        unit, shuttle, _, values = self.proposed.pop(accept.conversation, ("", None, 0.0, {}))
        if shuttle is None:
            raise LegFailed("the proposal had lapsed")
        to = str(values.get("To") or "")
        station = self._station(to)
        start = float(values.get("Start") or 0.0)
        duration = float(values.get("Duration") or 0.0)
        priority = str(values.get("Priority") or "")
        priority_key = tuple(json.loads(priority)) if priority else (math.inf,)
        self.units[unit] = shuttle
        if unit not in self.loaded and station not in (OUTFEED, WAIT):
            self.first_start[unit] = start
        legs = [] if unit in self.loaded else [(f"{unit}:infeed", INFEED, 0.0, self.load_s, False)]   # loading
        if station == OUTFEED:
            legs.append((f"{unit}:outfeed", OUTFEED, 0.0, self.unload_s, False))
        elif station == WAIT:
            legs.append((f"{unit}:wait", WAIT, 0.0, 0.0, False))
        else:
            legs.append((f"{unit}:{to}", station, start, duration, True))
        step = str(values.get("Step") or "")
        self.bookings.mark(unit, step, "started")
        self.performing[unit] = (accept, station, step)
        await self._table(self.port.go, shuttle, self.clock.now())          # held at a station: it leaves now
        await self._table(self.port.submit, shuttle, priority_key, legs, INFEED, self.clock.now())
        self.trace("table", event="leg", unit=unit, shuttle=shuttle, to=to, station=station)
        return await self._there(unit, station, step)

    async def _give_back(self, unit: str) -> None:
        """The unit's leg under way stopped, where its shuttle is (not if it has just got there)."""
        target, ended = self.legs.get(unit, (None, None))
        shuttle = self.units.get(unit)
        if ended is None or ended.done() or shuttle is None:
            return
        await self._table(self.port.reroute, shuttle, [], INFEED, self.clock.now())
        self.trace("table", event="given back", shuttle=shuttle, station=target, unit=unit)
        self._end(unit, error="its unit gave the leg back (it chose again)")

    async def _there(self, unit: str, station: str, step: str) -> list[dict]:
        """Until the unit's leg has ended: its result (raises if it failed)."""
        ended = asyncio.get_running_loop().create_future()
        self.legs[unit] = (station, ended)
        started = self.clock.now()
        try:
            await ended
        except asyncio.CancelledError:          # the agent stopped (a crash): its next incarnation answers
            self.legs.pop(unit, None)
            raise
        except Exception:
            self.legs.pop(unit, None)
            self.performing.pop(unit, None)
            raise
        self.legs.pop(unit, None)
        self.performing.pop(unit, None)
        self.bookings.mark(unit, step, "done")
        shuttle = self.units.get(unit)
        if station == OUTFEED:                                       # unloaded: the shuttle goes home
            self.units.pop(unit, None)
            self.loaded.discard(unit)
        return [{"modelType": "SubmodelElementCollection", "idShort": "Result", "value": [
            _prop("Shuttle", int(shuttle) if shuttle is not None else -1), _prop("Station", station),
            _prop("Seconds", round(self.clock.now() - started, 3))]}]

    async def _answer_when_there(self, unit: str, accept: I40Message, station: str, step: str) -> None:
        """A leg its last incarnation accepted: answered on the same conversation when it ends."""
        self.performing[unit] = (accept, station, step)
        try:
            answer = accept.answer(b.DONE, await self._there(unit, station, step), b.PROVIDER)
        except Exception as e:  # noqa: BLE001 (the unit is told why)
            answer = accept.answer(b.FAILED, _reason(f"{type(e).__name__}: {e}"), b.PROVIDER)
        await self.send(answer)

    def _end(self, unit: str | None, station: str | None = None, error: str | None = None) -> None:
        """A unit's leg ended: there (its station reached), or failed."""
        if unit is None or unit not in self.legs:
            return
        target, ended = self.legs[unit]
        if ended.done():
            return
        if error is not None:
            ended.set_exception(LegFailed(error))
        elif station == target:
            ended.set_result(station)

    # the table moving ---------------------------------------------------------------------------------

    async def tick(self) -> None:
        if self.threaded and self._lock.locked():
            return                                        # the table busy (a plan): this tick passed over
        for when, shuttle, what, station in await self._table(self.port.tick, self.clock.now()):
            unit = self._owner(shuttle)
            if what == "arrived":
                self.trace("table", event="docked", shuttle=shuttle, station=station, unit=unit)
                if station != OUTFEED:
                    self._end(unit, station)
            elif what == "left":
                if station == INFEED and unit is not None:
                    self.loaded.add(unit)
                    self.first_start.pop(unit, None)
                    self.loaded_at.setdefault(unit, when)
                if station == OUTFEED:
                    self._end(unit, OUTFEED)                  # unloaded
                self.trace("table", event="left", shuttle=shuttle, station=station, unit=unit)
            elif what == "blocked":
                self.blocked.add(station)
                self.trace("table", event="blocked", shuttle=shuttle, station=station)
                for other, (target, _) in list(self.legs.items()):
                    if target == station and self.units.get(other) != shuttle:
                        self._end(other, error=f"{self.agents.get(station, station)} is blocked (a shuttle out "
                                               f"of service on its dock)")
                if station in self.agents:
                    await self.events.publish(STATION_BLOCKED, agent=self.agents[station], station=station,
                                              shuttle=shuttle)
            elif what == "out":
                self.out.add(shuttle)
                self.trace("table", event="out", shuttle=shuttle, detail=str(station), unit=unit)
                self._end(unit, error=f"its shuttle {shuttle} is out of service ({station})")
                if unit is not None:
                    await self.events.publish(SHUTTLE_FAULT, unit=unit, shuttle=shuttle, detail=str(station))
            elif what in ("late", "planned", "unplanned", "fault", "refused", "abandoned"):
                self.trace("table", event=what, shuttle=shuttle, detail=str(station), unit=unit)
        await self._held_up()
        await self._in_order()

    async def _held_up(self) -> None:
        """A unit's shuttle waiting to get into the station of its leg (``port.held_up``): said once each time
        (``LegHeldUp``), so that the unit can choose again, and once when it moves on (``held=False``: live,
        3 Dec, a unit chose again on its way, its shuttle long moving, from the times of where it had been
        held). Not for the Outfeed: there is no other."""
        held_up = getattr(self.port, "held_up", None)
        if held_up is None:
            return
        self.held &= set(self.legs)                       # (a leg ended: its unit no longer held)
        shuttles = {unit: self.units.get(unit) for unit in self.legs}
        # every unit's in one call on the table (on its thread: one hop, not one a unit, each waiting its turn)
        stations = await self._table(lambda: {u: held_up(s) if s is not None else None for u, s in shuttles.items()})
        for unit, shuttle in shuttles.items():
            station = stations[unit]
            if station in (None, OUTFEED):
                if unit in self.held:
                    self.held.discard(unit)
                    self.trace("table", event="moves on", shuttle=shuttle, unit=unit)
                    await self.events.publish(LEG_HELD_UP, unit=unit, shuttle=shuttle, held=False)
            elif unit not in self.held:
                self.held.add(unit)
                self.trace("table", event="held up", shuttle=shuttle, station=station, unit=unit)
                # with the travel from where its shuttle is now to each station, for the unit's choice
                times = await self._table(self.port.travel_from, shuttle) if hasattr(self.port, "travel_from") else {}
                await self.events.publish(LEG_HELD_UP, unit=unit, shuttle=shuttle, station=station, held=True,
                                          agent=self.agents.get(station, station),
                                          times={self.agents.get(s, s): t for s, t in times.items()})

    async def _in_order(self) -> None:
        """The Infeed's queue in the order of the units' plans: of the units waiting there to be loaded
        (their shuttles standing in it, empty, so one as good as another), the one whose first station is
        booked soonest on the shuttle nearest the dock (the queue goes in its order, so a unit on a shuttle
        further back would keep a free station waiting). Swapped where not."""
        swappable = getattr(self.port, "swappable", None)
        waiting = {u: s for u, s in self.units.items() if u not in self.loaded and u in self.first_start}
        if len(waiting) < 2 or swappable is None:
            return
        ranks = await self._table(lambda: {u: swappable(s) for u, s in waiting.items()})
        units = [u for u in waiting if ranks[u] is not None]
        if len(units) < 2:
            return
        shuttles = [waiting[u] for u in sorted(units, key=lambda u: (ranks[u], waiting[u]))]
        for u, s in zip(sorted(units, key=lambda u: (self.first_start[u], u)), shuttles):
            mine = self.units[u]
            if mine == s:
                continue
            other = self._owner(s)
            await self._table(self.port.swap, mine, s)
            self.units[u], self.units[other] = s, mine
            self.decide("shuttle", s, alternatives=[mine, s], unit=u, swapped_with=other,
                        criteria="the Infeed's queue in the order of the units' booked starts")


class Tick(Periodic):
    matches = NOTHING
    critical = False

    async def run(self) -> None:
        await self.agent.tick()


class Released(Cyclic):
    """A unit released: its shuttle given back (once it has left the Outfeed, or at once if it never got
    there: a person takes the unit off), its legs' bookings dropped."""
    matches = NOTHING
    critical = False

    async def run(self) -> None:
        agent: TransportAgent = self.agent
        event = await agent._released.get()
        if event is None:
            return
        unit = str(event.data.get("unit") or "")
        agent.bookings.drop(unit)
        if unit in agent.units and unit not in agent.legs:
            shuttle = agent.units.pop(unit)
            agent.loaded.discard(unit)
            if shuttle not in agent.out:                  # held somewhere: let go, home
                await agent._table(agent.port.go, shuttle, agent.clock.now())
                await agent._table(agent.port.reroute, shuttle, [], INFEED, agent.clock.now())
