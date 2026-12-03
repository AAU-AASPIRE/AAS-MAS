"""A unit's plan (mas-framework.md, 5.1 to 5.6): what a product agent asks for, from whom, when.

The unit's steps are a precedence graph (``Graph`` of ``Task``s: a step's id, the keys it is asked
for under, the request's interaction elements, its expected duration, the steps it comes after). The
planner (``Planner.make``) plans a rolling horizon: one unit runs its steps one after another, so a
plan is a sequence.

1. **Quotes**: every step within the horizon (the ready ones and the next ``horizon`` layers of the
   graph) is quoted at once (``requestQuote`` to its keys). A quote says where the station is and the
   windows it plans this unit around (``Busy``), so the start for any arrival is known without asking
   again.
2. **The search**: every sequence of the next 1 + ``horizon`` steps the graph allows, with a station for
   each, is costed: the unit travels from where it is to each station in turn (``TravelModel``; its own
   shuttle, nothing booked), arrives, starts when the station is free for it, finishes after the setup
   and the step. The **policy** chooses the sequence (``POLICIES``, by name): ``earliest-finish`` (the
   default: the horizon's finish, then a built skill before a reconfiguration, then the shorter travel,
   then fewer bookings), ``nearest``, ``fastest``, ``least-loaded``, ``weighted``. The choice is journaled
   with every candidate for the next step (arrival, start, finish, distance) and the policy.
3. **Bookings**: the next step firmly (``confirmed``), the rest tentatively, each at its planned start;
   a booking kept from the last plan when it is the same step at the same resource and start (no
   churn). A booking that overlaps one of a unit **above** this one (``priority``) gives way: the plan is
   made again (the stations' quotes now count the booking above), at most ``yields`` times.
4. **Renewals** (``renew``, every few seconds): the tentative bookings are renewed; a booking that
   lapsed, or one a unit above now overlaps, says the plan must be made again. **Due** (``due``): before
   the unit sets off for its next step, that booking is confirmed again, with the same check.

**Carried** (``carrier``: the table's transport agent, a resource like the stations): each step's leg to
its station is booked there too, beside the step (``leg_of(step)``: from when the unit sets off, for the
travel), firm for the next and tentative after, renewed, confirmed and given back like the steps'.

The binding call for proposals (VDI/VDE 2193-2) is the product agent's, for the next step only, when
it is due; a booking is a plan, the station is the truth on the floor (D35, D37).

**Priority** (5.5): computed, not negotiated: ``priority`` gives the key every agent computes the same
way. Under the ``state`` rule (the default; the user, 1 Dec): by the unit's product state first, a filled
open unit above an open one above a closed one (open, it is exposed to the room; filled and open, the
most; closed, it can wait), then least slack (due − now − remaining work), then shortest remaining work,
then release order, then the unit's id. ``slack`` leaves the state out (the key as it was); ``fifo`` is
release order only. Which is best is measured (12.4).
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import json
from typing import Callable, Iterable

from ..message import I40Message, new_id
from . import bidding as b
from .bookings import BOOK, CANCEL, CONFIRM, RENEW, TENTATIVE, Booking, booked_of, request as booking_request
from .quotes import BUSY, QUOTING, REQUEST, UNAVAILABLE, Quote, quotes_of
from .travel import Pose, TravelModel

NO_DUE = 1e12                   # the slack of a unit without a due time

# A unit's product state, as its priority ranks it (``STATE_RANK``: smaller first).
FILLED_OPEN, OPEN, CLOSED = "filled-open", "open", "closed"
STATE_RANK = {FILLED_OPEN: 0, OPEN: 1, CLOSED: 2}
RULES = ("state", "slack", "fifo")


@dataclass
class Task:
    id: str
    keys: list[str]                         # where it is asked for (capability keys)
    elements: list[dict]                    # what is required: the quote request's and the call's elements
    duration: float = 0.0                   # expected (the prior, until quotes give the resource's)
    after: tuple[str, ...] = ()             # the steps it comes after


class Graph:
    """A unit's precedence graph: which steps are ready, done, left."""

    def __init__(self, tasks: Iterable[Task]):
        self.tasks: dict[str, Task] = {t.id: t for t in tasks}
        for task in self.tasks.values():
            unknown = [a for a in task.after if a not in self.tasks]
            if unknown:
                raise ValueError(f"{task.id} comes after {', '.join(unknown)}, which are not steps")
        self.done: dict[str, dict] = {}                  # the steps done, their outputs

    def ready(self, planned: Iterable[str] = ()) -> list[Task]:
        """The steps not done that may come next (``planned``: counted as done)."""
        have = set(self.done) | set(planned)
        return [t for t in self.tasks.values() if t.id not in have and all(a in have for a in t.after)]

    def within(self, horizon: int) -> list[Task]:
        """The steps a plan of 1 + ``horizon`` steps can reach: the ready ones and the next ``horizon``
        layers of the graph."""
        found, have = [], set(self.done)
        for _ in range(1 + horizon):
            layer = [t for t in self.tasks.values() if t.id not in have and all(a in have for a in t.after)]
            if not layer:
                break
            found += layer
            have |= {t.id for t in layer}
        return found

    def complete(self, task: str, outputs: dict | None = None) -> None:
        if task not in self.tasks:
            raise KeyError(task)
        self.done[task] = dict(outputs or {})

    @property
    def finished(self) -> bool:
        return len(self.done) == len(self.tasks)

    def remaining(self) -> float:
        """The work left (its expected durations: one unit runs its steps one after another)."""
        return sum(t.duration for t in self.tasks.values() if t.id not in self.done)


def priority(now: float, remaining: float, released: float, unit: str, due: float | None = None,
             hold_critical: bool = False, state: str | None = None, rule: str = "state") -> str:
    """The unit's priority key (5.5), as bookings carry it: smaller ranks higher. ``state``: the unit's
    product state (``FILLED_OPEN``, ``OPEN``, ``CLOSED``; None: unknown, ranked as open); ``rule``: one
    of ``RULES``."""
    if rule not in RULES:
        raise ValueError(f"no priority rule {rule!r} (there are {', '.join(RULES)})")
    if rule == "fifo":
        return json.dumps([1, 0.0, 0.0, round(released, 3), unit])
    slack = NO_DUE if due is None else due - now - remaining
    rank = 0 if hold_critical else STATE_RANK.get(state, 1) if rule == "state" else 1
    return json.dumps([rank, round(slack, 3), round(remaining, 3), round(released, 3), unit])


Priorities = "str | Callable[[str], str]"      # a unit's key, or its key for a step (the state it will be in then)


def leg_of(step: str) -> str:
    """The booking name of the leg that carries a unit to ``step``'s station (at the carrier)."""
    return f"to:{step}"


def key_for(priority_key, step: str) -> str:
    """The priority a booking of ``step`` carries: the unit's key, or the key it gives for that step."""
    return priority_key(step) if callable(priority_key) else priority_key


def timing_element(after: float, duration: float, priority_key: str) -> dict:
    """What a quote request adds to the step's elements: when the unit can be there, how long the step
    is expected to take, the unit's priority."""
    return {"modelType": "SubmodelElementCollection", "idShort": "Timing", "value": [
        {"modelType": "Property", "idShort": "EarliestArrival", "valueType": "xs:double", "value": str(after)},
        {"modelType": "Property", "idShort": "Duration", "valueType": "xs:double", "value": str(duration)},
        {"modelType": "Property", "idShort": "Priority", "valueType": "xs:string", "value": priority_key}]}


def timing_of(elements: list[dict]) -> tuple[float, float, str | None]:
    """A quote request's timing (EarliestArrival, Duration, Priority); zeros and None if it has none."""
    for element in elements:
        if element.get("idShort") == "Timing":
            v = {e.get("idShort"): e.get("value") for e in element.get("value") or []}
            return float(v.get("EarliestArrival") or 0.0), float(v.get("Duration") or 0.0), v.get("Priority") or None
    return 0.0, 0.0, None


@dataclass
class Option:
    """A step at a station, as the search costs it."""
    task: Task
    quote: Quote
    arrival: float                      # when the unit can be there (its travel included)
    start: float
    finish: float
    distance: float = 0.0               # mm travelled to get there
    travel: float = 0.0                 # s

    @property
    def load(self) -> int:
        return len(self.quote.busy or ())

    def summary(self, now: float) -> dict:
        return {"step": self.task.id, "agent": self.quote.agent, "kind": self.quote.kind,
                "arrival": round(self.arrival - now, 3), "start": round(self.start - now, 3),
                "finish": round(self.finish - now, 3), "distance": round(self.distance, 1),
                "setup": self.quote.setup, "duration": self.quote.duration, "load": self.load}


def _names(sequence: list[Option]) -> tuple:
    return tuple((o.task.id, o.quote.agent) for o in sequence)


def _finish(sequence: list[Option]) -> float:
    return round(sequence[-1].finish, 6)


def _rest(sequence: list[Option]) -> tuple:
    return (sum(o.quote.setup > 0 for o in sequence), round(sum(o.distance for o in sequence), 3),
            sum(o.load for o in sequence), _names(sequence))


def weighted(finish: float = 1.0, distance: float = 0.001, setup: float = 0.0) -> Callable[[list[Option]], tuple]:
    """A weighted cost: seconds of the horizon's finish, mm travelled, seconds of setup."""
    def key(sequence: list[Option]) -> tuple:
        return (round(finish * sequence[-1].finish + distance * sum(o.distance for o in sequence)
                      + setup * sum(o.quote.setup for o in sequence), 6), _names(sequence))
    return key


# A policy orders sequences of options (the smaller key first); every one prefers longer sequences.
POLICIES: dict[str, Callable[[list[Option]], tuple]] = {
    "earliest-finish": lambda q: (_finish(q), *_rest(q)),
    "nearest": lambda q: (round(sum(o.distance for o in q), 3), _finish(q), *_rest(q)),
    "fastest": lambda q: (round(sum(o.quote.setup + o.quote.duration for o in q), 6), _finish(q), *_rest(q)),
    "least-loaded": lambda q: (sum(o.load for o in q), _finish(q), *_rest(q)),
    "weighted": weighted(),
}


@dataclass
class Slot:
    """A step in the plan: its quote, its booking, when the unit gets there."""
    task: Task
    quote: Quote
    booking: Booking | None = None
    planned: Option | None = None

    @property
    def agent(self) -> str:
        return self.quote.agent

    @property
    def start(self) -> float:
        if self.booking:
            return self.booking.start
        return self.planned.start if self.planned else self.quote.earliest

    @property
    def end(self) -> float:
        if self.booking:
            return self.booking.end
        return self.planned.finish if self.planned else self.quote.finish

    @property
    def travel(self) -> float:
        """Seconds the unit travels to get there (it sets off that long before the start)."""
        return self.planned.travel if self.planned else 0.0

    @property
    def station(self) -> Pose | None:
        return self.quote.station


@dataclass
class Plan:
    slots: list[Slot] = field(default_factory=list)
    waiting: bool = False                   # nothing doable now, but a resource is busy or unavailable
    why: str = ""                           # when there is no next step

    @property
    def head(self) -> Slot | None:
        return self.slots[0] if self.slots else None

    def signature(self) -> tuple:
        return tuple((s.task.id, s.agent, round(s.start, 3)) for s in self.slots)


class Planner:
    """A product agent's planning (see the module's description). ``position()``: where the unit is now
    (a pose, None if not known: no travel counted to the first station); ``travel``: how long it takes
    to get from one station to the next (None: no travel)."""

    def __init__(self, agent, horizon: int = 3, quote_seconds: float = 1.0, book_seconds: float = 2.0,
                 policy: str | Callable[[list[Option]], tuple] = "earliest-finish", yields: int = 3,
                 travel: TravelModel | None = None, position: Callable[[], Pose | None] | None = None,
                 search_limit: int = 20_000, carrier: str | None = None):
        self.agent, self.horizon, self.quote_seconds, self.book_seconds = agent, horizon, quote_seconds, book_seconds
        self.policy_name = policy if isinstance(policy, str) else getattr(policy, "__name__", "custom")
        self.policy = POLICIES[policy] if isinstance(policy, str) else policy
        self.yields, self.travel, self.position, self.search_limit = yields, travel, position, search_limit
        self.carrier = carrier                                   # the transport agent the legs are booked at
        self.plan = Plan()
        self.booked: dict[str, tuple[str, Booking]] = {}        # by step: (resource agent, its booking)
        self.left_out: dict[str, set[str]] = {}                  # by step: resources that failed it
        self._lock = asyncio.Lock()

    # Quotes -------------------------------------------------------------------------------------------

    async def quotes(self, task: Task, after: float, priority_key: Priorities) -> list[Quote]:
        """Every quote for ``task`` from its keys' servers (one each), those the policy lets the unit
        accept and that did not fail it."""
        agent = self.agent
        answers: dict[str, I40Message] = {}
        for key in task.keys:
            request = I40Message(REQUEST, agent.address, key, new_id(), [*task.elements, timing_element(after, task.duration, key_for(priority_key, task.id))],
                                 b.REQUESTER, b.PROVIDER, protocol=QUOTING)
            async for answer in agent.ask(key, request, self.quote_seconds):
                answers.setdefault(answer.sender, answer)
        left_out = self.left_out.get(task.id, set())
        found = []
        for quote in quotes_of(answers.values()):
            if quote.agent in left_out:
                continue
            if quote.doable and agent.permitted("accept", resource=quote.resource, skill=quote.skill, built=quote.setup == 0):
                continue
            found.append(quote)
        return found

    # The search ---------------------------------------------------------------------------------------

    def option(self, task: Task, quote: Quote, after: float, at: Pose | None, seconds: float | None = None) -> Option:
        """``seconds``: the travel there as the table says it (from where its shuttle is), not from ``at``."""
        travel = seconds if seconds is not None else self.travel.seconds(at, quote.station) if self.travel else 0.0
        distance = self.travel.distance(at, quote.station) if self.travel else 0.0
        arrival = after + travel
        start = quote.start(arrival)
        return Option(task, quote, arrival, start, start + quote.setup + quote.duration, distance, travel)

    def search(self, graph: Graph, quoted: dict[str, list[Quote]], now: float, at: Pose | None) -> list[Option]:
        """The best sequence of the next 1 + ``horizon`` steps, by the policy (empty: no step is doable)."""
        best: list[Option] = []
        best_key: tuple | None = None
        explored = 0

        def go(planned: list[str], time: float, where: Pose | None, sequence: list[Option]) -> None:
            nonlocal best, best_key, explored
            explored += 1
            extended = False
            if len(sequence) < 1 + self.horizon and explored < self.search_limit:
                options = [self.option(t, q, time, where) for t in graph.ready(planned) for q in quoted.get(t.id, ())]
                for o in sorted(options, key=lambda o: (o.finish, o.quote.agent, o.task.id)):
                    extended = True
                    go(planned + [o.task.id], o.finish, o.quote.station or where, sequence + [o])
            if not extended and sequence:
                key = (-len(sequence), *self.policy(sequence))
                if best_key is None or key < best_key:
                    best, best_key = sequence, key

        go([], now, at, [])
        return best

    # The plan -----------------------------------------------------------------------------------------

    async def make(self, graph: Graph, priority_key: Priorities) -> Plan:
        """The plan from now: the next step and the frontier, quoted, chosen, booked. ``priority_key``:
        the unit's key, or a function giving its key for a step (each booking ranked by the unit's product
        state at that step)."""
        async with self._lock:
            return await self._make(graph, priority_key)

    async def _make(self, graph: Graph, priority_key: Priorities) -> Plan:
        agent = self.agent
        plan = Plan()
        for attempt in range(1 + self.yields):
            now = agent.clock.now()
            at = self.position() if self.position else None
            tasks = graph.within(self.horizon)
            answers = await asyncio.gather(*(self.quotes(t, now, priority_key) for t in tasks))
            quoted = {t.id: [q for q in qs if q.doable] for t, qs in zip(tasks, answers)}
            sequence = self.search(graph, quoted, now, at)
            plan = Plan()
            if not sequence:
                ready = {t.id for t in graph.ready()}
                every = [q for t, qs in zip(tasks, answers) if t.id in ready for q in qs]
                plan.waiting = any(q.kind in (UNAVAILABLE, BUSY) for q in every)
                plan.why = "; ".join(sorted({f"{q.agent}: {q.kind}{' (' + '; '.join(q.reasons) + ')' if q.reasons else ''}"
                                             for q in every})) or "nobody quoted " + ", ".join(sorted(ready))
                break
            head = sequence[0]
            agent.decide("next step", f"{head.task.id} at {head.quote.agent}",
                         alternatives=[self.option(t, q, now, at).summary(now) for t in graph.ready() for q in quoted.get(t.id, ())],
                         criteria=f"policy {self.policy_name} over the next {len(sequence)} steps", step=head.task.id,
                         plan=[o.summary(now) for o in sequence], priority=key_for(priority_key, head.task.id),
                         attempt=attempt)
            gave_way = False
            for position, option in enumerate(sequence):
                slot, above = await self._book(Slot(option.task, option.quote, planned=option), position == 0, priority_key)
                if slot is None:
                    break                                # the resource took no booking: plan up to here
                if self.carrier and not await self._book_leg(option, position == 0, priority_key):
                    break                                # the carrier took no booking: plan up to here
                plan.slots.append(slot)
                if above and attempt < self.yields:
                    agent.decide(f"give way at {slot.agent}", "give way", alternatives=["keep", "give way"],
                                 criteria="a unit above this one has an overlapping booking", step=slot.task.id,
                                 to=sorted({c.agent for c in above}), until=max(c.end for c in above))
                    gave_way = True
                    break
            if not gave_way:
                break
        await self._cancel_except({s.task.id for s in plan.slots} | {leg_of(s.task.id) for s in plan.slots})
        self.plan = plan
        return plan

    async def _book(self, slot: Slot, firm: bool, priority_key: Priorities) -> tuple[Slot | None, list[Booking]]:
        """Book ``slot`` at its planned start (keeping the same booking from the last plan); the bookings of
        units above that it overlaps."""
        priority_key = key_for(priority_key, slot.task.id)
        start, length = slot.planned.start, slot.quote.setup + slot.quote.duration
        found = await self._reserve(slot.task.id, slot.agent, start, length, firm, priority_key)
        if found is None:
            return None, []
        booking, conflicts = found
        slot.booking = booking
        return slot, [c for c in conflicts if c.above(priority_key)]

    async def _book_leg(self, option: Option, firm: bool, priority_key: Priorities) -> bool:
        """The leg to ``option``'s station booked at the carrier: from when the unit sets off, for the travel."""
        found = await self._reserve(leg_of(option.task.id), self.carrier, option.arrival - option.travel,
                                    max(option.travel, 0.1), firm, key_for(priority_key, option.task.id))
        return found is not None

    async def _reserve(self, name: str, resource: str, start: float, length: float, firm: bool,
                       priority_key: str) -> tuple[Booking, list[Booking]] | None:
        """``name`` booked at ``resource`` from ``start`` for ``length`` (the same booking from the last plan
        kept, confirmed if now firm): the booking and the bookings it overlaps; None if it took none."""
        kept = self.booked.get(name)
        if kept and kept[0] == resource and abs(kept[1].start - start) < 1e-6 and kept[1].end >= start + length - 1e-6:
            booking = kept[1]
            if firm and booking.state == TENTATIVE:
                found = booked_of(await booking_request(self.agent, resource, CONFIRM, self.book_seconds, BookingId=booking.id))
                if found is None:
                    self.booked.pop(name, None)
                    return None
                booking, conflicts = found
            else:
                conflicts = []
        else:
            if kept:                                      # booked otherwise before: given back
                await self._cancel(name)
            found = booked_of(await booking_request(
                self.agent, resource, BOOK, self.book_seconds, Unit=self.agent.context.get("unit", self.agent.address),
                Step=name, Start=float(start), Duration=float(length), Tentative=not firm, Priority=priority_key))
            if found is None:
                return None
            booking, conflicts = found
        self.booked[name] = (resource, booking)
        return booking, conflicts

    # Bookings kept up ---------------------------------------------------------------------------------

    async def renew(self, priority_key: Priorities) -> str | None:
        """Renew the tentative bookings; why the plan must be made again, or None."""
        async with self._lock:
            for step, (resource, booking) in list(self.booked.items()):
                if booking.state != TENTATIVE:
                    continue
                found = booked_of(await booking_request(self.agent, resource, RENEW, self.book_seconds, BookingId=booking.id))
                if found is None:
                    self.booked.pop(step, None)
                    return f"the booking of {step} at {resource} lapsed"
                renewed, conflicts = found
                self.booked[step] = (resource, renewed)
                above = [c for c in conflicts if c.above(key_for(priority_key, step))]
                if above:
                    return f"{', '.join(sorted({c.agent for c in above}))} (above) booked {resource} over {step}"
        return None

    async def due(self, step: str, priority_key: Priorities) -> str | None:
        """Just before the step's call for proposals: its booking confirmed again; why the plan must
        be made again first (a unit above booked over it), or None."""
        async with self._lock:
            if step not in self.booked:
                return None
            resource, booking = self.booked[step]
            found = booked_of(await booking_request(self.agent, resource, CONFIRM, self.book_seconds, BookingId=booking.id))
            if found is None:
                self.booked.pop(step, None)
                return f"the booking of {step} at {resource} lapsed"
            confirmed, conflicts = found
            self.booked[step] = (resource, confirmed)
            above = [c for c in conflicts if c.above(key_for(priority_key, step))]
            if above:
                self.agent.decide(f"give way at {resource}", "give way", alternatives=["keep", "give way"],
                                  criteria="a unit above this one booked over its next step", step=step,
                                  to=sorted({c.agent for c in above}))
                return f"{', '.join(sorted({c.agent for c in above}))} (above) booked {resource} over {step}"
        return None

    async def give_back(self, step: str) -> None:
        """``step``'s booking given back (the unit chooses again)."""
        async with self._lock:
            if step in self.booked:
                await self._cancel(step)

    def done(self, step: str) -> None:
        """The step was carried out: its booking (and its leg's) is the resource's record now."""
        self.booked.pop(step, None)
        self.booked.pop(leg_of(step), None)

    async def _cancel(self, step: str) -> None:
        resource, booking = self.booked.pop(step)
        await booking_request(self.agent, resource, CANCEL, self.book_seconds, BookingId=booking.id)

    async def _cancel_except(self, keep: set[str]) -> None:
        for step in [s for s in self.booked if s not in keep]:
            await self._cancel(step)

    async def release(self) -> None:
        """Every booking given back (the unit released, or quarantined)."""
        async with self._lock:
            await self._cancel_except(set())

    @property
    def bookings(self) -> list[tuple[str, str, Booking]]:
        return [(step, resource, booking) for step, (resource, booking) in self.booked.items()]

