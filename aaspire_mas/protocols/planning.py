"""A unit's plan (mas-framework.md, 5.1 to 5.6): what a product agent asks for, from whom, when.

The unit's steps are a precedence graph (``Graph`` of ``Task``s: a step's id, the keys it is asked
for under, the request's interaction elements, its expected duration, the steps it comes after). The
planner (``Planner.make``) plans a rolling horizon: one unit runs its steps one after another, so a
plan is a sequence.

1. The **next step**: every ready step is quoted (``requestQuote`` to its keys, one query each, at
   once); the step and resource whose quote finishes first is chosen (``select``, pluggable).
2. The **frontier**: the next ``horizon`` steps the same way, each quoted from the projected end of
   the one before (so a resource's quote counts its booking list then).
3. **Bookings**: the next step firmly (``confirmed``), the frontier tentatively; a booking kept from
   the last plan when it is the same step at the same resource and start (no churn). A booking that
   overlaps one of a unit **above** this one (``priority``) gives way: the step is quoted again (the
   resource's quote now counts the booking above), at most ``yields`` times.
4. **Renewals** (``renew``, every few seconds): the tentative bookings are renewed; a booking that
   lapsed, or one a unit above now overlaps, says the plan must be made again. **Due** (``due``): just
   before its call for proposals the next step's booking is confirmed again, with the same check.

The binding call for proposals (VDI/VDE 2193-2) is the product agent's, for the next step only, when
it is due; a booking is a plan, the station is the truth on the floor (D35, D37).

**Priority** (5.5): computed, not negotiated: ``priority`` gives the key every agent computes the same
way: hold-time critical first, then least slack (due − now − remaining work), then shortest remaining
work, then release order, then the unit's id. Which key is best is the DES's question (12.4).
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

NO_DUE = 1e12                   # the slack of a unit without a due time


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
             hold_critical: bool = False) -> str:
    """The unit's priority key (5.5), as bookings carry it: smaller ranks higher."""
    slack = NO_DUE if due is None else due - now - remaining
    return json.dumps([0 if hold_critical else 1, round(slack, 3), round(remaining, 3), round(released, 3), unit])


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


def earliest_finish(quotes: list[Quote]) -> Quote | None:
    """The default selection (5.3): doable → earliest finish → a built skill before a reconfiguration →
    the earlier start → by name (the same choice every time)."""
    doable = [q for q in quotes if q.doable]
    return min(doable, key=lambda q: (round(q.finish, 6), q.setup > 0, q.earliest, q.agent), default=None)


@dataclass
class Slot:
    """A step in the plan: its quote, its booking."""
    task: Task
    quote: Quote
    booking: Booking | None = None

    @property
    def agent(self) -> str:
        return self.quote.agent

    @property
    def start(self) -> float:
        return self.booking.start if self.booking else self.quote.earliest

    @property
    def end(self) -> float:
        return self.booking.end if self.booking else self.quote.finish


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
    """A product agent's planning (see the module's description)."""

    def __init__(self, agent, horizon: int = 3, quote_seconds: float = 1.0, book_seconds: float = 2.0,
                 select: Callable[[list[Quote]], Quote | None] = earliest_finish, yields: int = 3):
        self.agent, self.horizon, self.quote_seconds, self.book_seconds = agent, horizon, quote_seconds, book_seconds
        self.select, self.yields = select, yields
        self.plan = Plan()
        self.booked: dict[str, tuple[str, Booking]] = {}        # by step: (resource agent, its booking)
        self.left_out: dict[str, set[str]] = {}                  # by step: resources that failed it
        self._lock = asyncio.Lock()

    # Quotes -------------------------------------------------------------------------------------------

    async def quotes(self, task: Task, after: float, priority_key: str) -> list[Quote]:
        """Every quote for ``task`` from its keys' servers (one each), those the policy lets the unit
        accept and that did not fail it."""
        agent = self.agent
        answers: dict[str, I40Message] = {}
        for key in task.keys:
            request = I40Message(REQUEST, agent.address, key, new_id(), [*task.elements, timing_element(after, task.duration, priority_key)],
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

    # The plan -----------------------------------------------------------------------------------------

    async def make(self, graph: Graph, priority_key: str) -> Plan:
        """The plan from now: the next step and the frontier, quoted, chosen, booked."""
        async with self._lock:
            return await self._make(graph, priority_key)

    async def _make(self, graph: Graph, priority_key: str) -> Plan:
        agent = self.agent
        plan, planned, after = Plan(), [], agent.clock.now()
        for position in range(1 + self.horizon):
            candidates = graph.ready(planned)
            if not candidates:
                break
            quoted = await asyncio.gather(*(self.quotes(t, after, priority_key) for t in candidates))
            options = [(t, self.select(q), q) for t, q in zip(candidates, quoted)]
            doable = [(t, best) for t, best, _ in options if best is not None]
            if not doable:
                if position == 0:
                    every = [q for _, _, qs in options for q in qs]
                    plan.waiting = any(q.kind in (UNAVAILABLE, BUSY) for q in every)
                    plan.why = "; ".join(sorted({f"{q.agent}: {q.kind}{' (' + '; '.join(q.reasons) + ')' if q.reasons else ''}"
                                                 for q in every})) or "nobody quoted " + ", ".join(t.id for t in candidates)
                break
            task, quote = min(doable, key=lambda o: (round(o[1].finish, 6), o[1].setup > 0, o[1].agent, o[0].id))
            agent.decide("next step" if position == 0 else f"step {position + 1} of the plan", f"{task.id} at {quote.agent}",
                         alternatives=[{"step": t.id, "agent": q.agent, "kind": q.kind, "start": q.earliest, "finish": q.finish}
                                       for t, _, qs in options for q in qs],
                         criteria="the earliest finish; a built skill before a reconfiguration", step=task.id,
                         start=quote.earliest, finish=quote.finish, priority=priority_key)
            slot = await self._book(Slot(task, quote), position == 0, priority_key, after)
            if slot is None:
                break                                        # the resource took no booking: plan up to here
            plan.slots.append(slot)
            planned.append(task.id)
            after = slot.end
        await self._cancel_except({s.task.id for s in plan.slots})
        self.plan = plan
        return plan

    async def _book(self, slot: Slot, firm: bool, priority_key: str, after: float) -> Slot | None:
        """Book ``slot`` (keeping the same booking from the last plan), giving way to units above."""
        for _ in range(1 + self.yields):
            kept = self.booked.get(slot.task.id)
            if kept and kept[0] == slot.agent and abs(kept[1].start - slot.quote.earliest) < 1e-6 \
                    and kept[1].end >= slot.quote.finish - 1e-6:
                booking = kept[1]
                if firm and booking.state == TENTATIVE:
                    answer = await booking_request(self.agent, slot.agent, CONFIRM, self.book_seconds, BookingId=booking.id)
                    found = booked_of(answer)
                    if found is None:
                        self.booked.pop(slot.task.id, None)
                        continue
                    booking, conflicts = found
                else:
                    conflicts = []
            else:
                if kept and kept[0] != slot.agent:            # booked elsewhere before: given back
                    await self._cancel(slot.task.id)
                found = booked_of(await booking_request(
                    self.agent, slot.agent, BOOK, self.book_seconds, Unit=self.agent.context.get("unit", self.agent.address),
                    Step=slot.task.id, Start=float(slot.quote.earliest), Duration=float(slot.quote.setup + slot.quote.duration),
                    Tentative=not firm, Priority=priority_key))
                if found is None:
                    return None
                booking, conflicts = found
            self.booked[slot.task.id] = (slot.agent, booking)
            slot.booking = booking
            above = [c for c in conflicts if c.above(priority_key)]
            if not above:
                return slot
            # A unit above has it: quoted again (that resource's quote now counts the booking above).
            self.agent.decide(f"give way at {slot.agent}", "give way", alternatives=["keep", "give way"],
                              criteria="a unit above this one has an overlapping booking", step=slot.task.id,
                              to=sorted({c.agent for c in above}), until=max(c.end for c in above))
            quote = self.select(await self.quotes(slot.task, after, priority_key))
            if quote is None:
                return slot                                   # nobody else: keep it, the station decides
            slot = Slot(slot.task, quote)
        return slot

    # Bookings kept up ---------------------------------------------------------------------------------

    async def renew(self, priority_key: str) -> str | None:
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
                above = [c for c in conflicts if c.above(priority_key)]
                if above:
                    return f"{', '.join(sorted({c.agent for c in above}))} (above) booked {resource} over {step}"
        return None

    async def due(self, step: str, priority_key: str) -> str | None:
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
            above = [c for c in conflicts if c.above(priority_key)]
            if above:
                self.agent.decide(f"give way at {resource}", "give way", alternatives=["keep", "give way"],
                                  criteria="a unit above this one booked over its next step", step=step,
                                  to=sorted({c.agent for c in above}))
                return f"{', '.join(sorted({c.agent for c in above}))} (above) booked {resource} over {step}"
        return None

    def done(self, step: str) -> None:
        """The step was carried out: its booking is the resource's record now."""
        self.booked.pop(step, None)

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

