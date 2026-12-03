"""The baby line's product agent: one per unit, its steps a recipe (a precedence graph of named skills,
no bill of processes and no matching). Each round:

1. it **plans** (``Planner``): the steps within its horizon quoted, the sequence of stations chosen by
   its policy (``Settings.policy``; the travel between stations counted with ``Settings.travel`` from
   where the unit is), the next step booked firmly and the rest tentatively, giving way to the units
   above it; ``PlanChanged`` when the plan is not the last one;
2. it **waits** until it must set off for the next step (its start less the travel), or until the plan
   must be made again: a renewal found a booking lapsed or a unit above in its slot, a station it
   booked was reconfigured, moved, failed a step or went down, an order paused or quarantined it;
3. it **sets off**: its booking confirmed again first (a unit above may have taken it: J4, before the
   move, not after), then the move to the station's transfer point on its own shuttle (``moves``; the
   baby line's travel is the estimate's time), then the **call for proposals** to that station
   (VDI/VDE 2193-2: binding), asking again while it is busy; ``Late`` when it starts later than booked;
4. it **accepts** and waits for the result; a resource that gives none in time is ``Suspected``; a
   step that fails is planned again without that resource (``retries`` times).

**Carried by the planar table** (``Settings.transport``: its transport agent, ``transport_agent.py``), a
resource like the stations: the unit costs its plans with the table's travel times (published by the
transport agent, ``TableTravel``: the quickest way between two stations, with slack); it books each step's leg there beside the step (``Planner(carrier=...)``); when the
step is due it confirms both, then **calls for proposals for the leg** (binding, to the station's agent),
accepts the transport agent's proposal (its shuttle: a free one on the first leg) and waits for the
result: docked at the station (the shuttle holds it there until its next leg is accepted), or a failure
(its shuttle out of service: quarantine; the station blocked: planned without it). With nothing to do
next it has its shuttle carried to a waiting place (``wait``), off the station; at the end, to the
Outfeed (unloaded; a unit that did not finish is taken off the line there).

At the end it gives its bookings back and publishes ``Released``. Restarted by its supervisor after a
crash, it is the same unit (``previous``); a step it had accepted without a result is in question, and
the unit goes to quarantine (D17). Orders: pause (it starts no step), resume, quarantine (after the
step that runs), stop.
"""
from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
import uuid

from aaspire_mas import Agent, Cyclic, OneShot, Periodic
from aaspire_mas.agent import NOTHING
from aaspire_mas.governance import PAUSE, QUARANTINE
from aaspire_mas.protocols import bidding as b
from aaspire_mas.protocols.bookings import BOOKING
from aaspire_mas.protocols.cnp import Initiator, LateProposals
from aaspire_mas.protocols.events import (DOWN, LATE, PLAN_CHANGED, RECONFIGURED, RELEASED, RELOCATED, STEP_FAILED,
                                          SUSPECTED, Events)
from aaspire_mas.protocols.modules import MODULE_FAULT, MODULE_STATE
from aaspire_mas.protocols.planning import Graph, Planner, Slot, Task, leg_of, priority
from aaspire_mas.protocols.travel import Pose, TableTravel, TravelModel
from aaspire_mas.protocols.quotes import QUOTING

from .resource import required
from .transport_agent import LEG_HELD_UP, OUTFEED, SHUTTLE_FAULT, STATION_BLOCKED, TRANSPORTING, WAIT


@dataclass(frozen=True)
class Step:
    id: str
    skill: str
    duration: float                       # expected
    after: tuple[str, ...] = ()


@dataclass
class Done:
    step: str
    outcome: str                          # done, failed, nobody, quarantine
    resource: str = ""
    start: float = 0.0
    end: float = 0.0
    reconfigured: bool = False
    detail: str = ""


@dataclass
class Move:
    to: str                               # the station's agent, or "exit"
    start: float
    end: float
    distance: float                       # mm


@dataclass
class Settings:
    horizon: int = 3                      # steps booked beyond the next (12.5: 3)
    renew_seconds: float = 5.0            # tentative bookings renewed (12.5: 5 s)
    switch_share: float = 0.05            # its shuttle held up: another station taken if it finishes the step this
                                          # share of the time left sooner (12.5: 5 % of the cost; the user, 3 Dec)
    answer_seconds: float = 1.0           # a call's and a quote request's deadline
    step_seconds: float = 600.0           # a step's result awaited; a step waited for
    again_seconds: float = 1.0            # asked again while busy
    late_seconds: float = 2.0             # later than booked by more: Late
    retries: int = 1                      # a failed step planned again without its resource
    replans: int = 20                     # plans for one step before it is given up
    due: float | None = None              # the unit's due time (seconds since the epoch)
    policy: str = "earliest-finish"       # how it chooses its stations (planning.POLICIES)
    travel: TravelModel | None = None     # the travel between stations (None: not counted)
    enter: Pose | None = None             # where a unit comes onto the table (the Infeed)
    exit: Pose | None = None              # where it leaves it (the Outfeed)
    states: dict[str, str] = field(default_factory=dict)   # skill: the product state a unit is in after it
    start_state: str | None = None        # the product state a unit starts in (planning.OPEN, ...)
    priority_rule: str = "state"          # planning.RULES
    transport: str | None = None          # the planar table's transport agent (None: the unit's own travel)


class RecipeProduct(Agent):
    kind = "product"
    protocols = ((b.BIDDING, b.REQUESTER), (QUOTING, b.REQUESTER), (BOOKING, b.REQUESTER))
    controls = Agent.controls + (QUARANTINE,)

    def __init__(self, address: str, recipe: list[Step], settings: Settings | None = None,
                 previous: "RecipeProduct | None" = None, runtime=None):
        super().__init__(address, runtime)
        self.recipe, self.settings = recipe, settings or Settings()
        # Each step asked of every resource agent: each decides itself whether it can do it.
        self.graph = Graph(Task(s.id, [b.EVERY_RESOURCE], [required(s.skill)], s.duration, s.after) for s in recipe)
        self.unit = f"urn:uuid:{uuid.uuid4()}"
        self.released_at: float | None = None             # admitted: the release order of the priority key
        self.history: list[Done] = []
        self.finished = asyncio.Event()
        self.quarantined = ""                             # why, if it goes to quarantine
        self.current: str | None = None                   # the step accepted, its result not in
        self.in_question: str | None = None
        self.at: Pose | None = self.settings.enter      # where the unit is on the table
        self.moves: list[Move] = []
        self.shuttle: int | None = None                   # carried by the table: its shuttle
        self.docked_at: str | None = None                 # the station its shuttle holds it at (until its next leg)
        self.shuttle_out = False                          # its shuttle went out of service
        self.carrying: Slot | None = None                 # the step whose leg is under way
        self.held_up = False                              # and its shuttle waits to get into the station
        self.held_times: dict[str, float] = {}            # then, the table's travel from there to each station
        self.switched: set[str] = set()                   # the steps it switched station for (once per step)
        self._choosing = asyncio.Lock()
        self.carrier = self.settings.transport            # the transport agent that carries it (found at start)
        self.planner = Planner(self, self.settings.horizon, self.settings.answer_seconds, policy=self.settings.policy,
                               travel=self.settings.travel, position=lambda: self.at, carrier=self.settings.transport)
        self.events = Events(self)
        self._replan = asyncio.Event()
        self.replan_why = ""
        self.signature: tuple = ()
        if previous is not None:                          # the same unit, restarted
            self.unit, self.history, self.graph = previous.unit, previous.history, previous.graph
            self.at, self.moves = previous.at, previous.moves
            self.released_at, self.in_question = previous.released_at, previous.current
            self.planner.booked, self.planner.left_out = previous.planner.booked, previous.planner.left_out
        self.context.update(unit=self.unit, product=address.rsplit("-", 1)[0])

    @property
    def complete(self) -> bool:
        return self.graph.finished

    def describe(self) -> dict:
        return {"unit": self.unit, "steps": [s.id for s in self.recipe], "done": list(self.graph.done),
                "next": self.planner.plan.head.task.id if self.planner.plan.head else None,
                "quarantined": self.quarantined or None}

    async def prepare(self) -> None:
        if self.released_at is None:
            self.released_at = self.clock.now()
        if self.settings.transport:                       # who carries it: asked of every resource agent
            self.carrier = await self._find_carrier()
            self.planner.carrier = self.carrier
            found = await self.runtime.transport.latest(f"transport/{self.carrier}/travel")
            if found:                                     # the table's travel times, for its plans
                self.planner.travel = TableTravel.from_json(found[0].payload, self.settings.travel)

    async def setup(self) -> None:
        self._events = await self.events.subscribe(RECONFIGURED, RELOCATED, STEP_FAILED, DOWN, MODULE_FAULT, MODULE_STATE,
                                                   history=False)
        self.publishes(*(f"events/{k}/{self.address}" for k in (PLAN_CHANGED, LATE, SUSPECTED, RELEASED)))
        for behaviour in (Work(), Renewals(self.settings.renew_seconds), Watch(), LateProposals()):
            self.add_behaviour(behaviour)
        if self.settings.transport:
            self._faults = await self.events.subscribe(SHUTTLE_FAULT, history=False)
            self._held = await self.events.subscribe(LEG_HELD_UP, history=False)
            self.add_behaviour(HeldWatch())
            # a station blocked before this unit started counts too (the events' history)
            self._blocks = await self.events.subscribe(STATION_BLOCKED, history=True)
            self.add_behaviour(FaultWatch())
            self.add_behaviour(BlockWatch())

    @property
    def state(self) -> str | None:
        """The unit's product state: as it started, changed by each step done (``Settings.states``)."""
        state, skills = self.settings.start_state, {s.id: s.skill for s in self.recipe}
        for done in self.history:
            if done.outcome == "done":
                state = self.settings.states.get(skills.get(done.step, ""), state)
        return state

    def state_at(self, step: str) -> str | None:
        """The product state the unit will be in when ``step`` starts: as now, changed by the steps not done
        yet that come before it."""
        state, by_id = self.state, {s.id: s for s in self.recipe}
        before, todo = set(), list(by_id[step].after) if step in by_id else []
        while todo:
            s = todo.pop()
            if s not in before:
                before.add(s)
                todo += list(by_id[s].after)
        for s in self.recipe:                              # in the recipe's order
            if s.id in before and s.id not in self.graph.done:
                state = self.settings.states.get(s.skill, state)
        return state

    def priority(self, step: str | None = None) -> str:
        """The unit's priority key (planning.priority): with its product state now, or at ``step``."""
        state = self.state if step is None else self.state_at(step)
        return priority(self.clock.now(), self.graph.remaining(), self.released_at or 0.0, self.unit, self.settings.due,
                        state=state, rule=self.settings.priority_rule)

    def replan(self, why: str) -> None:
        """The plan is to be made again (woken if it waits)."""
        self.replan_why = why
        self._replan.set()

    async def control(self, action: str, arguments: dict) -> str | None:
        if action == QUARANTINE:
            self.quarantined = str(arguments.get("why") or "a person's order")
            self.replan("quarantine")
            return None
        found = await super().control(action, arguments)
        if action == PAUSE:
            self.replan("paused")
        return found

    # A round ------------------------------------------------------------------------------------------

    async def go(self) -> None:
        clock, settings = self.clock, self.settings
        plans, since = 0, clock.monotonic()
        while not self.graph.finished and not self.quarantined:
            await self.unpaused()
            self._replan.clear()
            plan = await self.planner.make(self.graph, self.priority)
            plans += 1
            if plan.signature() != self.signature:
                self.signature = plan.signature()
                await self.events.publish(PLAN_CHANGED, next=plan.head.task.id if plan.head else "",
                                          at=plan.head.agent if plan.head else "", steps=len(plan.slots),
                                          finish=plan.slots[-1].end if plan.slots else 0.0)
            head = plan.head
            if head is None:
                if settings.transport and self.docked_at is not None:
                    await self.carry(WAIT)                 # nothing to do next: off the station meanwhile
                if plan.waiting and clock.monotonic() - since < settings.step_seconds and plans < settings.replans * 10:
                    await self._wait(clock.now() + settings.again_seconds)
                    continue
                self.history.append(Done(self.graph.ready()[0].id if self.graph.ready() else "", "nobody", detail=plan.why))
                return
            if settings.transport:
                if why := (await self.planner.due(head.task.id, self.priority)
                           or await self.planner.due(leg_of(head.task.id), self.priority)):
                    self.trace("plan", event="again", why=why)
                    continue
                if not await self.carry(head.agent, head) or self.paused or self.quarantined:
                    self.trace("plan", event="again", why=self.replan_why or ("paused" if self.paused else "quarantine"))
                    continue
            else:
                if await self._wait(head.start - head.travel) or self.paused or self.quarantined:
                    self.trace("plan", event="again", why=self.replan_why or ("paused" if self.paused else "quarantine"))
                    continue
                if why := await self.planner.due(head.task.id, self.priority):
                    self.trace("plan", event="again", why=why)
                    continue
                await self.move(head.agent, head.station)
            done = await self.step(head)
            if done is None:                               # refused: planned again
                if plans > settings.replans:
                    self.history.append(Done(head.task.id, "nobody", head.agent, detail=f"planned {plans} times"))
                    return
                continue
            self.history.append(done)
            plans, since = 0, clock.monotonic()
            if done.outcome == "done":
                self.graph.complete(head.task.id)
                self.planner.done(head.task.id)
            else:
                left_out = self.planner.left_out.setdefault(head.task.id, set())
                left_out.add(head.agent)
                self.planner.done(head.task.id)
                if len(left_out) > settings.retries:
                    return

    async def _wait(self, until: float) -> bool:
        """Until ``until``; whether the plan is to be made again first."""
        left = until - self.clock.now()
        if left <= 0:
            return self._replan.is_set()
        try:
            await asyncio.wait_for(self._replan.wait(), left)
            return True
        except asyncio.TimeoutError:
            return False

    async def step(self, slot: Slot) -> Done | None:
        """The next step at the resource booked: called for, accepted, its result. None: it refused (not
        because busy), so the plan is made again."""
        clock, settings, task = self.clock, self.settings, slot.task
        initiator = Initiator(self)
        with self.correlated(step=task.id):
            asked = clock.monotonic()
            while True:
                round_ = await initiator.call(task.elements, to=[slot.agent], seconds=settings.answer_seconds)
                if round_.proposals:
                    break
                if not round_.busy or clock.monotonic() - asked > settings.step_seconds or self.paused or self.quarantined:
                    return None                            # planned again (its booking kept or given back then)
                await clock.sleep(settings.again_seconds)
            proposal = round_.proposals[0]
            start = clock.now()
            if start - slot.start > settings.late_seconds:
                await self.events.publish(LATE, step=task.id, resource=slot.agent, by=round(start - slot.start, 3))
            self.current = task.id
            self.trace("step", event="accepted", node=task.id, resource=slot.agent)
            await round_.accept(proposal)
            result = await round_.result(settings.step_seconds)
            done = Done(task.id, "failed", slot.agent, start)
            if result is None:
                done.detail = "no result in time"
                await self.events.publish(SUSPECTED, resource=slot.agent, step=task.id)
            elif result.type == b.DONE:
                done.outcome = "done"
                done.reconfigured = any(c.get("idShort") == "Reconfigured" and c.get("value") == "true"
                                        for r in result.elements for c in r.get("value", []))
            else:
                done.detail = "; ".join(t["text"] for e in result.elements for t in e.get("value", []) if isinstance(t, dict))
            done.end = clock.now()
            self.trace("step", event=done.outcome, node=task.id, resource=slot.agent,
                       **({"detail": done.detail} if done.detail else {}))
            self.current = None
            return done

    async def stop(self) -> None:
        if self.running and not self.finished.is_set():   # stopped before its end: its bookings given back
            try:
                await asyncio.wait_for(self.planner.release(), 5.0)
            except (asyncio.TimeoutError, Exception):      # noqa: BLE001 (they lapse by themselves)
                pass
        await super().stop()

    async def move(self, to: str, station: Pose | None) -> None:
        """The unit carried to ``station`` by its own shuttle (the baby line: the estimate's time)."""
        travel = self.settings.travel
        if travel is None or station is None or self.at is None or station == self.at:
            self.at = station or self.at
            return
        start, seconds = self.clock.now(), travel.seconds(self.at, station)
        distance = travel.distance(self.at, station)
        with self.correlated(step=f"to {to}"):
            self.trace("move", to=to, distance=round(distance, 1), seconds=round(seconds, 3))
            await self.clock.sleep(seconds)
        self.moves.append(Move(to, start, self.clock.now(), distance))
        self.at = station

    async def finish(self) -> None:
        await self.planner.release()
        if self.settings.transport:
            if self.shuttle is not None and not self.shuttle_out:
                await self.carry(OUTFEED)                 # unloaded (or, not finished, taken off the line)
        elif self.complete and self.settings.exit is not None:
            await self.move("exit", self.settings.exit)
        if self.quarantined and not any(d.outcome == "quarantine" for d in self.history):
            self.history.append(Done(self.current or "", "quarantine", detail=self.quarantined))
        outcome = "done" if self.complete else "quarantine" if self.quarantined else "failed"
        await self.events.publish(RELEASED, unit=self.unit, outcome=outcome)
        self.finished.set()


    # Carried by the planar table ----------------------------------------------------------------------

    async def carry(self, to: str, slot: Slot | None = None) -> bool:
        """Its leg to ``to`` (a station's agent, ``wait`` or ``Outfeed``), as any step is asked for: called
        for at the transport agent (binding), accepted, carried. True once there; False if refused or
        failed (the plan is made again: its shuttle out of service, quarantine; the station blocked, planned
        without it)."""
        if to == self.docked_at:
            return True
        clock, settings = self.clock, self.settings
        name = leg_of(slot.task.id) if slot else to
        elements = [required(TRANSPORTING), _prop("To", to), _prop("Step", name),
                    _prop("Start", float(slot.start if slot else clock.now())),
                    _prop("Duration", float(slot.end - slot.start if slot else 0.0)),
                    _prop("Priority", self.priority(slot.task.id if slot else None))]
        initiator = Initiator(self)
        with self.correlated(step=f"to {to}"):
            asked = clock.monotonic()
            while True:
                # Asked of every resource agent; only the transport agent it booked with is taken.
                round_ = await initiator.call(elements, key=b.EVERY_RESOURCE, seconds=settings.answer_seconds)
                mine = [p for p in round_.proposals if p.sender == self.carrier]
                await round_.reject(only=[p for p in round_.proposals if p.sender != self.carrier])
                if mine:
                    break
                refused = [r for r in round_.refusals if r.sender == self.carrier]
                busy = any(e.get("idShort") == "Busy" for r in refused for e in r.elements)
                if not busy or clock.monotonic() - asked > settings.step_seconds or self.quarantined:
                    return self._not_carried(to, _why(refused) or "no proposal from the transport agent")
                await clock.sleep(settings.again_seconds)
            proposal = mine[0]
            offer = {e.get("idShort"): e.get("value") for c in proposal.elements for e in c.get("value") or []}
            self.shuttle = int(offer["Shuttle"]) if offer.get("Shuttle") is not None else self.shuttle
            self.docked_at = None
            self.trace("transport", event="accepted", to=to, shuttle=self.shuttle)
            await round_.accept(proposal)
            self.carrying, self.held_up, self.held_times = slot, False, {}
            try:
                result = await round_.result(settings.step_seconds)
            finally:
                self.carrying, self.held_up, self.held_times = None, False, {}
            if result is None or result.type != b.DONE:
                return self._not_carried(to, "no result in time" if result is None else _why([result]))
            done = {e.get("idShort"): e.get("value") for c in result.elements for e in c.get("value") or []}
            if done.get("Shuttle") not in (None, -1, "-1"):      # (the transport agent may have swapped it)
                self.shuttle = int(done["Shuttle"])
        self.docked_at = to if to not in (WAIT, OUTFEED) else None
        if slot is not None:
            self.at = slot.station or self.at
        self.trace("transport", event="carried", to=to, shuttle=self.shuttle)
        return True

    async def choose_again(self, why: str) -> None:
        """Its shuttle held up on the way to the station booked for its next step (the dock taken): the step
        quoted again at every station; one that finishes it sooner by more than ``switch_share`` of the time
        left (12.5) is chosen instead: the leg's booking given back (the transport agent stops the leg, its
        shuttle stays where it is) and the plan made again, from the quotes. Once per step: switched, it
        waits at the new station (the user, 3 Dec: live, a unit switched back and forth three times in 9 s)."""
        slot = self.carrying
        if slot is None or slot.task.id in self.switched or self._choosing.locked():
            return
        async with self._choosing:
            now = self.clock.now()
            quotes = [q for q in await self.planner.quotes(slot.task, now, self.priority) if q.doable]
            if self.carrying is not slot or not self.held_up:
                return                                       # (there meanwhile, or moving on)
            # the travel from where its shuttle is (the table's times), not from its last station
            options = {q.agent: self.planner.option(slot.task, q, now, self.at, seconds=self.held_times.get(q.agent))
                       for q in quotes}
            booked = options.get(slot.agent)
            best = min(options.values(), key=lambda o: (o.finish, o.quote.agent), default=None)
            if booked is None or best is None or best.quote.agent == slot.agent:
                return
            if best.finish >= booked.finish - self.settings.switch_share * max(booked.finish - now, 0.0):
                return
            self.decide("switch", best.quote.agent, alternatives=[o.summary(now) for o in options.values()],
                        criteria=f"its shuttle held up for {slot.agent}; {best.quote.agent} finishes {slot.task.id} "
                                 f"more than {self.settings.switch_share:.0%} of the time left sooner (12.5)",
                        step=slot.task.id, why=why, was=slot.agent)
            self.switched.add(slot.task.id)
            await self.planner.give_back(leg_of(slot.task.id))

    async def _find_carrier(self) -> str | None:
        """The transport agent: a quote for Transporting asked of every resource agent, the one that can
        (the named one, ``Settings.transport``, if none answers)."""
        task = Task("transport", [b.EVERY_RESOURCE], [required(TRANSPORTING)])
        for _ in range(3):
            quotes = [q for q in await self.planner.quotes(task, self.clock.now(), self.priority) if q.doable]
            if quotes:
                self.decide("carrier", quotes[0].agent, alternatives=[q.agent for q in quotes],
                            criteria="quoted Transporting (asked of every resource agent)")
                return quotes[0].agent
            await self.clock.sleep(self.settings.again_seconds)
        return self.settings.transport

    def _not_carried(self, to: str, why: str) -> bool:
        self.trace("transport", event="not carried", to=to, why=why)
        if "is blocked" in why and to not in (WAIT, OUTFEED):     # the station: planned without it
            for step in self.graph.tasks:
                if step not in self.graph.done:
                    self.planner.left_out.setdefault(step, set()).add(to)
        elif "its shuttle" in why and "out of service" in why and not self.quarantined:
            self.shuttle_out = True
            self.quarantined = why
            self.decide("quarantine", "quarantine", alternatives=["wait", "quarantine"],
                        criteria="its shuttle cannot move", shuttle=self.shuttle)
        self.replan(f"not carried to {to}: {why}")
        return False


def _prop(name: str, value) -> dict:
    kind = "xs:double" if isinstance(value, float) else "xs:string"
    return {"modelType": "Property", "idShort": name, "valueType": kind, "value": str(value)}


def _why(messages) -> str:
    return "; ".join(t["text"] for m in messages for e in m.elements if e.get("idShort") == "Reason"
                     for t in e.get("value") or [] if isinstance(t, dict))


class FaultWatch(Cyclic):
    """Its shuttle out of service (the transport agent's ``ShuttleFault``) while it is not being carried
    (during a leg the leg's failure says it): its vial goes no further (a person takes it off)."""
    matches = NOTHING
    critical = False

    async def run(self) -> None:
        agent: RecipeProduct = self.agent
        event = await agent._faults.get()
        if event is not None and event.data.get("unit") == agent.unit and not agent.shuttle_out:
            agent.shuttle_out = True
            agent.quarantined = f"its shuttle {event.data.get('shuttle')} is out of service ({event.data.get('detail')})"
            agent.decide("quarantine", "quarantine", alternatives=["wait", "quarantine"],
                         criteria="its shuttle cannot move", shuttle=event.data.get("shuttle"))
            agent.replan("its shuttle is out of service")


class BlockWatch(Cyclic):
    """A station blocked (a shuttle out of service on its dock: the transport agent's ``StationBlocked``):
    planned without it from now on."""
    matches = NOTHING
    critical = False

    async def run(self) -> None:
        agent: RecipeProduct = self.agent
        event = await agent._blocks.get()
        if event is None:
            return
        blocked = str(event.data.get("agent"))
        for step in agent.graph.tasks:
            if step not in agent.graph.done:
                agent.planner.left_out.setdefault(step, set()).add(blocked)
        if blocked in {resource for _, resource, _ in agent.planner.bookings}:
            agent.replan(f"{blocked} is blocked (a shuttle out of service on its dock)")


class Work(OneShot):
    matches = NOTHING

    async def run(self) -> None:
        agent: RecipeProduct = self.agent
        crashed = False
        try:
            if agent.in_question is not None:             # restarted in the middle of a step (D17)
                agent.quarantined = f"{agent.in_question} in question after a restart: the unit's state is unconfirmed"
                agent.history.append(Done(agent.in_question, "quarantine", detail=agent.quarantined))
                agent.decide("quarantine", agent.in_question, alternatives=["go on", "quarantine"],
                             criteria="a step accepted without a result: its state is unconfirmed (D17)")
            else:
                await agent.go()
        except Exception:
            crashed = True                                # restarted by its supervisor: not finished
            raise
        finally:
            if not crashed and agent.running:
                await agent.finish()


class Renewals(Periodic):
    """The tentative bookings renewed; a lapse, or a unit above in a slot, makes the plan again. Its shuttle
    held up: the next step's station chosen again (``choose_again``)."""
    matches = NOTHING
    critical = False

    async def run(self) -> None:
        agent: RecipeProduct = self.agent
        if agent.planner.booked:
            why = await agent.planner.renew(agent.priority)
            if why:
                agent.replan(why)
        if agent.held_up:
            await agent.choose_again("still held up")


class HeldWatch(Cyclic):
    """Its shuttle held up on the way to its next station (the transport agent's ``LegHeldUp``): that
    station chosen again at once (``choose_again``); moving on again (``held=False``), no longer."""
    matches = NOTHING
    critical = False

    async def run(self) -> None:
        agent: RecipeProduct = self.agent
        event = await agent._held.get()
        if event is None or event.data.get("unit") != agent.unit or agent.carrying is None:
            return
        if event.data.get("held") is False:
            agent.held_up, agent.held_times = False, {}
        else:
            agent.held_up, agent.held_times = True, dict(event.data.get("times") or {})
            await agent.choose_again(f"held up for {event.data.get('agent')}")


class Watch(Cyclic):
    """Line events that touch the plan: a resource booked that was reconfigured (quotes change), failed
    a step or went down."""
    matches = NOTHING
    critical = False

    async def run(self) -> None:
        agent: RecipeProduct = self.agent
        event = await agent._events.get()
        if event is None:
            return
        booked = {resource for _, resource, _ in agent.planner.bookings}
        source = str(event.data.get("agent") or event.source)
        if event.kind == MODULE_STATE and event.data.get("state") != "Execute":
            return                                       # a fault comes as ModuleFault; back in Execute: below
        if event.kind in (RECONFIGURED, RELOCATED, MODULE_STATE) or source in booked:
            agent.replan(f"{event.kind} from {source}")
