"""The baby line's resource agent: a station with named skills, no AAS and no matching. A skill is
offered by its name: the agent serves ``cap/<Skill>/<agent>`` for each, and a requirement names the
skill it needs (``Required``). It stands at a ``station`` on the table (its transfer point: x, y, rz in
mm and degrees), which its quotes and proposals carry; ``relocate`` moves it (its interface says so,
``Relocated`` tells the units).

A skill is **built** (Ready) or only **described** (AfterReconfiguration: its setup time first); the
agent creates a described skill only when a proposal that needs it is accepted, journals that as a
decision and publishes ``Reconfigured``. It quotes from its booking list, proposes when it is free,
holds a proposal until its decision, runs an accepted step (its duration on the agent's clock),
publishes ``StepFailed`` when a step fails (``fails``: the next n runs fail, a fault for the tests),
and drops the bookings of a unit that was released. Its module is simulated (``SimulatedModule``):
brought to Execute in its start-up, watched while it runs, every change and fault broadcast
(``aaspire_mas.protocols.modules``). Orders: pause (it quotes Unavailable, proposes nothing), take out and
put back, recover (its module to Execute again after a fault).
"""
from __future__ import annotations

from dataclasses import dataclass
import json

from aaspire_mas import Agent, Cyclic
from aaspire_mas.agent import NotReady
from aaspire_mas.governance import PUT_BACK, TAKE_OUT
from aaspire_mas.message import I40Message
from aaspire_mas.protocols import bidding as b
from aaspire_mas.protocols.bookings import (BOOKING, DONE as BOOKED_DONE, FAILED as BOOKED_FAILED, STARTED, BookingList,
                                            Bookings, fit)
from aaspire_mas.protocols.cnp import Awards, Calls, serve_calls
from aaspire_mas.protocols.events import RECONFIGURED, RELEASED, RELOCATED, STEP_FAILED, Events
from aaspire_mas.protocols.planning import timing_of
from aaspire_mas.protocols.modules import (EXECUTE, MODULE_FAULT, MODULE_STATE, RECOVER, ModuleWatch, Moduled,
                                           SimulatedModule, name as state_name)
from aaspire_mas.protocols.travel import Stationed
from aaspire_mas.protocols.quotes import AFTER_RECONFIGURATION, BUSY, CANNOT_DO, QUOTE, QUOTING, READY, REQUEST, UNAVAILABLE, Quote

DECISION_SECONDS = 60.0          # how long a proposal is held for its decision
QUOTE_SECONDS = 60.0             # how long a quote is valid


class StepFailed(Exception):
    pass


@dataclass
class Skill:
    name: str
    duration: float
    built: bool = True
    setup: float = 0.0               # creating it, when only described
    fails: int = 0                   # the next n runs fail


@dataclass
class Run:
    unit: str
    step: str
    skill: str
    start: float
    end: float
    outcome: str
    reconfigured: bool = False


def required(skill: str) -> dict:
    """A requirement: the skill needed, by name."""
    return {"modelType": "Property", "idShort": "Required", "valueType": "xs:string", "value": skill}


def required_of(elements: list[dict]) -> str:
    return next((str(e.get("value")) for e in elements if e.get("idShort") == "Required"), "")


def reasons(why: str, busy: bool = False) -> list[dict]:
    found = [{"modelType": "MultiLanguageProperty", "idShort": "Reason", "value": [{"language": "en", "text": why}]}]
    if busy:
        found.append({"modelType": "Property", "idShort": "Busy", "valueType": "xs:boolean", "value": "true"})
    return found


class SkillResource(Moduled, Stationed, Agent):
    kind = "resource"
    protocols = ((b.BIDDING, b.PROVIDER), (QUOTING, b.PROVIDER), (BOOKING, b.PROVIDER))
    controls = Agent.controls + (TAKE_OUT, PUT_BACK, RECOVER)

    def __init__(self, address: str, skills: list[Skill], station: tuple[float, float, float] | None = None,
                 module: SimulatedModule | None = None, runtime=None):
        super().__init__(address, runtime)
        self.module = module if module is not None else SimulatedModule()
        self.skills = {s.name: s for s in skills}
        self.station = station
        self.bookings = BookingList()
        self.events = Events(self)
        self.proposed: dict[str, tuple[Skill, float]] = {}       # by conversation: the skill, until when
        self.doing: tuple[str, str] | None = None                 # (unit, step) running now
        self.free_at = 0.0                                        # when the step running ends
        self.available = True
        self.runs: list[Run] = []
        self.context.update(resource=address)

    # Start-up and interface ---------------------------------------------------------------------------

    def key(self, skill: str) -> str:
        return f"cap/{skill}/{self.address}"

    def module_port(self):
        return self.module

    async def prepare(self) -> None:
        if not self.skills:
            raise NotReady(f"{self.address} has no skills")
        self.publishes(f"events/{MODULE_STATE}/{self.address}", f"events/{MODULE_FAULT}/{self.address}")
        await self.start_module()

    async def setup(self) -> None:
        for behaviour in (Calls(), Awards(), Bookings(), Released(), ModuleWatch()):
            self.add_behaviour(behaviour)
        for skill in self.skills:
            await serve_calls(self, self.key(skill))
        await self.serve(f"resource/{self.address}/bookings", self._bookings)
        self._released = await self.events.subscribe(RELEASED, history=False)
        self.publishes(f"resource/{self.address}/state", f"events/{RECONFIGURED}/{self.address}",
                       f"events/{STEP_FAILED}/{self.address}", f"events/{RELOCATED}/{self.address}")
        await self.publish_state()

    def describe(self) -> dict:
        return {"skills": [{"name": s.name, "built": s.built, "duration": s.duration, "setup": s.setup}
                           for s in self.skills.values()], "available": self.available,
                "module": state_name(self.module_state),
                "station": list(self.station) if self.station else None}

    async def publish_state(self) -> None:
        now = self.clock.now()
        state = {"resource": self.address, "available": self.available, "paused": self.paused,
                 "module": state_name(self.module_state),
                 "station": list(self.station) if self.station else None,
                 "doing": list(self.doing) if self.doing else None, "time": now,
                 "bookings": [b.__dict__ for b in self.bookings.live(now)]}
        await self.runtime.transport.publish(f"resource/{self.address}/state", json.dumps(state).encode(), keep=True, history=1)

    async def _bookings(self, request) -> bytes:
        return json.dumps([b.__dict__ for b in self.bookings.live(self.clock.now())]).encode()

    # What it can do -----------------------------------------------------------------------------------

    def assess(self, name: str) -> tuple[str, Skill | None, str]:
        if not self.available or self.paused:
            return UNAVAILABLE, None, f"{self.address} is {'taken out' if not self.available else 'paused'}"
        if not self.module_ok:
            return UNAVAILABLE, None, f"{self.address}'s module is {state_name(self.module_state)}"
        skill = self.skills.get(name)
        if skill is None:
            return CANNOT_DO, None, f"{self.address} has no skill {name!r}"
        if not skill.built:
            refused = (self.permitted("offer", resource=self.address, skill=name, built=False)
                       or self.permitted("reconfigure", resource=self.address, skill=name, planned=False))
            if refused:
                return CANNOT_DO, None, refused
            return AFTER_RECONFIGURATION, skill, ""
        return READY, skill, ""

    def reserved(self) -> bool:
        now = self.clock.now()
        for conversation in [c for c, (_, until) in self.proposed.items() if until < now]:
            del self.proposed[conversation]
        return bool(self.proposed)

    async def answer(self, message: I40Message) -> I40Message | None:
        """A quote request (served under its keys beside the calls)."""
        if message.type != REQUEST:
            return message.answer(b.NOT_UNDERSTOOD, [], b.PROVIDER)
        return message.answer(QUOTE, [self.quote(message).element()], b.PROVIDER)

    def quote(self, request: I40Message) -> Quote:
        kind, skill, why = self.assess(required_of(request.elements))
        now = self.clock.now()
        quote = Quote(kind, self.address, self.address, valid_until=now + QUOTE_SECONDS, reasons=[why] if why else [])
        if skill is not None:
            after, _, priority = timing_of(request.elements)
            quote.skill, quote.duration, quote.setup = skill.name, skill.duration, 0.0 if skill.built else skill.setup
            quote.station = self.station
            unit = request.context.get("unit") or request.sender
            quote.busy = [(b.start, b.end) for b in self.bookings.blocking(now, unit, priority)]
            if self.doing:
                quote.busy.append((now, self.free_at))
            quote.earliest = fit(quote.busy, quote.setup + quote.duration, max(after, now))
            if kind == READY and quote.earliest > max(after, now) + 1e-9:
                quote.kind = BUSY
        return quote

    # The contract net ---------------------------------------------------------------------------------

    async def propose(self, call: I40Message) -> I40Message | None:
        if b.expired(call, self.clock.now()):
            return None
        kind, skill, why = self.assess(required_of(call.elements))
        if skill is None:
            return call.answer(b.REFUSE, reasons(why), b.PROVIDER)
        if self.doing or self.reserved():
            return call.answer(b.REFUSE, reasons(f"{self.address} is busy", busy=True), b.PROVIDER)
        self.proposed[call.conversation] = (skill, self.clock.now() + DECISION_SECONDS)
        return call.answer(b.PROPOSAL, [{"modelType": "SubmodelElementCollection", "idShort": "Offer", "value": [
            {"modelType": "Property", "idShort": "Resource", "valueType": "xs:string", "value": self.address},
            {"modelType": "Property", "idShort": "Skill", "valueType": "xs:string", "value": skill.name},
            {"modelType": "Property", "idShort": "Built", "valueType": "xs:boolean", "value": str(skill.built).lower()},
            {"modelType": "Property", "idShort": "Duration", "valueType": "xs:double", "value": str(skill.duration)},
            {"modelType": "Property", "idShort": "Setup", "valueType": "xs:double", "value": str(skill.setup)},
            *self.station_element()]}], b.PROVIDER)

    async def rejected(self, decision: I40Message) -> None:
        self.proposed.pop(decision.conversation, None)

    async def perform(self, accept: I40Message) -> list[dict]:
        skill, _ = self.proposed.pop(accept.conversation, (None, 0.0))
        if skill is None:
            raise StepFailed(f"{self.address}'s proposal had lapsed")
        unit, step = str(accept.context.get("unit") or accept.sender), str(accept.context.get("step") or "")
        clock = self.clock
        started, reconfigured = clock.now(), False
        self.doing = (unit, step)
        self.free_at = started + skill.duration + (0.0 if skill.built else skill.setup)
        try:
            await self.publish_state()
            if not skill.built:
                await self.reconfigure(skill, unit, step)
                reconfigured = True
            if refused := self.permitted("run", resource=self.address, skill=skill.name, arguments={}):
                raise StepFailed(refused)
            self.bookings.mark(unit, step, STARTED)
            await clock.sleep(skill.duration)
            if self.module.state != EXECUTE:
                raise StepFailed(f"{self.address}'s module left Execute ({state_name(self.module.state)})")
            if skill.fails > 0:
                skill.fails -= 1
                raise StepFailed(f"{skill.name} failed on {self.address}")
            self.bookings.mark(unit, step, BOOKED_DONE)
            self.runs.append(Run(unit, step, skill.name, started, clock.now(), "done", reconfigured))
            return [{"modelType": "SubmodelElementCollection", "idShort": "Result", "value": [
                {"modelType": "Property", "idShort": "Skill", "valueType": "xs:string", "value": skill.name},
                {"modelType": "Property", "idShort": "Reconfigured", "valueType": "xs:boolean", "value": str(reconfigured).lower()},
                {"modelType": "SubmodelElementCollection", "idShort": "Results", "value": [
                    {"modelType": "Property", "idShort": "Seconds", "valueType": "xs:double",
                     "value": str(round(clock.now() - started, 3))}]}]}]
        except Exception as e:
            self.bookings.mark(unit, step, BOOKED_FAILED)
            self.runs.append(Run(unit, step, skill.name, started, clock.now(), "failed", reconfigured))
            await self.events.publish(STEP_FAILED, skill=skill.name, unit=unit, step=step, error=f"{type(e).__name__}: {e}"[:300])
            raise
        finally:
            self.doing = None
            await self.publish_state()

    async def reconfigure(self, skill: Skill, unit: str, step: str) -> None:
        """Create the described skill: only now, a proposal that needs it having been accepted."""
        self.decide(f"reconfigure for {skill.name}", skill.name, alternatives=["reconfigure now", "refuse"],
                    criteria="a proposal that needs it was accepted (binding)", unit=unit, step=step, setup=skill.setup)
        await self.clock.sleep(skill.setup)
        skill.built = True
        await self.events.publish(RECONFIGURED, skill=skill.name, setup=skill.setup)
        await self._announce(self.lifecycle)                  # its interface: the skill built

    # Orders -------------------------------------------------------------------------------------------

    async def control(self, action: str, arguments: dict) -> str | None:
        if action in (TAKE_OUT, PUT_BACK):
            self.available = action == PUT_BACK
            await self._announce(self.lifecycle)
            await self.publish_state()
            return None
        if action == RECOVER:
            return await self.recover()
        found = await super().control(action, arguments)
        await self.publish_state()
        return found


class Released(Cyclic):
    """A unit released: its bookings here dropped (its agent gave them back; this is in case it could not)."""
    critical = False

    async def run(self) -> None:
        agent: SkillResource = self.agent
        event = await agent._released.get()
        if event is not None and agent.bookings.drop(str(event.data.get("unit") or "")):
            await agent.publish_state()
