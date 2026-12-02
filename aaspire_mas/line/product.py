"""A product agent: one per product to make (an order of three vials has three). It walks its
product's bill of processes (the Production Sequence 4.0 of the product's AAS, ``bop``): each round
it takes the decisions the steps' outputs allow, then asks for the next ready step (the first by its
Order for now; quotes and bookings choose later, mas-framework.md 5.1). Each choice is journaled: the
branch taken and why, the step chosen among the ready set, with the frontier and the remaining work.
A product with only the Production Sequence 2.0 has its steps asked for in their order. A call (a
part made on the line, a child unit) is not run yet: it ends the product.

**Restarted** (by its supervisor, after a crash): it is the same unit, its progress taken from its
previous incarnation (``previous``) or, its process gone, from the journal (``journal``: the unit's
entries, ``restore``). Each step it accepts and each result is journaled (kind ``step``), so a step
that was accepted and has no result is **in question**: the unit's state is unconfirmed (D17), and the
agent sends the unit to quarantine instead of going on with a guess.

For a step: a call for proposals with the step's required capability to every resource agent it
knows; answers are taken until each has answered or the call's replyBy has passed; of the proposals
it chooses the one whose skill is built (no reconfiguration first), else the first, and rejects the
others. When nobody proposes but a module that offers the step is busy (another product's step, or a
proposal of its own waiting for a decision), it asks again after ``again_seconds``, until
``step_seconds`` have passed.

Before it accepts, it has the product carried to the module: a module's proposal says where a shuttle
hands the product over (its station, in the planar table's frame), and unless the product is there
already, the product agent calls for Transporting to that pose. Who may carry it is the resources'
business, through custody (vocabulary 0.7): Transporting needs the resource to hold the product, so
the product agent first asks for Receiving if nobody holds it (a resource with room proposes; the one
accepted holds it from then on), and at the end for Releasing. Every call goes to every resource
agent with the product's state (its HeldBy), and the constraints decide who proposes: nothing here
is about shuttles. Once the product is there it accepts the module's proposal (the proposal is
binding, so the module waits for it) and waits for the result. A step that cannot be carried to its
module fails.

A step that fails is asked for again of the other resource agents (``retries`` times); a step nobody
proposes for, or that fails each time, ends the product (what was done, each attempt and each
transport and each change of custody, is in ``history``). ``report_to`` (whoever ordered, the order's conversation) is informed
at the end: ``informConfirm`` with the steps when every step was done, else ``failure``
(aaspire_mas.line.orders).

Each call for proposals is a conversation: its answers are taken until every resource agent asked has
answered or the call's replyBy has passed; a proposal that comes after its call is over is rejected,
so that it does not hold its module. The agent mints its unit's id (``urn:uuid:``, D35), which its trace
carries, and records each choice of a proposal as a decision with the proposals it was chosen from.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Callable
import uuid

from aaspire_mas import Agent, OneShot
from aaspire_mas.agent import NOTHING
from aaspire_mas.protocols.cnp import Initiator, LateProposals, Round

from ..protocols import bidding as i40
from .aas import HELD_BY, Offer, request, state_element, state_of, steps, transport_request
from .bop import CALL, DECISION, Node, Walk, read as read_bop
from .orders import ORDERING
from aaspire_mas.protocols.bookings import BOOKING
from aaspire_mas.protocols.quotes import QUOTING

ROLE = i40.REQUESTER
TRANSPORT, RECEIVE, RELEASE = "Transporting", "Receiving", "Releasing"     # their names in the history
HANDLING = (RECEIVE, TRANSPORT, RELEASE)       # what moves the product, not a step of it


@dataclass
class Done:
    step: str
    resource: str | None = None
    skill: str | None = None
    outcome: str = ""                          # done, failed, nobody
    detail: str = ""
    proposals: int = 0
    refusals: int = 0
    seconds: float = 0.0
    results: dict = field(default_factory=dict)
    agent: str | None = None                   # the resource agent that carried it out (its name)
    reconfigured: bool = False                 # the module was reconfigured for it first


class ProductAgent(Agent):
    kind = "product"
    protocols = ((i40.BIDDING, i40.REQUESTER), (QUOTING, i40.REQUESTER), (BOOKING, i40.REQUESTER), (ORDERING, "productAgent"))
    def __init__(self, address: str, product: dict, resources: Callable[[], list[str]] | None = None,
                 answer_seconds: float = 3.0, step_seconds: float = 600.0, retries: int = 1,
                 again_seconds: float = 1.0, report_to: tuple[str, str] | None = None, count: int | None = None,
                 horizon: int = 3, previous: "ProductAgent | None" = None, journal: list[dict] | None = None,
                 runtime=None):
        super().__init__(address, runtime)
        self.product, self.resources = product, resources
        self.answer_seconds, self.step_seconds, self.retries = answer_seconds, step_seconds, retries
        self.again_seconds, self.report_to = again_seconds, report_to
        self.history: list[Done] = []
        self.state: dict[str, object] = {HELD_BY: ""}           # the product's, by meaning: who holds it
        self.at: tuple[float, float, float] | None = None      # where the product is on the table
        self.finished = asyncio.Event()
        self.unit = f"urn:uuid:{uuid.uuid4()}"                   # the unit it makes (D35)
        self.context.update(unit=self.unit, product=self.name)
        self.bop = read_bop(product)                             # its bill of processes, if it has one
        self.walk = Walk(self.bop, count) if self.bop is not None else None
        self.horizon = horizon                                   # how far its look-ahead goes (steps)
        self.initiator = Initiator(self)
        self.current: str | None = None                          # the step accepted, its result not in
        self.in_question: str | None = None                      # restarted with a step in question
        if previous is not None:
            self.unit, self.history, self.state, self.at = previous.unit, previous.history, previous.state, previous.at
            self.walk, self.in_question = previous.walk, previous.current
            self.context.update(unit=self.unit)
        elif journal:
            self.restore(journal)

    def restore(self, entries: list[dict]) -> None:
        """Its unit and progress from the journal: the steps done with their outputs, the one in question."""
        mine = [e for e in entries if e.get("kind") == "step" and e.get("agent") == self.address] or \
               [e for e in entries if e.get("kind") == "step"]
        if not mine:
            return
        self.unit = mine[0].get("unit") or self.unit
        self.context.update(unit=self.unit)
        accepted = None
        for entry in mine:
            if entry.get("event") == "accepted":
                accepted = entry.get("node")
            elif entry.get("node") == accepted:
                accepted = None
                if entry.get("event") == "done" and self.walk is not None:
                    try:
                        self.walk.complete(entry["node"], entry.get("outputs") or {})
                    except (KeyError, ValueError):               # a handling step (Receiving, ...): not in the BoP
                        pass
                self.history.append(Done(entry["node"], entry.get("resource"), outcome=entry.get("event", "")))
        self.in_question = accepted

    @property
    def name(self) -> str:
        return self.product["assetAdministrationShells"][0]["idShort"]

    @property
    def complete(self) -> bool:
        """Every step of the product was carried out (of its bill of processes: on the branches taken)."""
        if self.walk is not None:
            return self.walk.finished
        return {s.name for s in steps(self.product)} <= {d.step for d in self.history if d.outcome == "done"}

    @property
    def held_by(self) -> str:
        """The resource that has the product in its custody (its AAS's idShort), empty if none."""
        return str(self.state.get(HELD_BY) or "")

    @property
    def done(self) -> bool:
        return self.finished.is_set() and self.complete

    def record(self) -> list[dict]:
        """What was done, as interaction elements: the product, its agent, each attempt at a step."""
        def prop(name, value, kind="xs:string"):
            return {"modelType": "Property", "idShort": name, "valueType": kind, "value": str(value)}
        attempts = []
        for i, d in enumerate(self.history, 1):
            results = [prop(k, v) for k, v in d.results.items()]
            attempts.append({"modelType": "SubmodelElementCollection", "idShort": f"Step{i:02d}", "value": [
                prop("Name", d.step), prop("Outcome", d.outcome), prop("Resource", d.resource or ""),
                prop("Skill", d.skill or ""), prop("Reconfigured", str(d.reconfigured).lower(), "xs:boolean"),
                prop("Seconds", round(d.seconds, 2), "xs:double"), prop("Detail", d.detail),
                {"modelType": "SubmodelElementCollection", "idShort": "Results", "value": results}]})
        return [{"modelType": "SubmodelElementCollection", "idShort": "Product", "value": [
            prop("Product", self.name), prop("Agent", self.address), prop("Unit", self.unit),
            {"modelType": "SubmodelElementCollection", "idShort": "Steps", "value": attempts}]}]

    async def setup(self) -> None:
        self.add_behaviour(Order())
        self.add_behaviour(LateProposals())          # a proposal after its round: rejected


class Order(OneShot):
    matches = NOTHING                                    # its messages come to its rounds' conversations

    async def run(self) -> None:
        agent: ProductAgent = self.agent
        crashed = False
        try:
            if agent.in_question is not None:                # restarted in the middle of a step (D17)
                agent.history.append(Done(agent.in_question, outcome="quarantine",
                                          detail="in question after a restart: the unit's state is unconfirmed"))
                agent.decide("quarantine", agent.in_question, alternatives=["go on", "quarantine"],
                             criteria="a step accepted without a result: its state is unconfirmed (D17)")
            elif agent.walk is not None:
                await self.along(agent.walk)
            else:
                for step in steps(agent.product):
                    with agent.correlated(step=step.name):
                        done = await self.attempt(step.name, step.required)
                    if done.outcome != "done":
                        break
        except Exception:
            crashed = True                     # its supervisor restarts it: the unit is not finished
            raise
        finally:
            if not crashed:
                await self._finish()

    async def _finish(self) -> None:
        """The unit off its carrier, whoever ordered told, the agent finished."""
        agent: ProductAgent = self.agent
        if agent.held_by and agent.running:   # off its carrier (not while the agent is being stopped)
            with agent.correlated(step=RELEASE):
                agent.history.append(await self.custody(RELEASE))
        if agent.report_to:
            orderer, conversation = agent.report_to
            await self.send(i40.I40Message(i40.DONE if agent.complete else i40.FAILED, agent.address, orderer,
                                           conversation, agent.record(), ROLE, protocol=ORDERING))
        agent.finished.set()

    async def along(self, walk: Walk) -> None:
        """The bill of processes, round by round, until no step is ready (finished, or a step failed)."""
        agent: ProductAgent = self.agent
        while True:
            for taken in walk.resolve():
                node, condition = taken.node, taken.node.condition
                with agent.correlated(step=node.id):
                    agent.decide(f"branch at {node.id}", taken.label,
                                 alternatives=[b.id for b in node.branches] if node.kind == DECISION else ["runs", "skipped"],
                                 criteria=f"{condition.step}.{condition.output} {condition.operator} {condition.expected}"
                                 if condition.type == "comparison" else f"every {condition.every}th product",
                                 value=walk.outputs.get(condition.step, {}).get(condition.output), why=taken.why or None)
            ready = walk.ready()
            if not ready:
                return
            node = ready[0]
            agent.decide("next step", node.id, alternatives=[n.id for n in ready],
                         criteria="the first ready by its Order", frontier=[n.id for n in walk.frontier(agent.horizon)],
                         remaining=walk.remaining())
            with agent.correlated(step=node.id):
                done = await self.attempt(node.id, node.required[0]) if node.kind != CALL and node.required else self.cannot(node)
            if done.outcome != "done":
                return
            walk.complete(node.id, {o: done.results[o] for o in node.outputs if o in done.results})

    def cannot(self, node: Node) -> Done:
        done = Done(node.id, outcome="nobody", detail=f"{node.part} is a part made on the line: calls are not run yet"
                    if node.kind == CALL else f"{node.id} names no required capability")
        self.agent.history.append(done)
        return done

    async def attempt(self, name: str, required: dict) -> Done:
        """A step, asked for again of the others when it fails (``retries`` times); its last attempt."""
        agent: ProductAgent = self.agent
        left_out: set[str] = set()
        for _ in range(1 + agent.retries):
            done = await self.ask(name, required, left_out)
            agent.history.append(done)
            if done.outcome != "failed" or done.agent is None:
                break
            left_out.add(done.agent)
        return done

    def keys(self, required: dict, planning: bool = False) -> list[str]:
        """Where to call for a capability when the agent has no directory of resources: every resource
        agent (``cap/**``), each of which decides from its own AAS whether it can (a proposal) or not (a
        refusal with its reasons); with ``planning``, every one that can plan a skill for it (asked only
        when nobody offers it, built or described)."""
        from .aas import at, meanings
        name = next(iter(meanings(at(required, "Capability"))), "").rsplit("/", 1)[-1]
        if planning:
            return ["planning/*"] if name and name not in ("Receiving", "Releasing", "Transporting", "Buffering") else []
        return [i40.EVERY_RESOURCE] if name else []       # every resource agent: each decides if it can

    async def call(self, required: dict, resources: list[str] | None, keys: list[str] | None = None) -> Round:
        """One call for proposals: to the resources named, or (none named) to those serving ``keys``."""
        agent: ProductAgent = self.agent
        return await agent.initiator.call([required, state_element(agent.state)], to=resources or [],
                                          key=keys if resources is None else None, seconds=agent.answer_seconds)

    async def proposals(self, name: str, required: dict, left_out: set[str] = frozenset()):
        """Calls for proposals until one comes, asking again while the only ones that could propose
        are busy: the step's record so far, the proposals ranked (with their offers), the round, when it
        started."""
        agent: ProductAgent = self.agent
        clock = agent.clock
        started = clock.monotonic()
        planning = False
        while True:
            named = agent.resources() if agent.resources is not None else None
            round_ = await self.call(required, [r for r in named if r not in left_out] if named is not None else None,
                                     self.keys(required, planning))
            proposals = [(p, Offer.from_element(p.elements[0])) for p in round_.proposals if p.sender not in left_out]
            await round_.reject(only=[p for p in round_.proposals if p.sender in left_out])   # not held for nothing
            if proposals or clock.monotonic() - started > agent.step_seconds:
                break
            if not round_.busy:
                if named is None and not planning and self.keys(required, planning=True):
                    planning = True                              # nobody offers it: ask those that can plan it
                    agent.decide(f"ask for a skill planned for {name}", "planning/*", alternatives=["planning/*", "give up"],
                                 criteria="nobody offers it, built or described")
                    continue
                break
            await clock.sleep(agent.again_seconds)               # busy (a step, or planning): ask again
        refusals = len(round_.refusals) + len(round_.not_understood)
        done = Done(name, proposals=len(proposals), refusals=refusals)
        if not proposals:
            await round_.reject()
            done.outcome = "nobody"
            done.detail = (f"{round_.busy} resource agents that offer it stayed busy" if round_.busy else
                           f"no proposal from {refusals} resource agents" + (f", {len(round_.unreached)} not reached"
                                                                            if round_.unreached else ""))
            done.seconds = clock.monotonic() - started
            return done, [], round_, started
        # A built skill before one a reconfiguration creates; then whoever answered first.
        ranked = sorted(proposals, key=lambda p: not p[1].built)
        allowed = [p for p in ranked if not agent.permitted("accept", resource=p[1].resource, skill=p[1].skill, built=p[1].built)]
        if not allowed:
            await round_.reject()
            done.outcome, done.detail = "nobody", "the line's policy allows none of the proposals"
            return done, [], round_, started
        agent.decide(f"resource for {name}", allowed[0][1].resource,
                     alternatives=[{"resource": o.resource, "skill": o.skill, "built": o.built} for _, o in ranked],
                     criteria="allowed by the policy; a built skill before a reconfiguration, then the first to answer",
                     inputs=[a.message_id for a, _ in ranked])
        return done, allowed, round_, started

    async def ask(self, name: str, required: dict, left_out: set[str] = frozenset()) -> Done:
        """A step: the module chosen, the product carried there, the step carried out."""
        agent: ProductAgent = self.agent
        done, proposals, round_, started = await self.proposals(name, required, left_out)
        if not proposals:
            return done
        chosen = proposals[0]
        await round_.reject(but=chosen[0])
        station = chosen[1].station
        if station is not None and station != agent.at:
            moved = await self.custody(RECEIVE) if not agent.held_by else None    # Transporting needs a holder
            if moved is not None:
                agent.history.append(moved)
            if moved is None or moved.outcome == "done":
                moved = await self.transport(station)
                agent.history.append(moved)
            if moved.outcome != "done":
                await round_.reject(only=[chosen[0]])
                done.resource, done.outcome = chosen[1].resource, "failed"
                done.detail = f"not carried to {chosen[1].resource}: {moved.detail or moved.outcome}"
                done.seconds = agent.clock.monotonic() - started
                return done
        return await self.carry_out(done, chosen, round_, started)

    async def transport(self, station: tuple[float, float, float]) -> Done:
        """The product carried to ``station`` (by the resource that holds it: the others refuse)."""
        agent: ProductAgent = self.agent
        done = await self.handling(TRANSPORT, transport_request(*station))
        if done.outcome == "done":
            agent.at = station
        return done

    async def custody(self, name: str) -> Done:
        """Receiving or Releasing: who holds the product changes (the result says)."""
        return await self.handling(name, request(name))

    async def handling(self, name: str, required: dict) -> Done:
        """A call for something done to carry the product, not a step of it."""
        done, proposals, round_, started = await self.proposals(name, required)
        if not proposals:
            return done
        await round_.reject(but=proposals[0][0])
        return await self.carry_out(done, proposals[0], round_, started)

    async def carry_out(self, done: Done, chosen: tuple, round_: Round, started: float) -> Done:
        """Accept the chosen proposal and wait for its result."""
        agent: ProductAgent = self.agent
        answer, offer = chosen
        agent.current = done.step
        agent.trace("step", event="accepted", node=done.step, resource=offer.resource, skill=offer.skill)
        await round_.accept(answer, [offer.element()])
        done.resource, done.skill, done.agent = offer.resource, offer.skill, answer.sender
        result = await round_.result(agent.step_seconds)
        if result is None:
            done.outcome, done.detail = "failed", "no result in time"
        elif result.type == i40.DONE:
            done.outcome = "done"
            done.results = {e["idShort"]: e.get("value") for r in result.elements for c in r.get("value", [])
                            if c.get("idShort") == "Results" for e in c.get("value", [])}
            done.reconfigured = any(c.get("idShort") == "Reconfigured" and c.get("value") == "true"
                                    for r in result.elements for c in r.get("value", []))
            agent.state.update(state_of(result.elements))          # who holds it now, if that changed
        else:
            done.outcome = "failed"
            done.detail = "; ".join(t["text"] for e in result.elements for t in e.get("value", []) if isinstance(t, dict))
        done.seconds = agent.clock.monotonic() - started
        agent.trace("step", event=done.outcome, node=done.step, resource=offer.resource, outputs=done.results,
                    **({"detail": done.detail} if done.detail else {}))
        agent.current = None
        return done
