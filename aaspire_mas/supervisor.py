"""The supervisor (mas-framework.md, section 6): who starts, ends and restarts agents. One per process.

A child is a ``Child``: its name, how it is made (``make(previous)``: ``previous`` is the incarnation
it replaces, None the first time, so a restart carries its state over), and its restart rule:

| Rule | Restarted when |
| --- | --- |
| ``permanent`` | it crashed or was not ready (a resource agent: as long as its AAS is there) |
| ``transient`` | it crashed, not when it ended by itself (a product agent: until its unit is released) |
| ``temporary`` | never |

A child restarted more than ``intensity`` times within ``period`` seconds is given up (its agent is
broken, not unlucky) and ``Down`` is published. A child that is not ready (``NotReady``) is tried again
after ``backoff`` seconds, doubling up to ``max_backoff``. Each start, restart, give-up and end is
journaled; a restart names the run it replaces, so the two hash chains are linked.

One supervisor per line (``watch_line``) also watches the line's liveliness: an agent whose token goes
without its interface saying ``stopped`` went down (its process died, its computer left the
network): ``Down``; when it is back: ``Up``. The others only supervise their own children.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Callable

from .agent import Agent, NotReady
from .protocols.events import DOWN, UP, Events
from .transport import DELETE

PERMANENT, TRANSIENT, TEMPORARY = "permanent", "transient", "temporary"


@dataclass
class Child:
    name: str
    make: Callable[[Agent | None], Agent]
    restart: str = PERMANENT
    intensity: int = 3
    period: float = 60.0
    backoff: float = 2.0                  # the first retry's wait; doubled after each failure, up to max_backoff
    max_backoff: float = 60.0
    wait: float = 0.0
    agent: Agent | None = None
    restarts: list[float] = field(default_factory=list)
    ended: bool = False
    gave_up: str = ""


class Supervisor(Agent):
    kind = "supervisor"
    last = False

    def __init__(self, address: str = "supervisor", watch_line: bool = False, runtime=None):
        super().__init__(address, runtime)
        self.watch_line = watch_line
        self.children: dict[str, Child] = {}
        self.events = Events(self)
        self.down: set[str] = set()

    def describe(self) -> dict:
        return {"children": {name: {"restart": c.restart, "state": c.agent.lifecycle if c.agent else "none",
                                    "restarts": len(c.restarts), "gave_up": c.gave_up or None}
                             for name, c in self.children.items()}, "watch_line": self.watch_line}

    async def setup(self) -> None:
        if self.watch_line:
            self._alive = await self.runtime.transport.watch_alive("**")
            self.spawn(self._watch(), "liveliness")
            self.publishes(f"events/{DOWN}/{self.address}", f"events/{UP}/{self.address}")

    # Children -----------------------------------------------------------------------------------------

    async def supervise(self, child: Child) -> Agent | None:
        """Start ``child``; its agent, or None if it is not ready yet (it is tried again)."""
        self.children[child.name] = child
        return await self._start(child, previous=None)

    async def _start(self, child: Child, previous: Agent | None) -> Agent | None:
        agent = child.make(previous)
        agent.watchers.append(self._crashed)
        child.agent = agent
        try:
            await agent.start()
        except Exception as e:                        # noqa: BLE001 (NotReady, or a start that failed)
            why = str(e) if isinstance(e, NotReady) else f"{type(e).__name__}: {e}"
            self.trace("lifecycle", event="child not ready", child=child.name, why=why)
            if child.restart != TEMPORARY and not child.ended:
                child.wait = min(child.wait * 2, child.max_backoff) if child.wait else child.backoff
                self.spawn(self._retry(child, child.wait), f"retry {child.name}")
            return None
        child.wait = 0.0
        self.trace("lifecycle", event="restarted" if previous else "spawned", child=child.name, child_run=agent._chain.run,
                   **({"previous_run": previous._chain.run} if previous else {}))
        await self._children_changed()
        return agent

    async def _children_changed(self) -> None:
        """Its interface (its children) published again."""
        if self.running:
            await self._announce(self.lifecycle)

    async def _retry(self, child: Child, wait: float) -> None:
        await self.clock.sleep(wait)
        if child.ended or (child.agent and child.agent.running):
            return
        await self._start(child, previous=child.agent)

    def _crashed(self, agent: Agent, why: str) -> None:
        child = next((c for c in self.children.values() if c.agent is agent), None)
        if child is not None:
            self.spawn(self._restart(child, why), f"restart {child.name}")

    async def _restart(self, child: Child, why: str) -> None:
        previous = child.agent
        await previous.stop()
        if child.restart == TEMPORARY or child.ended:
            return
        now = self.clock.monotonic()
        child.restarts = [t for t in child.restarts if now - t < child.period] + [now]
        if len(child.restarts) > child.intensity:
            child.gave_up = f"crashed {len(child.restarts)} times within {child.period:.0f} s: {why}"
            self.decide(f"give up {child.name}", "give up", alternatives=["restart", "give up"],
                        criteria=f"at most {child.intensity} restarts within {child.period:.0f} s", why=why)
            await self.events.publish(DOWN, agent=child.name, why=child.gave_up)
            return
        self.decide(f"restart {child.name}", "restart", alternatives=["restart", "give up"],
                    criteria=f"{child.restart}: restarted after a crash", why=why)
        await self._start(child, previous=previous)

    async def end(self, name: str, reason: str = "") -> None:
        """End a child for good (its unit released, its AAS deleted)."""
        child = self.children.get(name)
        if child is None:
            return
        child.ended = True
        if child.agent is not None and child.agent.running:
            await child.agent.stop()
        self.trace("lifecycle", event="ended", child=name, reason=reason)
        del self.children[name]
        await self._children_changed()

    async def stop(self) -> None:
        # A child that stops last (the recorder) is left to the runtime: it stops it once every other
        # agent's last entries are in the journal.
        for child in list(self.children.values()):
            if child.agent is not None and getattr(child.agent, "last", False):
                continue
            child.ended = True
            if child.agent is not None and child.agent.running:
                await child.agent.stop()
        await super().stop()

    # The line's liveliness ---------------------------------------------------------------------------

    async def _watch(self) -> None:
        transport = self.runtime.transport
        async for sample in self._alive:
            name = sample.key
            if sample.kind == DELETE:
                await self.clock.sleep(0.5)               # a stop's last interface may come just after its token
                interface = await transport.latest(f"agent/{name}/interface")
                state = json.loads(interface[0].payload).get("state") if interface else None
                if state != "stopped":
                    self.down.add(name)
                    await self.events.publish(DOWN, agent=name, state=state or "unknown")
            elif name in self.down:
                self.down.discard(name)
                await self.events.publish(UP, agent=name)
