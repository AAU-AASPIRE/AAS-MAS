"""A resource agent's module (mas-framework.md, 5.10; mas-startup.md, section 4): its PackML state,
brought to Execute in the agent's start-up, watched while the agent runs, every change and every fault
broadcast to the line.

**At start-up** (``Moduled.start_module``, from the agent's ``prepare``): the module is brought to
Execute from wherever it is (Clear from Aborted, Reset from Stopped, Start from Idle), under the agent's
own session (occupied meanwhile, released after). If it is not reachable, is occupied by someone else,
or does not reach Execute in ``start_seconds``, the agent publishes ``ModuleFault`` (why, the state it is
in) and is not ready (``NotReady``): its supervisor tries again, backing off.

**While it runs** (``ModuleWatch``): every change of the module's state is published (``ModuleState``:
the state, the one before). Out of Execute the station is not usable: its agent quotes Unavailable and
proposes nothing. A **fault** is ``ModuleFault``: Aborting or Aborted, Stopping or Stopped without an
order of the agent's, or the module out of reach (its OPC UA server gone: the state ``Unreachable``).
Units that booked the station plan again. The agent does **not** clear an abort by itself: a person
orders ``recover`` (``control/<name>``, journaled with who and why), and the agent brings the module to
Execute again. A module brought back to Execute by someone else (the HMI) is usable again at once.

What reads and commands the module is the agent's executor (``ModulePort``): over OPC UA with modlink,
through the AAS server and the DMP, or simulated (``SimulatedModule``).
"""
from __future__ import annotations

import asyncio
from typing import AsyncIterator, Protocol

from ..agent import Cyclic, NotReady

# PackML module states, as the modules number them (modlink.codes.ModuleState); 0: not reachable.
UNREACHABLE, CLEARING, STOPPED, STARTING, IDLE, EXECUTE, STOPPING, ABORTING, ABORTED, RESETTING = 0, 1, 2, 3, 4, 6, 7, 8, 9, 15
NAMES = {UNREACHABLE: "Unreachable", CLEARING: "Clearing", STOPPED: "Stopped", STARTING: "Starting", IDLE: "Idle",
         EXECUTE: "Execute", STOPPING: "Stopping", ABORTING: "Aborting", ABORTED: "Aborted", RESETTING: "Resetting"}
FAULTS = frozenset({UNREACHABLE, STOPPING, STOPPED, ABORTING, ABORTED})
MODULE_STATE, MODULE_FAULT = "ModuleState", "ModuleFault"
RECOVER = "recover"                                          # a person's order: bring it to Execute again


def name(state: int | None) -> str:
    return NAMES.get(state if state is not None else UNREACHABLE, str(state))


class ModuleError(RuntimeError):
    """The module did not reach Execute: why, and the state it is in."""

    def __init__(self, why: str, state: int | None = None):
        super().__init__(why)
        self.state = state


class ModulePort(Protocol):
    """What an executor gives its agent of the module."""

    async def bring_up(self, session: str, timeout: float) -> int:      # pragma: no cover (an interface)
        """Bring the module to Execute; its state then (EXECUTE), or ModuleError."""

    def watch(self) -> AsyncIterator[tuple[int, str]]:                  # pragma: no cover (an interface)
        """Its state now, then each change, with what is known of why (UNREACHABLE: out of reach)."""


class SimulatedModule:
    """A module with no hardware: a PackML state that commands move (``seconds`` per transition), and
    ``fault`` to make one (tests, a demo). ``start_fails``: that many bring-ups fail first."""

    def __init__(self, state: int = STOPPED, seconds: float = 0.2, start_fails: int = 0, reachable: bool = True):
        self.state, self.seconds, self.start_fails, self.reachable = state, seconds, start_fails, reachable
        self.occupied_by: str | None = None
        self._watchers: list[asyncio.Queue] = []

    def _set(self, state: int, why: str = "") -> None:
        if state != self.state:
            self.state = state
            for queue in self._watchers:
                queue.put_nowait((state, why))

    def fault(self, state: int = ABORTED, why: str = "a fault (simulated)") -> None:
        """The module leaves Execute by itself: Aborted, Stopped, or Unreachable (its server gone)."""
        self.reachable = state != UNREACHABLE
        self._set(state, why)

    def back(self) -> None:
        """Reachable again (as it was before it went away)."""
        self.reachable = True
        self._set(STOPPED, "reachable again")

    async def bring_up(self, session: str, timeout: float) -> int:
        from ..clock import current
        clock = current()
        if not self.reachable:
            raise ModuleError("the module is not reachable", UNREACHABLE)
        if self.occupied_by not in (None, session):
            raise ModuleError(f"occupied by {self.occupied_by}", self.state)
        self.occupied_by = session
        try:
            if self.start_fails > 0:
                self.start_fails -= 1
                await clock.sleep(self.seconds)
                self._set(ABORTED, "did not start (simulated)")
                raise ModuleError("Start ended in Aborted (simulated)", ABORTED)
            for _ in range(4):
                if self.state == EXECUTE:
                    return EXECUTE
                step = {ABORTED: (CLEARING, STOPPED), STOPPED: (RESETTING, IDLE), IDLE: (STARTING, EXECUTE)}.get(self.state)
                if step is None:
                    raise ModuleError(f"the module is {name(self.state)}", self.state)
                for state in step:
                    await clock.sleep(self.seconds)
                    self._set(state)
            raise ModuleError("the module did not reach Execute", self.state)
        finally:
            self.occupied_by = None

    async def watch(self) -> AsyncIterator[tuple[int, str]]:
        queue: asyncio.Queue = asyncio.Queue()
        self._watchers.append(queue)
        try:
            yield (self.state if self.reachable else UNREACHABLE), ""
            while True:
                yield await queue.get()
        finally:
            self._watchers.remove(queue)


class Moduled:
    """A resource agent with a module (see the module's description). ``module_port()``: what reads and
    commands it (None: no module, always usable). ``module_state``: its state as last seen."""

    start_seconds: float = 60.0
    module_state: int | None = None
    _bringing_up = False

    def module_port(self) -> ModulePort | None:                     # pragma: no cover (overridden)
        return None

    @property
    def module_ok(self) -> bool:
        """The module can run skills now (in Execute; no module: yes)."""
        return self.module_port() is None or self.module_state == EXECUTE

    async def start_module(self) -> None:
        """The start-up procedure's step: the module brought to Execute, or ModuleFault and NotReady."""
        port = self.module_port()
        if port is None:
            return
        try:
            await self._bring_up(port, "starting")
        except ModuleError as e:
            raise NotReady(f"its module did not reach Execute: {e}") from e

    async def _bring_up(self, port: ModulePort, when: str) -> None:
        self._bringing_up = True
        before = self.module_state
        try:
            state = await asyncio.wait_for(port.bring_up(f"{self.address}:{when}", self.start_seconds), self.start_seconds)
        except (ModuleError, asyncio.TimeoutError, OSError) as e:
            state = getattr(e, "state", None)
            why = str(e) or f"it did not reach Execute in {self.start_seconds:.0f} s"
            self.module_state = state
            self.trace("module", event="not in Execute", state=name(state), why=why, when=when)
            await self.events.publish(MODULE_FAULT, state=name(state), why=why, when=when)
            raise ModuleError(why, state) from e
        finally:
            self._bringing_up = False
        self.module_state = state
        self.trace("module", event="in Execute", when=when)
        await self.events.publish(MODULE_STATE, state=name(state), before=name(before) if before is not None else "",
                                  when=when)

    async def module_changed(self, state: int, why: str) -> None:
        """The module's state seen to change (``ModuleWatch``): published; a fault broadcast."""
        before, self.module_state = self.module_state, state
        if state == before:
            return
        self.trace("module", event="state", state=name(state), before=name(before), why=why or None)
        await self.events.publish(MODULE_STATE, state=name(state), before=name(before) if before is not None else "",
                                  why=why)
        if state in FAULTS and not self._bringing_up:
            await self.events.publish(MODULE_FAULT, state=name(state), before=name(before) if before is not None else "",
                                      why=why or f"the module left Execute: {name(state)}")
        if hasattr(self, "publish_state"):
            await self.publish_state()
        await self._announce(self.lifecycle)

    async def recover(self) -> str | None:
        """A person's order: the module brought to Execute again; None, or why not."""
        port = self.module_port()
        if port is None:
            return "it has no module"
        try:
            await self._bring_up(port, "recovering")
        except ModuleError as e:
            return f"its module did not reach Execute: {e}"
        if hasattr(self, "publish_state"):
            await self.publish_state()
        await self._announce(self.lifecycle)
        return None


class ModuleWatch(Cyclic):
    """The module's state, watched while the agent runs (``Moduled``); a lost watch is taken up again."""
    critical = False

    async def run(self) -> None:
        agent = self.agent
        port = agent.module_port()
        if port is None:
            self.kill()
            return
        try:
            async for state, why in port.watch():
                await agent.module_changed(state, why)
        except Exception as e:                           # noqa: BLE001 (out of reach: said, and watched again)
            await agent.module_changed(UNREACHABLE, f"{type(e).__name__}: {e}")
        await agent.clock.sleep(2.0)
