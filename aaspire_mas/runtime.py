"""The runtime agents run in: a transport, a clock, a tracer and the line's policy, shared by the agents
of one process.

    async with Runtime(InProcessTransport(), tracer=MemoryTracer()) as runtime:
        agent = MyAgent("resource-1")          # finds the runtime it is made in
        await agent.start()

Its clock is the event loop's (``aaspire_mas.clock.current``) unless one is given. Leaving it stops its
agents and closes the transport.
"""
from __future__ import annotations

from contextvars import ContextVar
from typing import TYPE_CHECKING

from . import clock as clocks
from .policy import Policy
from .trace import Tracer
from .transport import Transport

if TYPE_CHECKING:
    from .agent import Agent

_current: ContextVar["Runtime"] = ContextVar("aaspire_mas_runtime")


class Runtime:
    def __init__(self, transport: Transport | None = None, clock: clocks.Clock | None = None,
                 tracer: Tracer | None = None, policy: Policy | None = None):
        if transport is None:
            from .transport.inprocess import InProcessTransport
            transport = InProcessTransport()
        self.transport, self._clock, self.tracer = transport, clock, tracer or Tracer()
        self.policy = policy or Policy()
        self.agents: dict[str, "Agent"] = {}          # the running agents, by name
        self._token = None

    @property
    def clock(self) -> clocks.Clock:
        return self._clock or clocks.current()

    async def __aenter__(self) -> "Runtime":
        await self.transport.open()
        self._token = _current.set(self)
        if hasattr(self.tracer, "attach"):                  # a tracer that publishes (the journal's)
            await self.tracer.attach(self)
        return self

    async def __aexit__(self, *exc) -> None:
        try:
            # The recorder (``last``) stops after the others, once their last entries are in the journal.
            for agent in [a for a in self.agents.values() if not getattr(a, "last", False)]:
                await agent.stop()
            if hasattr(self.tracer, "detach"):
                await self.tracer.detach()
            for agent in list(self.agents.values()):
                await agent.stop()
            await self.transport.close()
        finally:
            _current.reset(self._token)


def current() -> Runtime:
    """The runtime this code runs in (LookupError: none)."""
    return _current.get()
