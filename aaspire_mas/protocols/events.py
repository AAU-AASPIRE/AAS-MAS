"""Line events (mas-framework.md, 5.9): what changed, published for whoever it concerns.

An event is published under ``events/<kind>/<source>`` with its source's sequence number (per run of
the source), its time and HLC timestamp, and what it is about; the last ``HISTORY`` of each source and
kind are kept, so an agent that starts later learns what happened before it. A subscriber sees each
event once and **the newest wins**: an event older than one already seen from the same source and run
is passed over (events can come out of order after a recovery).

| Kind | From | Says |
| --- | --- | --- |
| ``Up`` / ``Down`` | supervisor (liveliness, the agent's interface) | an agent came, or went without stopping |
| ``Reconfigured`` | resource agent | a skill was created or changed: quotes change |
| ``Relocated`` | resource agent | it was put somewhere else on the table (its station): travel changes |
| ``ModuleState`` | resource agent | its module's PackML state changed (``aaspire_mas.protocols.modules``) |
| ``ModuleFault`` | resource agent | its module did not reach Execute at start-up, or left it (Aborted, Stopped, out of reach) |
| ``StepFailed`` | resource agent | a step failed (the error) |
| ``Late`` | product agent | its unit is behind its plan |
| ``PlanChanged``, ``Released`` | product agent | conflict sets change; the unit left the line |
| ``Suspected`` | product agent | a resource did not answer in time (nobody re-plans until it is confirmed) |
| ``Admitted``, ``BatchDone`` | batch agent | a unit admitted; the batch's last unit released |
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json

UP, DOWN, RECONFIGURED, STEP_FAILED, LATE = "Up", "Down", "Reconfigured", "StepFailed", "Late"
PLAN_CHANGED, RELEASED, SUSPECTED, ADMITTED, BATCH_DONE = "PlanChanged", "Released", "Suspected", "Admitted", "BatchDone"
RELOCATED = "Relocated"
HISTORY = 32


@dataclass
class Event:
    kind: str
    source: str
    run: str
    seq: int
    time: float
    hlc: str = ""
    data: dict = field(default_factory=dict)


class Events:
    """An agent's events: what it publishes, and the streams it subscribes to."""

    def __init__(self, agent):
        self.agent, self.seq = agent, 0

    async def publish(self, kind: str, **data) -> Event:
        agent = self.agent
        self.seq += 1
        event = Event(kind, agent.address, agent._chain.run, self.seq, agent.clock.now(), agent.runtime.transport.timestamp(), data)
        key = f"events/{kind}/{agent.address}"
        agent.publishes(key)
        await agent.runtime.transport.publish(key, json.dumps(event.__dict__).encode(), history=HISTORY)
        agent.trace("event", event=kind, event_seq=self.seq, **{k: v for k, v in data.items() if isinstance(v, (str, int, float, bool))})
        return event

    async def subscribe(self, *kinds: str, history: bool = True) -> "Stream":
        """The events of ``kinds`` (none: all), those kept from before first (``history``)."""
        subscriptions = [await self.agent.subscribe(f"events/{kind}/*" if kind else "events/**", history)
                         for kind in (kinds or ("",))]
        return Stream(subscriptions)


class Stream:
    """Events as they come, each once, newest wins per source and run."""

    def __init__(self, subscriptions):
        import asyncio
        self._subscriptions, self._seen = subscriptions, {}
        self._queue: asyncio.Queue = asyncio.Queue()
        self._tasks = [asyncio.get_running_loop().create_task(self._pump(s)) for s in subscriptions]

    async def _pump(self, subscription) -> None:
        async for sample in subscription:
            try:
                event = Event(**json.loads(sample.payload))
            except (ValueError, TypeError):
                continue
            key = (event.kind, event.source, event.run)
            if event.seq <= self._seen.get(key, 0):
                continue                                     # seen, or older than one seen
            self._seen[key] = event.seq
            self._queue.put_nowait(event)

    async def get(self, timeout: float | None = None) -> Event | None:
        import asyncio
        try:
            return await asyncio.wait_for(self._queue.get(), timeout)
        except asyncio.TimeoutError:
            return None

    def __aiter__(self):
        return self

    async def __anext__(self) -> Event:
        return await self._queue.get()

    async def close(self) -> None:
        for task in self._tasks:
            task.cancel()
        for subscription in self._subscriptions:
            await subscription.close()
