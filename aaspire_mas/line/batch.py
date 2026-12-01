"""The batch agent (mas-framework.md, section 6): one per order (a batch: a product, a quantity). It
admits units and reports; it does not schedule them (that would be the central scheduler this design
avoids).

It admits a unit when fewer than ``wip`` of its units are on the line (by default the shuttles, each
unit's carrier for its whole cycle: the WIP limit); each admission is a decision (journaled). Each unit
is a product agent spawned through the supervisor (restarted if it crashes, ended when its unit is
released), named ``<product>-<n>``, its number ``n`` the unit's in the batch (for conditions on every
n-th product). It reports each unit's end to whoever ordered (the product agents do, in the order's
conversation) and publishes ``Admitted`` and, after the last unit, ``BatchDone``.

Its units are the line's product agents (``ProductAgent``, from the product's AAS), or whatever
``make_unit(n, name, previous)`` makes: an agent with a ``unit`` and a ``finished`` event.
"""
from __future__ import annotations

import asyncio
from typing import Callable

from aaspire_mas import Agent, OneShot
from aaspire_mas.agent import NOTHING
from aaspire_mas.protocols.events import ADMITTED, BATCH_DONE, Events
from aaspire_mas.supervisor import TRANSIENT, Child, Supervisor

from .product import ProductAgent


class BatchAgent(Agent):
    kind = "batch"

    def __init__(self, address: str, product: dict | str, quantity: int, supervisor: Supervisor, names: list[str],
                 wip: int = 1, report_to: tuple[str, str] | None = None,
                 product_options: dict | None = None,
                 make_unit: Callable[[int, str, Agent | None], Agent] | None = None, runtime=None):
        super().__init__(address, runtime)
        self.product, self.quantity, self.supervisor, self.names = product, quantity, supervisor, names
        self.wip, self.report_to, self.product_options = max(1, wip), report_to, product_options or {}
        self.make_unit = make_unit
        self.units: list[ProductAgent] = []
        self.done = asyncio.Event()
        self.events = Events(self)
        self.context.update(batch=address, product=product["assetAdministrationShells"][0]["idShort"]
                            if isinstance(product, dict) else str(product))

    def describe(self) -> dict:
        return {"quantity": self.quantity, "wip": self.wip, "admitted": len(self.units),
                "finished": sum(u.finished.is_set() for u in self.units)}

    async def setup(self) -> None:
        self.publishes(f"events/{ADMITTED}/{self.address}", f"events/{BATCH_DONE}/{self.address}")
        self.add_behaviour(Admit())

    def make(self, n: int, name: str) -> Callable[[Agent | None], Agent]:
        def make(previous: Agent | None) -> Agent:
            if self.make_unit is not None:
                agent = self.make_unit(n, name, previous)
            else:
                agent = ProductAgent(name, self.product, report_to=self.report_to, count=n, previous=previous,
                                     runtime=self.runtime, **self.product_options)
            agent.context.update(batch=self.address)
            return agent
        return make


class Admit(OneShot):
    matches = NOTHING

    async def run(self) -> None:
        batch: BatchAgent = self.agent
        running: set[asyncio.Task] = set()
        for n, name in enumerate(batch.names, 1):
            while len(running) >= batch.wip:                         # a shuttle frees: the next unit
                finished, running = await asyncio.wait(running, return_when=asyncio.FIRST_COMPLETED)
            batch.decide("admission", name, alternatives=[name, "wait"],
                         criteria=f"fewer than {batch.wip} of the batch's units on the line", number=n,
                         on_line=len(running))
            agent = await batch.supervisor.supervise(Child(name, batch.make(n, name), restart=TRANSIENT))
            if agent is None:
                continue
            batch.units.append(agent)
            await batch.events.publish(ADMITTED, unit=agent.unit, agent=name, number=n)
            running.add(asyncio.ensure_future(self._until_released(agent, name)))
        if running:
            await asyncio.wait(running)
        await batch.events.publish(BATCH_DONE, units=len(batch.units),
                                   complete=sum(bool(getattr(u, "complete", False)) for u in batch.units))
        batch.done.set()

    async def _until_released(self, agent: ProductAgent, name: str) -> None:
        batch: BatchAgent = self.agent
        while True:                                                 # a restart replaces the agent
            current = batch.supervisor.children.get(name)
            agent = current.agent if current and current.agent else agent
            try:
                await asyncio.wait_for(agent.finished.wait(), 1.0)
                break
            except asyncio.TimeoutError:
                continue
        await batch.supervisor.end(name, "its unit released")
