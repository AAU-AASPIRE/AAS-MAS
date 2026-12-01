"""The agent manager: a resource agent for every module the AAS server holds, the order agent, and a
batch agent for every order (which admits a product agent per unit). Every agent it starts is a child of
the process's supervisor: a resource agent is restarted while its module's AAS is there and ended when
it is deleted; the order agent is restarted; a batch agent ends with its batch.

The AAS server is where a module becomes known: the registration service publishes its AAS there
when the module is registered (by hand, or found by discovery: ``modreg serve --discover``). The
manager reads the server's shells every ``every`` seconds; for a module's AAS that is new it starts a
resource agent (``<idShort in lower case>``), for one that is gone it stops it, and for one
whose AAS changed (a skill built, a value changed) it gives the agent the new AAS. With ``mqtt`` (the
broker the AAS server publishes its events to) it reads the server as soon as a shell or submodel is
created, changed or deleted, and every ``every`` seconds anyway. It also answers who the resource
agents are, so a product agent knows whom to call.

Orders come to the order agent (``orders``, aaspire_mas.line.orders) as messages, or over HTTP with
``http`` (a port: ``POST /orders``, ``GET /orders``); the manager starts a batch agent for each order,
which admits its units (``<product idShort>-<n>``, ``n`` counting up from 1 while the manager runs) up
to the line's shuttles (or all at once on a line without them). The agents run in the runtime the
manager is made in (its transport: in-process, or Zenoh to reach other processes). With
``reconfigure``, the resource agents plan a skill their module lacks (modplan) and create it online.

    async with Runtime(ZenohTransport(listen=["tcp/0.0.0.0:7447"])):
        manager = Manager("http://localhost:8081", executor="opcua")
        await manager.start()                    # watches until stopped
    names = await manager.place("Vial2mLAAS", 3)
    await manager.batches[-1].done.wait(); manager.orders[0].history
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os

from aaspire_mas.runtime import Runtime
from aaspire_mas.supervisor import PERMANENT, TEMPORARY, Child, Supervisor

from .aas import SYSTEM_TYPE, AasServer, is_module, station
from .batch import BatchAgent
from .execute import DmpExecutor, OpcUaExecutor, SimulatedExecutor, simulated_reconfigure
from .orders import OrderAgent
from .product import ProductAgent
from .resource import ResourceAgent, plan_skill

ORDERS = "orders"                     # the order agent's name


def executor_kind(kind: str, server: str | None = None):
    """How the resource agents run their skills: ``opcua`` (modlink), ``dmp`` (through the AAS server
    ``server`` and the DMP), or ``simulated``."""
    if kind == "opcua":
        return lambda env: OpcUaExecutor(env)
    if kind == "dmp":
        return lambda env: DmpExecutor(env, server)
    if kind == "simulated":
        return lambda env: SimulatedExecutor()
    raise ValueError(f"no executor {kind!r}: opcua, dmp or simulated")


def digest(env: dict) -> str:
    return hashlib.sha256(json.dumps(env, sort_keys=True).encode()).hexdigest()


class Manager:
    def __init__(self, server: str, executor: str = "opcua", every: float = 5.0, reconfigure: bool = True,
                 mqtt: str | None = None, http: int | None = None, runtime: Runtime | None = None,
                 supervisor: Supervisor | None = None):
        self.server, self.runtime, self.supervisor = AasServer(server), runtime, supervisor
        self.executor_for = executor_kind(executor, server)
        self.simulated = executor == "simulated"          # then a reconfiguration is simulated too
        self.every, self.reconfigure, self.mqtt, self.http = every, reconfigure, mqtt, http
        self._poke: asyncio.Event | None = None
        self._events = None
        self._web = None
        self.agents: dict[str, ResourceAgent] = {}       # by the module's AAS id
        self.seen: dict[str, str] = {}                    # by AAS id: the digest of the AAS last read
        self.orders: list[ProductAgent] = []              # every product agent, in the order admitted
        self.batches: list[BatchAgent] = []
        self._counted = 0                                 # units ordered while the manager runs
        self.taker: OrderAgent | None = None
        self._task: asyncio.Task | None = None

    @staticmethod
    def address(name: str) -> str:
        return name.lower()

    def resources(self) -> list[str]:
        """The resource agents' names (a product agent's directory)."""
        return [a.address for a in self.agents.values()]

    async def start(self) -> None:
        if self.runtime is None:
            from aaspire_mas.runtime import current
            self.runtime = current()
        if self.supervisor is None:
            self.supervisor = Supervisor(runtime=self.runtime)
        if not self.supervisor.running:
            await self.supervisor.start()
        self._poke = asyncio.Event()
        await self.sync()
        self.taker = await self.supervisor.supervise(Child(self.address(ORDERS), lambda previous: OrderAgent(
            self.address(ORDERS), self.place, runtime=self.runtime)))
        if self.mqtt:
            self._events = self._listen(self.mqtt, asyncio.get_running_loop())
        if self.http:
            self._web = await self._serve(self.http)
        self._task = asyncio.get_running_loop().create_task(self._watch())

    async def _serve(self, port: int):
        """Orders over HTTP: POST /orders {"product", "quantity"} starts the product agents; GET /orders
        is every product agent's steps so far."""
        from aiohttp import web

        async def post(request):
            try:
                body = await request.json()
                agents = await self.place(str(body["product"]), int(body.get("quantity", 1)))
            except KeyError as e:
                return web.json_response({"error": str(e).strip("'\"")}, status=404 if "holds no" in str(e) else 400)
            except (ValueError, TypeError) as e:
                return web.json_response({"error": str(e)}, status=400)
            return web.json_response({"agents": agents}, status=201)

        async def get(request):
            return web.json_response([{"agent": a.address, "unit": a.unit, "product": a.name, "finished": a.finished.is_set(),
                                       "done": a.done, "steps": [{"step": d.step, "outcome": d.outcome, "resource": d.resource,
                                                                  "skill": d.skill, "seconds": round(d.seconds, 2),
                                                                  "detail": d.detail, "results": d.results}
                                                                 for d in a.history]} for a in self.orders])

        app = web.Application()
        app.add_routes([web.post("/orders", post), web.get("/orders", get)])
        runner = web.AppRunner(app)
        await runner.setup()
        await web.TCPSite(runner, "0.0.0.0", port).start()
        return runner

    def _listen(self, broker: str, loop):
        """The AAS server's events over MQTT (BaSyx: aas-repository/<repo>/shells/created, updated,
        deleted; the submodels' likewise): each pokes the manager to read the server again."""
        import paho.mqtt.client as mqtt
        host, _, port = broker.partition(":")
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"aaspire-mas-{os.getpid()}")
        client.on_connect = lambda c, *a: c.subscribe([("aas-repository/+/shells/+", 0), ("sm-repository/+/submodels/+", 0),
                                                       ("aas-repository/+/shells/+/submodels/+", 0)])
        client.on_message = lambda c, u, message: loop.call_soon_threadsafe(self._poke.set)
        client.connect(host, int(port or 1883))
        client.loop_start()
        return client

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
        if self._events is not None:
            self._events.loop_stop()
            self._events.disconnect()
        if self._web is not None:
            await self._web.cleanup()
        for name, child in list(self.supervisor.children.items()):
            if child.agent is not None and getattr(child.agent, "last", False):
                continue                                  # the recorder: the runtime stops it, after the flush
            await self.supervisor.end(name, "the manager stopped")
        self.agents.clear()

    async def _watch(self) -> None:
        """Read the server again when it says something changed (a short pause, so that the shell's
        submodels are there too), and every ``every`` seconds anyway."""
        while True:
            try:
                await asyncio.wait_for(self._poke.wait(), self.every)
                await asyncio.sleep(1.0)
            except asyncio.TimeoutError:
                pass
            self._poke.clear()
            try:
                await self.sync()
            except OSError as e:                        # the AAS server is away for a moment
                print(f"agent manager: the AAS server did not answer: {e}", flush=True)

    async def sync(self) -> list[str]:
        """Start, update and stop resource agents to match the modules on the AAS server; what changed."""
        shells = await asyncio.to_thread(self.server.shells)
        changed = []
        present = set()
        placed = []                                       # the AASs that place the modules on the table
        for shell in shells:
            kind = shell.get("assetInformation", {}).get("assetType") or ""
            if kind.endswith(SYSTEM_TYPE):
                placed.append(await asyncio.to_thread(self.server.environment, shell))
            if not kind.endswith("Resource/Module"):
                continue
            present.add(shell["id"])
            env = await asyncio.to_thread(self.server.environment, shell)
            placed.append(env)
            if not is_module(env):
                continue
            found = digest(env)
            if self.seen.get(shell["id"]) == found:
                continue
            self.seen[shell["id"]] = found
            agent = self.agents.get(shell["id"])
            if agent is None:
                name = self.address(shell["idShort"])
                agent = await self.supervisor.supervise(Child(name, self._resource(name, env), restart=PERMANENT))
                if agent is None:
                    changed.append(f"not ready yet: {name}")
                    continue
                self.agents[shell["id"]] = agent
                changed.append(f"started {agent.address}")
            elif not agent.busy and not agent.reserved():   # not while a proposal waits on the old AAS
                await agent.update_module(env)
                changed.append(f"updated {agent.address}")
            else:
                self.seen.pop(shell["id"], None)          # not applied yet: tried again at the next sync
        for gone in set(self.agents) - present:
            agent = self.agents.pop(gone)
            self.seen.pop(gone, None)
            await self.supervisor.end(agent.address, "its AAS was deleted")
            changed.append(f"stopped {agent.address}")
        for shell_id, agent in list(self.agents.items()):  # a restarted agent replaces the one before
            child = self.supervisor.children.get(agent.address)
            if child is not None and child.agent is not None:
                self.agents[shell_id] = agent = child.agent
            if await agent.relocate(station(placed, agent.name)):   # where a shuttle hands it the product
                changed.append(f"{agent.address} at {agent.station}")
        for line in changed:
            print(f"agent manager: {line}", flush=True)
        return changed

    def _resource(self, name: str, env: dict):
        """How the supervisor makes (and remakes) the resource agent of a module."""
        def make(previous):
            agent = ResourceAgent(name, previous.module if previous is not None else env, self.executor_for,
                                  server=self.server.url if self.reconfigure else None,
                                  management_host=self._host(env), runtime=self.runtime,
                                  reconfigurer=simulated_reconfigure if self.simulated else None,
                                  planner=plan_skill if self.reconfigure else None)
            if previous is not None:                      # what it held: custody and bookings go on
                agent.custody, agent.bookings, agent.station = previous.custody, previous.bookings, previous.station
            return agent
        return make

    def shuttles(self) -> int:
        """The resource agents that carry units (they offer Transporting): the line's WIP limit."""
        return sum(any("/Transporting/" in k for k in a.keys) for a in self.agents.values())

    async def place(self, product: str, quantity: int = 1, report_to: tuple[str, str] | None = None) -> list[str]:
        """A batch of ``quantity`` units of ``product`` (its AAS's idShort or id), reporting to
        ``report_to`` (whoever ordered, the order's conversation): the names its product agents get."""
        if quantity < 1:
            raise ValueError("an order is of at least one product")
        shell = next((s for s in await asyncio.to_thread(self.server.shells) if product in (s["idShort"], s["id"])), None)
        if shell is None or is_module({"assetAdministrationShells": [shell]}):
            raise KeyError(f"the AAS server holds no product {product}")
        env = await asyncio.to_thread(self.server.environment, shell)
        first = self._counted + 1
        self._counted += quantity
        names = [self.address(f"{shell['idShort']}-{n}") for n in range(first, first + quantity)]
        name = self.address(f"batch-{shell['idShort']}-{first}")
        batch = await self.supervisor.supervise(Child(name, lambda previous: BatchAgent(
            name, env, quantity, self.supervisor, names, wip=self.shuttles() or quantity, report_to=report_to,
            runtime=self.runtime), restart=TEMPORARY))
        self.batches.append(batch)
        asyncio.get_running_loop().create_task(self._follow(batch))
        return names

    async def _follow(self, batch: BatchAgent) -> None:
        """The batch's units into ``orders`` as they are admitted; the batch ended when it is done."""
        seen = 0
        while not batch.done.is_set():
            await asyncio.sleep(0.05)
            self.orders += batch.units[seen:]
            seen = len(batch.units)
        self.orders += batch.units[seen:]
        await self.supervisor.end(batch.address, "its batch is done")

    @staticmethod
    def _host(env: dict) -> str | None:
        """Where FORTE's management port is: the host of the module's OPC UA endpoint."""
        from urllib.parse import urlsplit
        from modreg.plancheck import at, children
        for sm in env["submodels"]:
            if sm.get("idShort") == "AssetInterfacesDescription":
                for interface in children(sm):
                    base = at(interface, "EndpointMetadata", "base")
                    if base and base.get("value"):
                        return urlsplit(base["value"]).hostname
        return None
