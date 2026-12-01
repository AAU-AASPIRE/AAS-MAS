"""A module moved on the table (plan-planar-test.md, section 3): its base changed in its AAS (as the
Configurator saves it) reaches its resource agent at the manager's next sync: the agent's station,
interface and quotes say where it is now, and Relocated tells the units. A change that comes while the
agent is busy is applied at a later sync, not lost."""
import asyncio
import copy
import json
from pathlib import Path
import sys

import pytest

pytest.importorskip("aas_model")

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(ROOT / "aseptic-line" / "cell" / "examples")]

import example_line                                                         # noqa: E402
from modgen.spec import Location                                             # noqa: E402
from modreg.frames import place                                              # noqa: E402

from aaspire_mas import Runtime, SimClock, run                                # noqa: E402
from aaspire_mas.line.aas import station                                     # noqa: E402
from aaspire_mas.line.manager import Manager                                 # noqa: E402
from aaspire_mas.protocols.events import RELOCATED                           # noqa: E402
from aaspire_mas.supervisor import Supervisor                                # noqa: E402
from aaspire_mas.trace import MemoryTracer                                   # noqa: E402


class Server:
    """The AAS server as the manager reads it: shells and environments, here a dict that a test changes."""
    url = "http://aas.invalid"

    def __init__(self, envs: dict[str, dict]):
        self.envs = {env["assetAdministrationShells"][0]["id"]: env for env in envs.values()}

    def shells(self) -> list[dict]:
        return [env["assetAdministrationShells"][0] for env in self.envs.values()]

    def environment(self, shell) -> dict:
        return self.envs[shell["id"] if isinstance(shell, dict) else shell]

    def put(self, env: dict) -> None:
        self.envs[env["assetAdministrationShells"][0]["id"]] = env


@pytest.fixture(scope="module")
def resources():
    found, _ = example_line.build()
    table = example_line.table()                               # the root of the coordinates: on the server too
    return {**found, table["assetAdministrationShells"][0]["idShort"]: table}


def test_a_module_moved_in_its_aas_is_relocated_at_the_next_sync(resources):
    filling = next(name for name in resources if name.startswith("FillingModule"))
    moved = place(copy.deepcopy(resources[filling]), "ModuleBase", example_line.table_base(),
                  Location(x=720.0, y=360.0, rz=90.0))

    async def main():
        async with Runtime(tracer=MemoryTracer()) as runtime:
            supervisor = Supervisor()
            await supervisor.start()
            manager = Manager("http://aas.invalid", executor="simulated", reconfigure=False, supervisor=supervisor)
            manager.server = server = Server(resources)
            await manager.sync()
            agent = manager.agents[resources[filling]["assetAdministrationShells"][0]["id"]]
            before = agent.station
            events = await supervisor.events.subscribe(RELOCATED)
            agent.busy = True                                  # a step running: the AAS is not taken now
            server.put(moved)
            changed = await manager.sync()
            during = agent.module is moved
            agent.busy = False
            again = await manager.sync()                       # applied now
            event = await events.get(1.0)
            interface = json.loads((await runtime.transport.latest(f"agent/{agent.address}/interface"))[0].payload)
            await events.close()
            await supervisor.stop()
            return before, agent, changed, during, again, event, interface
    before, agent, changed, during, again, event, interface = run(main(), SimClock())
    expected = station([*(r for n, r in resources.items() if n != filling), moved], agent.name)
    assert before != expected and agent.station == expected
    assert f"{agent.address} at {expected}" in changed         # relocated at once, busy or not
    assert not during and agent.module is moved and any(line.startswith("updated") for line in again)
    assert event is not None and event.source == agent.address
    assert interface["station"] == list(expected)
