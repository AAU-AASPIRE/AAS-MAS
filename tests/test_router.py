"""Through the line's Zenoh router (deploy's lab-zenohd on this computer, :7447): two processes'
sessions as its clients; an agent whose process dies without stopping is announced Down by the line's
supervisor, and the router's storage still holds its interface (what it was, when it went)."""
import asyncio
import json
import socket
import uuid

import pytest

pytest.importorskip("zenoh")

from aaspire_mas import Agent, Runtime, run                                  # noqa: E402
from aaspire_mas.protocols.events import DOWN, Events                         # noqa: E402
from aaspire_mas.supervisor import Supervisor                                 # noqa: E402
from aaspire_mas.trace import MemoryTracer                                    # noqa: E402

ROUTER = "tcp/127.0.0.1:7447"


def router_running() -> bool:
    try:
        socket.create_connection(("127.0.0.1", 7447), timeout=1).close()
        return True
    except OSError:
        return False


@pytest.mark.skipif(not router_running(), reason="the lab stack's Zenoh router on :7447 (deploy/aas.py up)")
def test_an_agent_whose_process_died_is_down_and_its_interface_kept_by_the_router():
    from aaspire_mas.transport.zenoh import ZenohTransport
    line = f"test{uuid.uuid4().hex[:8]}"

    async def main():
        async with Runtime(ZenohTransport(line, connect=[ROUTER], mode="client"), tracer=MemoryTracer()) as watching:
            supervisor = Supervisor("line-supervisor", watch_line=True, runtime=watching)
            await supervisor.start()
            downs = await Events(supervisor).subscribe(DOWN)
            dying = ZenohTransport(line, connect=[ROUTER], mode="client")       # the other process
            await dying.open()
            worker = Agent("worker", runtime=Runtime(dying))
            await worker.start()
            await asyncio.sleep(1.0)
            ready = await watching.transport.alive_names()
            await dying.close()                                                  # it dies: nothing said
            down = await downs.get(20)
            stored = await watching.transport.latest("agent/worker/interface")
            return ready, down, stored
    ready, down, stored = run(main())
    assert "worker" in ready and down.data == {"agent": "worker", "state": "ready"}
    assert json.loads(stored[0].payload)["state"] == "ready" and stored[0].timestamp     # kept, though its process is gone
