"""The agents in two processes, so their messages go over Zenoh: the manager in one (it listens), a
product agent or whoever orders in another (it connects), with the lab stack on this computer
(deploy/aas.py up: the AAS server with the example line published), the skills simulated. Orders over
HTTP as well. The example line's shuttles carry the vial between the modules (their transports are in
the history beside the steps).

    python -m pytest line-agents/tests/test_processes.py
"""
import json
import os
import socket
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

import pytest

pytest.importorskip("zenoh")

ROOT = Path(__file__).resolve().parents[2]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


AAS = os.environ.get("AAS_SERVER", "http://localhost:8081")
HANDLING = ("Receiving", "Transporting", "Releasing")          # what carries the vial, not a step of it


@pytest.fixture
def manager(tmp_path):
    try:
        urllib.request.urlopen(f"{AAS}/shells?limit=1", timeout=3).close()
    except OSError:
        pytest.skip(f"no AAS server at {AAS} (deploy/aas.py up, and the example line published)")
    endpoint, log, http = f"tcp/127.0.0.1:{free_port()}", tmp_path / "manager.log", free_port()
    with open(log, "w", encoding="utf-8") as out:          # a file: a pipe nobody reads would stop it
        process = subprocess.Popen([sys.executable, "-m", "aaspire_mas", "--aas", AAS, "--listen", endpoint,
                                    "--executor", "simulated", "--http", str(http), "--stay"], cwd=ROOT, stdout=out,
                                   stderr=subprocess.STDOUT,
                                   env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1]), "PYTHONUTF8": "1"})
    started, line = time.monotonic(), ""
    while time.monotonic() - started < 60:      # the manager says which agents run once they do
        line = next((l for l in log.read_text(encoding="utf-8").splitlines() if l.startswith("agents:")), "")
        if line or process.poll() is not None:
            break
        time.sleep(0.5)
    try:
        yield endpoint, line or log.read_text(encoding="utf-8"), http
    finally:
        process.terminate()
        process.wait(10)


# The scripts of the other process: they connect to the manager's process and wait until its order
# agent is seen alive.
CONNECT = """
import asyncio, json, sys
sys.path.insert(0, sys.argv[1])
from aaspire_mas import Agent, OneShot, Runtime, run
from aaspire_mas.transport.zenoh import ZenohTransport

async def connected(runtime):
    for _ in range(50):
        if await runtime.transport.alive("orders"):
            return
        await asyncio.sleep(0.2)
    raise TimeoutError("the manager's process is not reached")
"""

ORDER = CONNECT + """
from aaspire_mas.line.aas import AasServer
from aaspire_mas.line.product import ProductAgent

aas, endpoint = sys.argv[2], sys.argv[3]
server = AasServer(aas)
shells = server.shells()
modules = [s["idShort"] for s in shells if (s.get("assetInformation", {}).get("assetType") or "").endswith("Resource/Module")]
product = server.environment(next(s for s in shells if s["idShort"] == "Vial2mLAAS"))

async def order():
    async with Runtime(ZenohTransport(connect=[endpoint])) as runtime:
        await connected(runtime)
        agent = ProductAgent("remote-order", product, lambda: [m.lower() for m in modules])
        await agent.start()
        await asyncio.wait_for(agent.finished.wait(), 120)
        await agent.stop()
        return [[d.step, d.resource, d.outcome] for d in agent.history]

if __name__ == "__main__":
    print("HISTORY " + json.dumps(run(order())))
"""


# The line has two filling modules (since 23 Nov 2026): either may win the Filling step.
FILLING = {"FillingModuleAAS", "Filling2ModuleAAS"}


def test_a_product_agent_in_another_process_orders_over_zenoh(manager, tmp_path):
    """The product agent in a process of its own: no message is handed over inside one process."""
    endpoint, started, _ = manager
    assert "fillingmoduleaas" in started, started
    script = tmp_path / "order.py"
    script.write_text(ORDER, encoding="utf-8")
    done = subprocess.run([sys.executable, str(script), str(Path(__file__).resolve().parents[1]), AAS, endpoint], cwd=ROOT,
                          capture_output=True, text=True, timeout=180, env={**os.environ, "PYTHONUTF8": "1"})
    found = next((l for l in done.stdout.splitlines() if l.startswith("HISTORY ")), None)
    assert found, done.stdout[-2000:] + done.stderr[-2000:]
    history = json.loads(found[len("HISTORY "):])
    steps = [h for h in history if h[0] not in HANDLING]
    assert [h[0] for h in steps] == ["Filling", "Stoppering", "Capping", "Inspection"], history
    assert all(h[2] == "done" for h in steps) and [h[1] for h in steps][1:] == [
        "StopperingModuleAAS", "CappingModuleAAS", "InspectionModuleAAS"], history
    assert steps[0][1] in FILLING, history
    carried = [h for h in history if h[0] in HANDLING]
    assert carried and all(h[2] == "done" for h in carried) and len({h[1] for h in carried}) == 1, history


CUSTOMER = CONNECT + """
from aaspire_mas.line.orders import order_message

endpoint = sys.argv[2]
received = []

class Order(OneShot):
    async def run(self):
        await self.send(order_message(self.agent.address, "orders", "Vial2mLAAS", 2))
        while len(received) < 3:                     # the confirmation, then one report per vial
            m = await self.receive(timeout=120)
            if m is None:
                return
            received.append([m.type, m.sender, [e["idShort"] for e in m.elements]])

async def order():
    async with Runtime(ZenohTransport(connect=[endpoint])) as runtime:
        await connected(runtime)
        agent = Agent("customer")
        await agent.start()
        behaviour = Order()
        agent.add_behaviour(behaviour)
        await behaviour.join()
        await agent.stop()
        return received

if __name__ == "__main__":
    print("RECEIVED " + json.dumps(run(order())))
"""


def test_an_order_from_another_process_gets_a_product_agent_per_vial(manager, tmp_path):
    endpoint, started, _ = manager
    assert "orders to orders" in started, started
    script = tmp_path / "customer.py"
    script.write_text(CUSTOMER, encoding="utf-8")
    done = subprocess.run([sys.executable, str(script), str(Path(__file__).resolve().parents[1]), endpoint], cwd=ROOT,
                          capture_output=True, text=True, timeout=240, env={**os.environ, "PYTHONUTF8": "1"})
    found = next((l for l in done.stdout.splitlines() if l.startswith("RECEIVED ")), None)
    assert found, done.stdout[-2000:] + done.stderr[-2000:]
    received = json.loads(found[len("RECEIVED "):])
    assert received[0][0] == "orderConfirm" and received[0][2] == ["Agents"]
    assert sorted(m[0] for m in received[1:]) == ["informConfirm", "informConfirm"], received
    assert all(m[1].startswith("vial2mlaas-") for m in received[1:])


def test_an_order_over_http(manager):
    _, _, http = manager
    request = urllib.request.Request(f"http://localhost:{http}/orders", json.dumps({"product": "Vial2mLAAS"}).encode(),
                                     method="POST", headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=10) as answer:
        assert answer.status == 201
        agents = json.loads(answer.read())["agents"]
    assert len(agents) == 1
    ended = time.monotonic() + 120
    while time.monotonic() < ended:
        with urllib.request.urlopen(f"http://localhost:{http}/orders", timeout=10) as answer:
            mine = next(o for o in json.loads(answer.read()) if o["agent"] == agents[0])
        if mine["finished"]:
            break
        time.sleep(1)
    assert mine["done"], mine
    resources = [s["resource"] for s in mine["steps"] if s["step"] not in HANDLING]
    assert resources[0] in FILLING and resources[1:] == ["StopperingModuleAAS", "CappingModuleAAS", "InspectionModuleAAS"]
    assert {s["resource"] for s in mine["steps"] if s["step"] in HANDLING} <= {
        "PlanarShuttle1AAS", "PlanarShuttle2AAS", "PlanarShuttle3AAS"}
    request = urllib.request.Request(f"http://localhost:{http}/orders", json.dumps({"product": "NoSuchProduct"}).encode(),
                                     method="POST", headers={"Content-Type": "application/json"})
    with pytest.raises(urllib.error.HTTPError) as refused:
        urllib.request.urlopen(request, timeout=10)
    assert refused.value.code == 404
