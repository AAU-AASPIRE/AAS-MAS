"""The agents with a module that runs: the filling module on FORTE with its simulator (pc target), its
resource agent running Dispensing over OPC UA (modlink) for a vial order, and creating BottomUpFilling
online in the running program for a syringe filled bottom-up before it runs it; the other modules'
agents simulate their skills.

    python -m pytest line-agents/tests/test_agents_live.py --module-forte-exe <a FORTE with every module>
"""
import asyncio
import copy
from pathlib import Path
import sys
import tempfile

import pytest

pytest.importorskip("aas_model")

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(ROOT / "aseptic-line" / "cell" / "examples"), str(ROOT / "aseptic-line" / "cell" / "eval"), str(ROOT / "aaspire-tools" / "tests")]

import example_line                                                         # noqa: E402
from aaspire_mas import Runtime, run                                         # noqa: E402
from aaspire_mas.line.aas import is_module                                         # noqa: E402
from aaspire_mas.line.execute import OpcUaExecutor, SimulatedExecutor, rebuild     # noqa: E402
from aaspire_mas.line.product import ProductAgent                                  # noqa: E402
from aaspire_mas.line.resource import ResourceAgent                                # noqa: E402
from modreg.plancheck import at, children                                    # noqa: E402


@pytest.fixture
def filling(request):
    """FORTE with the filling module and its simulator; the filling module's AAS (pc target) with its
    OPC UA endpoint where that FORTE serves it."""
    exe = request.config.getoption("--module-forte-exe")
    if not exe:
        pytest.skip("Pass --module-forte-exe to run the agents against FORTE")
    import scenarios
    bench = scenarios.Bench(Path(exe).resolve(strict=True), Path(tempfile.mkdtemp(prefix="agents-")))
    try:
        bench.start(bench.boot())
        module, components = scenarios.delivered()
        module = copy.deepcopy(module)
        for interface in children(next(s for s in module["submodels"] if s["idShort"] == "AssetInterfacesDescription")):
            base = at(interface, "EndpointMetadata", "base")
            if base is not None:
                base["value"] = f"opc.tcp://127.0.0.1:{bench.ua_port}"
        yield module, components, bench
    finally:
        bench.close()


async def order(module: dict, components: list[dict], product: dict, reconfigurer=None):
    """The product's steps: the filling module's agent on FORTE, the others simulated."""
    resources, _ = example_line.build()
    modules = {k: v for k, v in resources.items() if is_module(v) and k != "FillingModuleAAS"}
    async with Runtime():                     # in this process, on the wall clock (FORTE runs in it)
        agents = [ResourceAgent("fillingmoduleaas", module, lambda env: OpcUaExecutor(env, components),
                                reconfigurer=reconfigurer)]
        agents += [ResourceAgent(name.lower(), env, lambda env: SimulatedExecutor(0.05)) for name, env in modules.items()]
        for agent in agents:
            await agent.start()
        ordered = ProductAgent("order1", product, lambda: [a.address for a in agents])
        await ordered.start()
        await asyncio.wait_for(ordered.finished.wait(), 240)
        for agent in [ordered, *agents]:
            await agent.stop()
        return ordered.history, agents[0]


def test_the_filling_modules_agent_runs_its_skill_on_the_module(filling):
    module, components, _ = filling
    _, products = example_line.build()
    history, _ = run(order(module, components, products["Vial2mLAAS"]))
    assert [(d.step, d.resource, d.outcome) for d in history] == [
        ("Filling", "FillingModuleAAS", "done"), ("Stoppering", "StopperingModuleAAS", "done"),
        ("Capping", "CappingModuleAAS", "done"), ("Inspection", "InspectionModuleAAS", "done")], history
    assert float(history[0].results["Weight"]) == pytest.approx(2.0)          # the simulated scale's weight


def test_the_filling_modules_agent_creates_bottom_up_filling_for_a_syringe(filling):
    """The syringe asks for BottomUpFilling, which the filling module offers only after a
    reconfiguration (described, as the skill editor saves it). Its agent creates the skill in the
    running program (modsync over FORTE's management port), records it (the skill Built, with its
    interface), and runs it over OPC UA with the syringe's 1 mL."""
    from scenarios import with_written
    from modreg.offer import capabilities
    from test_bidding import bottom_up
    module, components, bench = filling
    module = capabilities(with_written(module, components), components)
    _, products = example_line.build()

    async def reconfigurer(agent):
        done, agent.module = await asyncio.to_thread(rebuild, agent.module, components, "127.0.0.1", bench.port)
        agent.executor = agent.executor_for(agent.module)
        return done

    history, agent = run(order(module, components, bottom_up(products["PrefilledSyringe1mLAAS"]), reconfigurer))
    assert [(d.step, d.skill, d.outcome, d.reconfigured) for d in history] == [
        ("Filling", "BottomUpFilling", "done", True), ("Stoppering", "Stoppering", "done", False),
        ("Inspection", "Inspection", "done", False)], [d.detail for d in history]
    assert float(history[0].results["Weight"]) == pytest.approx(2.0)          # the simulated scale's weight
    assert any(line.startswith("reconfigured for BottomUpFilling: create BottomUpFilling") for line in agent.log), agent.log
    skill = at(next(s for s in agent.module["submodels"] if s["idShort"] == "Skills"), "BottomUpFilling")
    assert at(skill, "Deployment")["value"] == "Built"


def test_the_filling_modules_agent_brings_its_module_to_execute_and_broadcasts_an_abort(filling):
    """Over OPC UA (modlink): the agent's start-up brings the module from wherever FORTE starts it to
    Execute; another session aborts it, and the agent publishes ModuleFault and quotes Unavailable; a
    person's recover order brings it back."""
    from modlink import Module
    from aaspire_mas.governance import order as give
    from aaspire_mas.protocols.modules import ABORTED, EXECUTE, MODULE_FAULT

    module, components, _ = filling

    async def main():
        async with Runtime() as runtime:
            agent = ResourceAgent("fillingmoduleaas", module, lambda env: OpcUaExecutor(env, components))
            events = await agent.events.subscribe(MODULE_FAULT)
            await agent.start()
            started = agent.module_state
            executor = agent.executor
            async with executor.resource.connect() as link:            # another session: an abort
                await link.wait_connected(10)
                other = Module(link, executor.resource.root, session="test", resource=executor.resource)
                await other.occupy()
                await other.command("Abort")
                await other.wait_state(ABORTED, timeout=30)
                await other.release(check=False)
            fault = await events.get(30)
            unavailable = not agent.module_ok
            recovered = await give(runtime.transport, "fillingmoduleaas", "recover", "test", "aborted by the test", seconds=120)
            await events.close()
            await agent.stop()
            return started, fault, unavailable, recovered, agent.module_state
    started, fault, unavailable, recovered, after = run(main())
    assert started == EXECUTE and fault is not None and fault.data["state"] in ("Aborting", "Aborted")
    assert unavailable and recovered["accepted"] and after == EXECUTE
