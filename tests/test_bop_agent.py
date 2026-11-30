"""A product agent walks its product's bill of processes: the extended vial (Production Sequence
4.0: filling, the weight check, stoppering, capping, the two inspections in either order, the release
on both results) on the example line's modules, in this process and in simulated time, the skills
simulated. The example line has no module for Weighing or Handling (the weight check, unloading and
rejecting): two stand-ins, copies of the inspection module under ids of their own, offer them.
"""
import asyncio
import json
from pathlib import Path
import sys

import pytest

pytest.importorskip("aas_model")

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(ROOT / "aseptic-line" / "cell" / "examples")]

import example_line                                                         # noqa: E402
from aaspire_mas import Runtime, SimClock, run                               # noqa: E402
from aaspire_mas.line.aas import is_module                                   # noqa: E402
from aaspire_mas.line.execute import SimulatedExecutor                       # noqa: E402
from aaspire_mas.line.product import ProductAgent                            # noqa: E402
from aaspire_mas.line.resource import ResourceAgent                          # noqa: E402
from aaspire_mas.trace import MemoryTracer, verify                           # noqa: E402

VIAL = json.loads((Path(__file__).resolve().parent / "fixtures" / "bop" / "Vial2mLAAS.json").read_text(encoding="utf-8"))
FILLED_AND_CLOSED = ["Filling", "CheckWeight", "Stoppering", "Capping"]


def stand_in(env: dict, name: str, capability: str) -> dict:
    """``env`` (the inspection module's AAS) as a module of its own that offers ``capability`` instead."""
    text = json.dumps(env).replace("InspectionModuleAAS", name).replace('/semantics/Inspection"', f'/semantics/{capability}"')
    old = env["assetAdministrationShells"][0]["id"]
    return json.loads(text.replace(old, old + name))


@pytest.fixture(scope="module")
def modules():
    resources, _ = example_line.build()
    found = {k: v for k, v in resources.items() if is_module(v)}
    found["WeighingModuleAAS"] = stand_in(found["InspectionModuleAAS"], "WeighingModuleAAS", "Weighing")
    found["UnloadingModuleAAS"] = stand_in(found["InspectionModuleAAS"], "UnloadingModuleAAS", "Handling")
    return found


def produce(modules: dict, inspection: dict):
    """One vial; the inspections report ``inspection``. Its history, its trace, whether it finished."""
    async def main():
        async with Runtime(tracer=MemoryTracer()) as runtime:
            agents = [ResourceAgent(name.lower(), env, lambda env, n=name: SimulatedExecutor(
                1.0, results={"Inspection": inspection} if n == "InspectionModuleAAS" else {})) for name, env in modules.items()]
            for agent in agents:
                await agent.start()
            vial = ProductAgent("vial-1", VIAL, lambda: [a.address for a in agents], answer_seconds=2)
            await vial.start()
            await asyncio.wait_for(vial.finished.wait(), 600)
            return vial, runtime.tracer
    return run(main(), SimClock())


def test_a_vial_that_passes_both_inspections_is_unloaded(modules):
    vial, tracer = produce(modules, {"TopPassed": True, "SidePassed": True})
    assert [(d.step, d.resource, d.outcome) for d in vial.history] == [
        ("Filling", "FillingModuleAAS", "done"), ("CheckWeight", "WeighingModuleAAS", "done"),
        ("Stoppering", "StopperingModuleAAS", "done"), ("Capping", "CappingModuleAAS", "done"),
        ("InspectTop", "InspectionModuleAAS", "done"), ("InspectSide", "InspectionModuleAAS", "done"),
        ("Unload", "UnloadingModuleAAS", "done")]
    assert vial.complete and vial.walk.outputs["InspectTop"] == {"TopPassed": "True"}
    mine = tracer.where(unit=vial.unit, kind="decision")
    branches = [(d["step"], d["chosen"], d["value"]) for d in mine if d["what"].startswith("branch")]
    assert branches == [("TopOK", "TopPassed", "True"), ("SideOK", "Released", "True")]
    nexts = [d for d in mine if d["what"] == "next step"]
    assert nexts[0]["chosen"] == "Filling" and nexts[0]["frontier"] == ["CheckWeight", "Stoppering", "Capping"]
    assert nexts[4]["alternatives"] == ["InspectTop", "InspectSide"]               # either order: chosen, journaled
    assert [d["remaining"] for d in nexts] == sorted((d["remaining"] for d in nexts), reverse=True)
    assert verify(tracer.entries)


def test_a_vial_whose_side_inspection_fails_is_rejected(modules):
    vial, tracer = produce(modules, {"TopPassed": True, "SidePassed": False})
    assert [d.step for d in vial.history] == FILLED_AND_CLOSED + ["InspectTop", "InspectSide", "RejectSide"]
    assert vial.complete
    branches = [d["chosen"] for d in tracer.where(unit=vial.unit, kind="decision") if d["what"].startswith("branch")]
    assert branches == ["TopPassed", "SideFailed"]


def test_a_vial_without_the_inspections_results_is_never_released(modules):
    vial, tracer = produce(modules, {})
    assert [d.step for d in vial.history][-1] == "RejectTop"
    top = next(d for d in tracer.where(unit=vial.unit, kind="decision") if d["what"] == "branch at TopOK")
    assert (top["chosen"], top["why"]) == ("TopFailed", "InspectTop reported no TopPassed")
