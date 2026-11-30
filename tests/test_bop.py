"""The bill of processes (Production Sequence 4.0) as a product agent walks it: the extended vial
(two inspections in either order, the release on both results), a battery module (a decision on a
measured value) and the battery pack (a partial block whose last steps call the modules' sequences).
The fixtures are the examples of aas-model's branch production-sequence-4 (858a7e4), exported on
30 Nov 2026 and cut to the submodels read (tests/fixtures/bop)."""
import json
from pathlib import Path

import pytest

from aaspire_mas.line.aas import at, meanings
from aaspire_mas.line.bop import CALL, DECISION, PARTIAL, Walk, read, seconds

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "bop"
MEANS = "https://smartproductionlab.aau.dk/semantics/"


def product(name: str) -> dict:
    return json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))


def ids(nodes) -> list[str]:
    return [n.id for n in nodes]


@pytest.fixture(scope="module")
def vial():
    return read(product("Vial2mLAAS"))


def test_the_vials_bill_of_processes_as_read(vial):
    assert (vial.archetype, len(vial.steps)) == ("Assembly", 1)
    block = vial.steps[0]
    assert (block.id, block.kind) == ("FillAndClose", PARTIAL)
    assert ids(block.steps) == ["Filling", "CheckWeight", "Stoppering", "Capping", "InspectTop", "InspectSide", "TopOK"]
    assert block.after["TopOK"] == [("InspectTop", "the release needs the top camera's result"),
                                    ("InspectSide", "the release needs the side camera's result")]
    filling = vial.node("Filling")
    assert filling.path == "Steps/Step_0000/Steps/Step_0000"                    # as the Bindings name it
    assert [meanings(at(r, "Capability")) for r in filling.required] == [{MEANS + "Filling"}]
    assert filling.duration == 10.0                                             # the process's PlannedProcessTime
    assert [(j.id, j.type, j.first, j.second) for j in vial.node("Stoppering").joints] == [
        ("J_Stopper", "PressFit", "EntryNode/Stopper", "EntryNode/Vial")]
    top = vial.node("TopOK")
    assert (top.kind, top.condition.step, top.condition.output, top.condition.operator) == (DECISION, "InspectTop", "TopPassed", "equal")
    assert [b.id for b in top.branches] == ["TopPassed", "TopFailed"]
    assert vial.node("Unload").path.endswith("Branches/Branch_0000/Steps/Step_0000")


def test_a_vial_walked_with_both_inspections_passed(vial):
    walk = Walk(vial)
    assert ids(walk.ready()) == ["Filling"]
    assert ids(walk.frontier(3)) == ["CheckWeight", "Stoppering", "Capping"]
    assert walk.remaining() == 10 + 3 + 5 + 5 + 2 + 2 + 2                       # the expected path: released
    for step in ("Filling", "CheckWeight", "Stoppering", "Capping"):
        walk.complete(step)
    assert ids(walk.ready()) == ["InspectTop", "InspectSide"]                   # either order: the agent chooses
    assert ids(walk.frontier(1)) == ["Unload"]                                  # along the expected branches
    walk.complete("InspectSide", {"SidePassed": "true"})
    assert walk.resolve() == [] and ids(walk.ready()) == ["InspectTop"]         # TopOK waits for both
    walk.complete("InspectTop", {"TopPassed": True})
    taken = walk.resolve()
    assert [(t.node.id, t.label, t.expected) for t in taken] == [("TopOK", "TopPassed", False), ("SideOK", "Released", False)]
    assert ids(walk.ready()) == ["Unload"] and not walk.finished
    walk.complete("Unload")
    assert walk.finished and walk.ready() == [] and walk.remaining() == 0


def test_a_vial_whose_side_inspection_failed_is_rejected(vial):
    walk = Walk(vial)
    for step in ("Filling", "CheckWeight", "Stoppering", "Capping"):
        walk.complete(step)
    walk.complete("InspectTop", {"TopPassed": 1.0})
    walk.complete("InspectSide", {"SidePassed": "false"})
    assert [t.label for t in walk.resolve()] == ["TopPassed", "SideFailed"]
    assert ids(walk.ready()) == ["RejectSide"]


def test_a_missing_result_takes_the_other_branch_and_says_why(vial):
    walk = Walk(vial)
    for step in ("Filling", "CheckWeight", "Stoppering", "Capping", "InspectTop", "InspectSide"):
        walk.complete(step)
    taken = walk.resolve()
    assert [(t.label, t.why) for t in taken] == [("TopFailed", "InspectTop reported no TopPassed")]
    assert ids(walk.ready()) == ["RejectTop"]


def test_a_battery_module_graded_on_its_cells_state_of_health():
    module = read(product("BatteryModule1AAS"), "Disassembly")
    for soh, branch, sort in ((92.5, "Reuse", "SortForReuse"), (80.0, "Reuse", "SortForReuse"), (61, "Recycle", "SortForRecycling")):
        walk = Walk(module)
        walk.complete("RemoveLid")
        assert ids(walk.ready()) == ["TestCells"] and walk.remaining() == 300 + module.node("SortForReuse").duration
        assert module.node("SortForReuse").duration > 0                                   # its process's planned time
        walk.complete("TestCells", {"StateOfHealth": soh})
        assert [t.label for t in walk.resolve()] == [branch] and ids(walk.ready()) == [sort]


def test_the_battery_pack_calls_its_modules_after_the_busbars():
    pack = read(product("BatteryPackAAS"), "Disassembly")
    walk = Walk(pack)
    assert ids(walk.ready()) == ["UnscrewCover", "UnplugHV"]                      # both free at the start
    walk.complete("UnplugHV")
    assert ids(walk.ready()) == ["UnscrewCover", "RemoveBMS"]
    walk.complete("UnscrewCover")
    assert ids(walk.ready()) == ["RemoveBusbars", "RemoveBMS"]
    walk.complete("RemoveBusbars")
    calls = [n for n in walk.ready() if n.kind == CALL]
    assert [(n.id, n.part) for n in calls] == [(f"BatteryModule{i}", f"EntryNode/BatteryModule{i}") for i in range(1, 5)]
    assert read(product("BatteryPackAAS"), "Assembly").archetype == "Assembly"
    assert read(product("BatteryModule1AAS"), "Assembly") is None                  # none of that archetype


def test_durations():
    assert (seconds("PT10S"), seconds("PT1M30S"), seconds("PT1H"), seconds("P1DT1S"), seconds("10")) == (10, 90, 3600, 86401, None)
