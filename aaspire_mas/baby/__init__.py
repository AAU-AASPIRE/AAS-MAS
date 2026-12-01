"""The baby line: the framework on a toy line without AASs and without matching, to see the agents
work (and test them) before the modules' OPC UA servers are in the loop.

Stations offer skills by name (``SkillResource``); a vial's recipe is a precedence graph of skills
(``RecipeProduct``): Fill, then Cap, then Inspect and Weigh in either order, then Label. The inspector
can weigh too, after a reconfiguration (the skill is described, not built), so the scale has a rival
once the units queue for it. ``start`` brings a line up in the order of mas-startup.md: the
supervisor (watching the line), the recorder (its child), the resource agents (its children, each
through its start-up to ready), then a batch agent that admits units up to the WIP limit.

    python -m aaspire_mas.baby --units 4 --wip 3                  # in this process, in simulated time
    python -m aaspire_mas.baby --transport zenoh --role resources # the stations, over Zenoh
    python -m aaspire_mas.baby --transport zenoh --role order --units 3 --connect tcp/127.0.0.1:7447
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

from aaspire_mas.journal import JournalStore, MemoryJournal, Recorder
from aaspire_mas.line.batch import BatchAgent
from aaspire_mas.supervisor import PERMANENT, Child, Supervisor

from .product import RecipeProduct, Settings, Step
from .resource import Run, Skill, SkillResource

STATIONS: dict[str, list[Skill]] = {
    "filler-1": [Skill("Fill", 4.0)],
    "filler-2": [Skill("Fill", 6.0)],
    "capper-1": [Skill("Cap", 3.0)],
    "capper-2": [Skill("Cap", 3.5)],
    "inspector": [Skill("Inspect", 2.0), Skill("Weigh", 1.5, built=False, setup=5.0)],
    "scale": [Skill("Weigh", 4.0)],
    "labeller": [Skill("Label", 2.0)],
}

VIAL = [Step("fill", "Fill", 5.0), Step("cap", "Cap", 3.0, ("fill",)), Step("inspect", "Inspect", 2.0, ("cap",)),
        Step("weigh", "Weigh", 3.0, ("cap",)), Step("label", "Label", 2.0, ("inspect", "weigh"))]


def stations(scale: float = 1.0, faults: dict[str, int] | None = None) -> dict[str, list[Skill]]:
    """The baby line's stations, their times scaled, the first skill of each station in ``faults``
    failing that many times."""
    faults = faults or {}
    return {name: [replace(s, duration=s.duration * scale, setup=s.setup * scale,
                           fails=faults.get(name, 0) if i == 0 else 0) for i, s in enumerate(skills)]
            for name, skills in STATIONS.items()}


def recipe(scale: float = 1.0) -> list[Step]:
    return [replace(s, duration=s.duration * scale) for s in VIAL]


@dataclass
class Line:
    supervisor: Supervisor
    resources: dict[str, SkillResource] = field(default_factory=dict)
    batches: list[BatchAgent] = field(default_factory=list)
    journal: JournalStore | None = None


async def start(supervisor_name: str = "supervisor", resources: dict[str, list[Skill]] | None = None,
                journal: JournalStore | None = None, watch_line: bool = True) -> Line:
    """The line's start-up, in order: supervisor, recorder, resource agents (each ready before the next)."""
    supervisor = Supervisor(supervisor_name, watch_line=watch_line)
    await supervisor.start()
    line = Line(supervisor, journal=journal)
    if journal is not None:
        await supervisor.supervise(Child("recorder", lambda previous: Recorder(journal)))
    for name, skills in (resources or {}).items():
        agent = await supervisor.supervise(Child(name, lambda previous, n=name, s=skills: SkillResource(n, s), PERMANENT))
        if agent is not None:
            line.resources[name] = agent
    return line


async def order(line: Line, units: int, wip: int = 3, steps: list[Step] | None = None, name: str = "vial",
                settings: Settings | None = None, batch: str = "batch-1") -> BatchAgent:
    """A batch of ``units`` vials, admitted up to ``wip`` at once (each a product agent)."""
    steps = steps or VIAL

    def make_unit(n: int, unit_name: str, previous):
        return RecipeProduct(unit_name, steps, settings, previous=previous)
    agent = BatchAgent(batch, name, units, line.supervisor, [f"{name}-{n}" for n in range(1, units + 1)], wip=wip,
                       make_unit=make_unit)
    await agent.start()
    line.batches.append(agent)
    return agent


__all__ = ["Line", "RecipeProduct", "Run", "STATIONS", "Settings", "Skill", "SkillResource", "Step", "VIAL", "MemoryJournal",
           "order", "recipe", "start", "stations"]
