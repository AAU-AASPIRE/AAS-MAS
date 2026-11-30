"""A product's bill of processes: its Production Sequence 4.0 (aas-model, docs/lab-submodels/
ProductionSequence4.md), read as the graph a product agent walks (mas-framework.md, 5.1).

``read(product)`` gives the ``BillOfProcesses``: nodes as the sequence holds them. A **step** runs a
process of the product (its required capability is what a call for proposals carries); a **call**
runs the sequence of a part of the bill of material; a **partial** block holds steps in any order its
``ProcessOrders`` allow (``first`` done before ``second`` starts); a **parallel** node's branches all
run; a **conditional** node's steps run only when its condition holds; a **decision** takes one of
its two branches by comparing an output of a step done before with ``Expected``. Nodes beside each
other outside a partial block run one after the other, in their ``Order``.

``Walk`` is one unit's way through it: what is done, the outputs its steps reported, the branches
taken. It gives what the product agent asks for:

- ``ready()``: the steps (and calls) whose predecessors are all done: the ready set R;
- ``resolve()``: the decisions and conditions reached whose inputs are known, taken (each one to
  journal); a decision whose step reported no value for its output takes its other branch (the
  condition does not hold), and says so;
- ``frontier(k)``: the steps reachable within ``k`` more rounds along the expected branches (a
  decision's first branch: its condition holds), beyond R: the frontier F;
- ``remaining()``: the expected work left, the sum of the durations on the expected path (a unit
  runs its steps one after another);
- ``complete(node, outputs)``: a step done, with what it reported (by OutputId).

The reader is the agents' own (a reader per consumer, as the execution-model work decided); it reads
the AAS's JSON as a server holds it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Iterator

from .aas import at, children, number, resolve, submodel

STEP, CALL, PARTIAL, PARALLEL, CONDITIONAL, DECISION = "step", "call", "partial", "parallel", "conditional", "decision"
LEAVES = (STEP, CALL)
GUARDS = (CONDITIONAL, DECISION)
OPERATORS = {
    "lessThan": lambda a, b: a < b, "lessOrEqual": lambda a, b: a <= b, "equal": lambda a, b: a == b,
    "notEqual": lambda a, b: a != b, "greaterOrEqual": lambda a, b: a >= b, "greaterThan": lambda a, b: a > b,
}
OPERATORS.update(lt=OPERATORS["lessThan"], lte=OPERATORS["lessOrEqual"], eq=OPERATORS["equal"],
                 ne=OPERATORS["notEqual"], gte=OPERATORS["greaterOrEqual"], gt=OPERATORS["greaterThan"])


def _value(element: dict | None, name: str):
    found = at(element, name) if element is not None else None
    return None if found is None else found.get("value")


def seconds(duration: str | None) -> float | None:
    """An xs:duration such as PT1M30S, in seconds (days and less)."""
    m = re.fullmatch(r"P(?:(\d+(?:\.\d+)?)D)?(?:T(?:(\d+(?:\.\d+)?)H)?(?:(\d+(?:\.\d+)?)M)?(?:(\d+(?:\.\d+)?)S)?)?",
                     (duration or "").strip())
    if not duration or not m:
        return None
    d, h, mi, s = (float(x) if x else 0.0 for x in m.groups())
    return ((d * 24 + h) * 60 + mi) * 60 + s


def truth(value) -> float | None:
    """An output's value as a number to compare: booleans as 1 and 0."""
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().lower() if value is not None else ""
    if text in ("true", "yes"):
        return 1.0
    if text in ("false", "no"):
        return 0.0
    try:
        return float(text)
    except ValueError:
        return None


@dataclass
class Condition:
    type: str                              # comparison, everyNthProduct
    operator: str = ""
    expected: float | None = None
    step: str = ""                         # the NodeId of the step whose output is compared
    output: str = ""                       # its OutputId
    every: int | None = None               # everyNthProduct

    def holds(self, outputs: dict[str, dict], done: set[str], count: int | None) -> tuple[bool | None, str]:
        """Whether the condition holds: None while its step is not done (or the count is not known),
        False when the step reported no value for the output (said why)."""
        if self.type == "everyNthProduct":
            if count is None or not self.every:
                return None, ""
            return count % self.every == 0, ""
        if self.step not in done:
            return None, ""
        value = truth(outputs.get(self.step, {}).get(self.output))
        if value is None or self.expected is None or self.operator not in OPERATORS:
            return False, f"{self.step} reported no {self.output}" if value is None else f"cannot compare by {self.operator!r}"
        return OPERATORS[self.operator](value, self.expected), ""


@dataclass
class Joint:
    id: str
    type: str = ""
    standard: str = ""
    first: str = ""                        # entities of the bill of material
    second: str = ""


@dataclass
class Branch:
    id: str
    name: str
    order: int
    steps: list["Node"] = field(default_factory=list)


@dataclass
class Node:
    id: str                                # NodeId
    kind: str
    name: str
    order: int
    path: str                              # its idShort path in the submodel (how Bindings name it)
    duration: float | None = None          # seconds: EstimatedDuration, else the process's PlannedProcessTime
    process: dict | None = None            # the process in Process Parameters
    required: list[dict] = field(default_factory=list)       # the required capability containers
    outputs: list[str] = field(default_factory=list)         # OutputIds
    joints: list[Joint] = field(default_factory=list)
    part: str = ""                         # a call: the entity of the bill of material (its path)
    condition: Condition | None = None
    steps: list["Node"] = field(default_factory=list)         # partial, conditional
    after: dict[str, list[tuple[str, str]]] = field(default_factory=dict)   # partial: NodeId -> (first, reason)
    branches: list[Branch] = field(default_factory=list)     # parallel, decision

    def walk(self) -> Iterator["Node"]:
        yield self
        for child in [*self.steps, *(s for b in self.branches for s in b.steps)]:
            yield from child.walk()


@dataclass
class BillOfProcesses:
    archetype: str                         # Assembly, Disassembly
    name: str
    revision: int
    steps: list[Node]

    def nodes(self) -> Iterator[Node]:
        for node in self.steps:
            yield from node.walk()

    def node(self, node_id: str) -> Node:
        found = next((n for n in self.nodes() if n.id == node_id), None)
        if found is None:
            raise KeyError(f"no node {node_id} in the bill of processes")
        return found


def sequence(product: dict, archetype: str = "Assembly") -> dict | None:
    """The product's Production Sequence 4.0 of that archetype (its submodel), if it has one."""
    return submodel(product, f"ProductionSequence{archetype}")


def read(product: dict, archetype: str = "Assembly") -> BillOfProcesses | None:
    """The product's bill of processes of that archetype, None if it has none."""
    found = sequence(product, archetype)
    if found is None:
        return None
    return BillOfProcesses(str(_value(found, "ArcheType") or archetype), str(_value(found, "Name") or ""),
                           int(number(_value(found, "Revision")) or 0), _nodes(product, at(found, "Steps"), "Steps"))


def _nodes(product: dict, container: dict | None, path: str) -> list[Node]:
    return sorted((_node(product, element, f"{path}/{element['idShort']}") for element in children(container)),
                  key=lambda n: n.order)


def _required(product: dict, step: dict, process: dict | None) -> list[dict]:
    """The step's own required capabilities, else its process's (each the container in the Capability
    Description, without its Capability element, as the call for proposals carries it)."""
    refs = [ref.get("value") for ref in children(at(step, "RequiredCapabilities"))]
    if not refs and process is not None and at(process, "RequiredCapability") is not None:
        refs = [at(process, "RequiredCapability").get("value")]
    found = []
    for ref in refs:
        if ref and ref.get("keys"):
            keys = ref["keys"][:-1] if ref["keys"][-1]["value"] == "Capability" else ref["keys"]
            container = resolve([product], {**ref, "keys": keys})
            if container is not None:
                found.append(container)
    return found


def _node(product: dict, element: dict, path: str) -> Node:
    node = Node(str(_value(element, "NodeId") or element["idShort"]), str(_value(element, "Kind") or STEP),
                str(_value(element, "Name") or ""), int(number(_value(element, "Order")) or 0), path)
    reference = _value(element, "ProcessReference")
    if reference:
        node.process = resolve([product], reference)
    node.duration = number(_value(element, "EstimatedDuration"))
    if node.duration is None and node.process is not None:
        node.duration = seconds(_value(node.process, "PlannedProcessTime"))
    if node.kind == STEP:
        node.required = _required(product, element, node.process)
    node.outputs = [str(_value(o, "OutputId")) for o in children(at(element, "Outputs"))]
    for joint in children(at(element, "Joints")):
        if joint.get("modelType") == "AnnotatedRelationshipElement":
            names = {a["idShort"]: a.get("value") for a in joint.get("annotations") or []}
            node.joints.append(Joint(joint["idShort"], str(names.get("JointType") or ""), str(names.get("JointStandard") or ""),
                                     "/".join(k["value"] for k in joint["first"]["keys"][1:]),
                                     "/".join(k["value"] for k in joint["second"]["keys"][1:])))
    part = _value(element, "Part")
    if part:
        node.part = "/".join(k["value"] for k in part["keys"][1:])
    condition = at(element, "Condition")
    if condition is not None:
        expected, operand = at(condition, "Expected"), at(condition, "Operand")
        node.condition = Condition(str(_value(condition, "ConditionType") or ""), str(_value(condition, "Operator") or ""),
                                   number(_value(expected, "Value")) if expected else None,
                                   str(_value(operand, "StepId") or "") if operand else "",
                                   str(_value(operand, "OutputId") or "") if operand else "",
                                   int(number(_value(condition, "EveryNProducts")) or 0) or None)
    node.steps = _nodes(product, at(element, "Steps"), f"{path}/Steps")
    by_path = {child.path: child.id for child in node.steps}
    for relation in children(at(element, "ProcessOrders")):
        first, second = ("/".join(k["value"] for k in relation[end]["keys"][1:]) for end in ("first", "second"))
        if first not in by_path or second not in by_path:
            raise ValueError(f"{node.id}: {relation['idShort']} joins steps outside its block ({first}, {second})")
        reason = next((a.get("value") for a in relation.get("annotations") or [] if a.get("idShort") == "Reason"), "")
        node.after.setdefault(by_path[second], []).append((by_path[first], str(reason or "")))
    for branch in sorted(children(at(element, "Branches")), key=lambda b: int(number(_value(b, "Order")) or 0)):
        node.branches.append(Branch(str(_value(branch, "BranchId") or branch["idShort"]), str(_value(branch, "Name") or ""),
                                    int(number(_value(branch, "Order")) or 0),
                                    _nodes(product, at(branch, "Steps"), f"{path}/Branches/{branch['idShort']}/Steps")))
    return node


@dataclass
class Taken:
    """A decision or condition resolved: which branch (a decision: its index; a condition: 0 when its
    steps run, 1 when skipped), whether by the outputs or only expected, and why if a value was missing."""
    node: Node
    branch: int
    expected: bool = False
    why: str = ""

    @property
    def label(self) -> str:
        if self.node.kind == DECISION:
            return self.node.branches[self.branch].id
        return "runs" if self.branch == 0 else "skipped"


@dataclass
class Walk:
    """One unit's way through its bill of processes (see the module's description). ``count``: the
    unit's number in its run, for conditions on every n-th product."""
    bop: BillOfProcesses
    count: int | None = None
    done: set[str] = field(default_factory=set)
    outputs: dict[str, dict] = field(default_factory=dict)
    taken: dict[str, Taken] = field(default_factory=dict)
    assumed: set[str] = field(default_factory=set)       # looking ahead: steps taken as done, with no outputs

    # What can run -------------------------------------------------------------------------------------

    def ready(self) -> list[Node]:
        """The ready set: steps and calls not done whose predecessors are all done."""
        return [n for n in self._reached() if n.kind in LEAVES]

    def resolve(self, expected: bool = False) -> list[Taken]:
        """Take every decision and condition reached whose inputs are known (with ``expected``, the
        others along their expected branch); what was taken, in order."""
        found = []
        while True:
            new = [self._take(n, expected) for n in self._reached() if n.kind in GUARDS]
            new = [t for t in new if t is not None]
            if not new:
                return found
            for t in new:
                self.taken[t.node.id] = t
            found += new

    def complete(self, node_id: str, outputs: dict | None = None) -> None:
        node = self.bop.node(node_id)
        if node.kind not in LEAVES:
            raise ValueError(f"{node_id} is a {node.kind}, not a step or a call")
        self.done.add(node_id)
        if outputs:
            self.outputs[node_id] = dict(outputs)

    @property
    def finished(self) -> bool:
        return all(self._done(n) for n in self.bop.steps)

    # Looking ahead along the expected branches ----------------------------------------------------------

    def _copy(self) -> "Walk":
        return Walk(self.bop, self.count, set(self.done), {k: dict(v) for k, v in self.outputs.items()}, dict(self.taken),
                    set(self.assumed))

    def _assume(self, node: Node) -> None:
        self.done.add(node.id)
        self.assumed.add(node.id)

    def frontier(self, horizon: int = 3) -> list[Node]:
        """The steps reachable within ``horizon`` more rounds along the expected branches, beyond the
        ready set (each round: everything ready done)."""
        ahead, found = self._copy(), []
        ahead.resolve(expected=True)
        for _ in range(horizon):
            for node in ahead.ready():
                ahead._assume(node)
            ahead.resolve(expected=True)
            found += [n for n in ahead.ready() if n not in found]
        return found

    def remaining(self) -> float:
        """The expected work left: the durations of the steps on the expected path not done yet."""
        ahead, total = self._copy(), 0.0
        while True:
            ahead.resolve(expected=True)
            ready = ahead.ready()
            if not ready:
                return total
            for node in ready:
                total += node.duration or 0.0
                ahead._assume(node)

    def expected_path(self) -> list[Node]:
        """The steps left on the expected path, in an order they may run in (by Order within a round)."""
        ahead, path = self._copy(), []
        while True:
            ahead.resolve(expected=True)
            ready = ahead.ready()
            if not ready:
                return path
            for node in ready:
                path.append(node)
                ahead._assume(node)

    # The graph ----------------------------------------------------------------------------------------

    def _take(self, node: Node, expected: bool) -> Taken | None:
        if node.id in self.taken:
            return None
        if node.condition is None:
            raise ValueError(f"{node.kind} {node.id} has no condition")
        holds, why = node.condition.holds(self.outputs, self.done, self.count)
        if expected and node.condition.step in self.assumed:
            holds = None                                     # only assumed done: its outputs are not known
        if holds is None:
            if not expected:
                return None
            return Taken(node, 0, expected=True)            # the condition holds, as expected
        return Taken(node, 0 if holds else 1, why=why)

    def _done(self, node: Node) -> bool:
        if node.kind in LEAVES:
            return node.id in self.done
        if node.kind == PARTIAL:
            return all(self._done(c) for c in node.steps)
        if node.kind == PARALLEL:
            return all(self._sequence_done(b.steps) for b in node.branches)
        taken = self.taken.get(node.id)
        if taken is None:
            return False
        if node.kind == DECISION:
            return self._sequence_done(node.branches[taken.branch].steps)
        return taken.branch == 1 or self._sequence_done(node.steps)       # conditional

    def _sequence_done(self, nodes: list[Node]) -> bool:
        return all(self._done(n) for n in nodes)

    def _reached(self) -> list[Node]:
        """The nodes reached and not done: leaves that may run, guards not taken yet."""
        return self._in_sequence(self.bop.steps)

    def _in_sequence(self, nodes: list[Node]) -> list[Node]:
        for node in nodes:                                   # one after the other, by Order
            if not self._done(node):
                return self._in(node)
        return []

    def _in(self, node: Node) -> list[Node]:
        if node.kind in LEAVES:
            return [] if node.id in self.done else [node]
        if node.kind == PARTIAL:
            by_id = {c.id: c for c in node.steps}
            found = []
            for child in node.steps:
                if not self._done(child) and all(self._done(by_id[first]) for first, _ in node.after.get(child.id, [])):
                    found += self._in(child)
            return found
        if node.kind == PARALLEL:
            return [n for b in node.branches for n in self._in_sequence(b.steps)]
        taken = self.taken.get(node.id)
        if taken is None:
            return [node]                                    # a guard to take first
        if node.kind == DECISION:
            return self._in_sequence(node.branches[taken.branch].steps)
        return [] if taken.branch == 1 else self._in_sequence(node.steps)
