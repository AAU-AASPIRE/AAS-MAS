"""What an agent reads from the AAS server: environments, a product's steps, a resource's offer.

Everything here works on the JSON an AAS server holds (an environment: one shell and its submodels),
whoever built it, with the helpers of the plan check (``modreg.plancheck``) and the lab's one matcher
(``modreg.match``).

- A **step** of a product is a step of its Production Sequence, in its order, with the required
  capability it names: a capability container of the product's Capability Description (the
  capability, its meaning as a supplemental id, and the values the product needs in its property
  set). The container is what a call for proposals carries.
- An **offer** is what a resource answers with: the offered capability of the same meaning (or of
  a narrower one: a module that fills bottom-up fills) whose properties meet the required values
  (``modreg.match``; a property it says nothing about is not asked, and its conditions in the execution
  model the agent checks against the state, below), the skill that realizes it, whether that skill is built
  (``Deployment``: it runs now) or only described (a reconfiguration creates it first), and the
  skill's arguments: each input of its Start command given the required value of the same meaning.
  Of several, one of the same meaning before a narrower one, and a built skill before one a
  reconfiguration creates. A module's offer also says where a shuttle hands it the product (its
  station).
- A module's **station** is its transfer point (the coordinate meaning TransferPoint) in the planar
  table's frame, through the coordinates the AASs of the module, the line and the table give.
- A **transport** is asked for as a product asks for a step: a required Transporting with the
  target pose (TargetX, TargetY, TargetRz); a shuttle offers it (modreg.planar).
- **Custody** (vocabulary 0.7): a resource that carries or holds a container has it from Receiving
  to Releasing. An offered capability's Pre conditions (in the execution model) are checked against the state the call
  gives: the product's (HeldBy, as its agent sends it) and the resource's (Holding: it has this
  product; Occupancy: how many it has), a named operand being a value of the capability (Capacity).
  A condition on a state nobody gives is not checked. What fails only on the resource's own
  changing state (Occupancy) is a refusal for now (busy), the rest for good. A capability no skill
  realizes whose Posts are about custody only (Receiving, Releasing) the agent carries out itself.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import base64
import json
import operator
import urllib.parse
import urllib.request

from modplan import execution
from modreg.match import Capability, evaluate, offered, read
from modreg.plancheck import at, children, number, resolve, semantic_ids, shell_of

MEANS = "https://smartproductionlab.aau.dk/semantics"
MODULE_TYPE = "Resource/Module"          # the end of a module's assetType
SYSTEM_TYPE = "Resource/System"          # the end of a line's
TRANSPORTING = f"{MEANS}/Transporting"
RECEIVING, RELEASING = f"{MEANS}/Receiving", f"{MEANS}/Releasing"
HELD_BY, HOLDING, OCCUPANCY = f"{MEANS}/HeldBy", f"{MEANS}/Holding", f"{MEANS}/Occupancy"
CUSTODY = {HOLDING}                      # what a capability no skill realizes may change
IDTA = "https://admin-shell.io/idta"
COMPARE = {"=": operator.eq, "!=": operator.ne, "<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge}


def b64(identifier: str) -> str:
    return base64.urlsafe_b64encode(identifier.encode()).decode().rstrip("=")


class AasServer:
    """An AAS repository (part 2 HTTP API), read only."""

    def __init__(self, url: str, timeout: float = 10.0):
        self.url, self.timeout = url.rstrip("/"), timeout

    def get(self, path: str, query: dict | None = None):
        url = f"{self.url}/{path}" + (f"?{urllib.parse.urlencode(query)}" if query else "")
        with urllib.request.urlopen(urllib.request.Request(url, headers={"Accept": "application/json"}),
                                    timeout=self.timeout) as answer:
            return json.loads(answer.read())

    def shells(self) -> list[dict]:
        found, cursor = [], None
        while True:
            page = self.get("shells", {"limit": 100, **({"cursor": cursor} if cursor else {})})
            found += page.get("result", [])
            cursor = (page.get("paging_metadata") or {}).get("cursor")
            if not cursor:
                return found

    def environment(self, shell: dict | str) -> dict:
        """A shell (or its id) with its submodels."""
        if isinstance(shell, str):
            shell = self.get(f"shells/{b64(shell)}")
        submodels = []
        for ref in shell.get("submodels") or []:
            try:
                submodels.append(self.get(f"submodels/{b64(ref['keys'][0]['value'])}"))
            except OSError:
                continue
        return {"assetAdministrationShells": [shell], "submodels": submodels}


def is_type(shell: dict) -> bool:
    """A Type AAS (D39: one per kind, published beside the instances): no asset an agent could stand for."""
    return shell.get("assetInformation", {}).get("assetKind") == "Type"


def is_module(env: dict) -> bool:
    """A module's AAS (not a component's, the line's, a product's, nor the Module type's)."""
    shell = shell_of(env)
    return not is_type(shell) and (shell.get("assetInformation", {}).get("assetType") or "").endswith(MODULE_TYPE)


def submodel(env: dict, id_short: str) -> dict | None:
    return next((s for s in env["submodels"] if s.get("idShort") == id_short), None)


def meanings(element: dict | None) -> set[str]:
    """What an element means: its supplemental semantic ids."""
    return set(semantic_ids(element or {})[1:])


# A product's steps --------------------------------------------------------------------------------

@dataclass
class Step:
    name: str
    order: int
    required: dict                       # the required capability container

    @property
    def meaning(self) -> set[str]:
        return meanings(at(self.required, "Capability"))


def steps(product: dict) -> list[Step]:
    """The steps of a product's Production Sequence, in order, each with its required capability."""
    found = []
    for step in children(at(submodel(product, "ProductionSequence"), "Steps")):
        for ref in children(at(step, "RequiredCapabilities")):
            keys = ref["value"]["keys"]
            container = resolve([product], {**ref["value"], "keys": keys[:-1]})   # without the Capability
            if container is not None:
                found.append(Step(at(step, "Name")["value"] if at(step, "Name") else step["idShort"],
                                  int(number((at(step, "Order") or {}).get("value")) or 0), container))
    return sorted(found, key=lambda s: s.order)


# A resource's offer ---------------------------------------------------------------------------------

@dataclass
class Offer:
    resource: str                        # the module's AAS idShort
    capability: str                      # the offered capability container
    skill: str                           # the skill that realizes it
    built: bool                          # it runs now; else a reconfiguration creates it first
    arguments: dict[str, float] = field(default_factory=dict)    # the skill's inputs by name
    station: tuple[float, float, float] | None = None            # where the product is handed over (x, y, rz)
    effects: dict[str, object] = field(default_factory=dict)     # what its Posts set, by meaning (not sent)

    def element(self) -> dict:
        """The offer as an interaction element of a proposal."""
        def prop(name, value, kind="xs:string"):
            return {"modelType": "Property", "idShort": name, "valueType": kind, "value": str(value)}
        args = [prop(name, value, "xs:double") for name, value in self.arguments.items()]
        found = [prop("Resource", self.resource), prop("Capability", self.capability), prop("Skill", self.skill),
                 prop("Reconfiguration", str(not self.built).lower(), "xs:boolean"),
                 {"modelType": "SubmodelElementCollection", "idShort": "Arguments", "value": args}]
        if self.station is not None:
            found.append({"modelType": "SubmodelElementCollection", "idShort": "Station", "value": [
                prop(name, value, "xs:double") for name, value in zip(("X", "Y", "Rz"), self.station)]})
        return {"modelType": "SubmodelElementCollection", "idShort": "Offer", "value": found}

    @classmethod
    def from_element(cls, element: dict) -> "Offer":
        value = lambda name: (at(element, name) or {}).get("value")       # noqa: E731
        station = {p["idShort"]: float(p["value"]) for p in children(at(element, "Station"))}
        return cls(value("Resource"), value("Capability"), value("Skill"), value("Reconfiguration") != "true",
                   {a["idShort"]: float(a["value"]) for a in children(at(element, "Arguments"))},
                   (station["X"], station["Y"], station["Rz"]) if station else None)


def skill_element(module: dict, name: str) -> dict | None:
    return at(submodel(module, "Skills"), name)


class Refusal(list):
    """Why a resource offers nothing; ``busy``: only because of its own state now, which changes."""
    busy = False


_READINGS: dict[int, tuple[dict, execution.Reading]] = {}       # a module's AAS (by identity) and what the execution model says in it
OPERATORS = {"eq": "=", "neq": "!=", "lt": "<", "leq": "<=", "gt": ">", "geq": ">=",
             "assign": "=", "increase": "+=", "measured": "measured", "unchanged": "unchanged"}


def reading(module: dict) -> execution.Reading:
    """What the execution model says in a module's AAS (``modplan.execution.read``), read once for as long as the AAS is the same."""
    held = _READINGS.get(id(module))
    if held is None or held[0] is not module:
        held = _READINGS[id(module)] = (module, execution.read(module))
        while len(_READINGS) > 64:
            del _READINGS[next(iter(_READINGS))]
    return held[1]


def constraints(module: dict, container: dict) -> list[tuple[str, str, str, object]]:
    """An offered capability's constraints, from its conditions and effects in the execution model: (kind, the meaning of the
    property of the state it is about, the operator, the operand: a value, or the value of the capability's property it names).
    Pre and Invariant are the conditions of those phases, Post the End effects; a term whose operand is no value (a formula, a
    parameter of the skill) is left out."""
    path = next((f"CapabilityDescription/{held['idShort']}/{box['idShort']}"
                 for held in children(submodel(module, "CapabilityDescription")) for box in children(held) if box is container), None)
    found = next((c for c in reading(module).capabilities if c.path == path), None)
    if found is None:
        return []
    props = {c["idShort"]: at(c, "Value") or {} for c in children(at(container, "PropertySet"))}
    properties = f"{found.path}/PropertySet/"

    def value(operand):
        if isinstance(operand, execution.Literal):
            return operand.value
        if isinstance(operand, execution.Element) and operand.path.startswith(properties):
            return _typed(props.get(operand.path[len(properties):].split("/")[0]))
        return None

    def terms(held, kind):
        for term in held:
            if isinstance(term, execution.And):
                yield from terms(term.terms, kind)
            elif (isinstance(term, execution.Not) and isinstance(term.term, execution.Condition) and term.term.op == "eq"
                  and term.term.property and isinstance(term.term.operand, execution.Literal)):
                yield kind, term.term.property, "!=", term.term.operand.value           # not known to be the value
            elif isinstance(term, (execution.Condition, execution.Effect)) and term.property and term.op in OPERATORS:
                operand = value(term.operand)
                if operand is not None or term.op in ("unchanged", "measured"):
                    yield kind, term.property, OPERATORS[term.op], operand

    return [*terms(found.pre, "Pre"), *terms(found.invariant, "Invariant"), *terms(found.end, "Post")]


def unmet(module: dict, container: dict, state: dict[str, object]) -> list[tuple[str, str]]:
    """The Pre constraints the state breaks: (meaning, as written). Those about a state not given
    are not checked."""
    found = []
    for kind, about, op, operand in constraints(module, container):
        if kind != "Pre" or about not in state or op not in COMPARE:
            continue
        try:
            holds = COMPARE[op](state[about], operand)
        except TypeError:
            holds = False
        if not holds:
            found.append((about, f"{about.rsplit('/', 1)[-1]} {op} {operand} (it is {state[about]})"))
    return found


def offer(module: dict, required: dict, state: dict[str, object] | None = None,
          changing: frozenset[str] = frozenset()) -> Offer | Refusal:
    """What the module offers for a required capability, or why it offers nothing. ``state``: what
    the Pre constraints are checked against, by meaning; ``changing``: those of its meanings that
    change by themselves (a refusal only for them is busy)."""
    name = shell_of(module)["idShort"]
    requirement = read(required) or Capability("", [])
    reasons, found, waiting = Refusal(), [], []
    for candidate in evaluate(requirement, offered(module), narrower=True):
        container = candidate.capability.container
        missing = [f"{container['idShort']}: {check.reason}" for check in candidate.checks
                   if check.status != "match" and check.why != "undescribed"]
        if missing:
            reasons += missing
            waiting.append(False)
            continue
        broken = unmet(module, container, state or {})
        if broken:
            reasons += [f"{container['idShort']} needs {text}" for _, text in broken]
            waiting.append(all(about in changing for about, _ in broken))
            continue
        effects = {about: operand for kind, about, op, operand in constraints(module, container) if kind == "Post" and op == "="}
        skills = [s for r in candidate.capability.realized_by if (s := resolve([module], r))]
        if not skills and effects and set(effects) <= CUSTODY and _available(container):
            found.append((not candidate.exact, False, Offer(name, container["idShort"], "", True, effects=effects)))
            continue
        if not skills:
            reasons.append(f"{container['idShort']}: no skill realizes it")
            waiting.append(False)
            continue
        found.append((not candidate.exact, not _built(skills[0]),
                      Offer(name, container["idShort"], skills[0]["idShort"], _built(skills[0]),
                            _arguments(skills[0], requirement), effects=effects)))
    if found:
        return min(found, key=lambda f: f[:2])[2]
    reasons.busy = bool(waiting) and all(waiting)
    if not reasons:
        reasons.append(f"{name} offers no capability of the meaning {', '.join(sorted(requirement.meanings)) or '(none)'}")
    return reasons


def _available(container: dict) -> bool:
    """Offered now, not only after a reconfiguration."""
    return not any(q.get("type") == "Availability" and q.get("value") == "AfterReconfiguration"
                   for q in (at(container, "Capability") or {}).get("qualifiers") or [])


def _typed(element: dict | None):
    """A property's value as its type says (None if it has none)."""
    text, kind = (element or {}).get("value"), (element or {}).get("valueType")
    if text is None:
        return None
    if kind == "xs:boolean":
        return str(text).lower() == "true"
    if kind == "xs:string":
        return text
    return number(text)


def _built(skill: dict) -> bool:
    deployment = at(skill, "Deployment")
    return deployment is None or deployment.get("value") != "Described"


def _arguments(skill: dict, requirement: Capability) -> dict[str, float]:
    """Each input of the skill's Start command given the required value of the same meaning."""
    asked = {p.meaning: number(p.value) for p in requirement.properties if p.kind == "value"}
    found = {}
    for variable in children(at(skill, "Start", "Start")):
        for meaning in meanings(variable):
            if asked.get(meaning) is not None:
                found[variable["idShort"]] = asked[meaning]
    return found


# Where a product goes on the table -----------------------------------------------------------------

def station(envs: list[dict], module: str) -> tuple[float, float, float] | None:
    """Where a shuttle stands to hand the product to ``module`` (its AAS's idShort): its transfer
    point in the planar table's frame, (x, y, rz) in mm and degrees; None if the AASs do not place
    it on the table."""
    from modreg.frames import coordinates, relative
    env = next((e for e in envs if shell_of(e)["idShort"] == module), None)
    point = next((name for name, c in coordinates(env).items() if f"{MEANS}/TransferPoint" in meanings(c)), None) if env else None
    root = next(((shell_of(e)["idShort"], name) for e in envs for name, c in coordinates(e).items()
                 if f"{MEANS}/TableBase" in meanings(c)), None)
    if point is None or root is None:
        return None
    try:
        pose = relative(envs, root, (module, point))
    except (KeyError, ValueError, StopIteration):
        return None                                   # not placed on the table
    x, y, _ = pose.position
    rz = (pose.heading + 180.0) % 360.0 - 180.0
    return tuple(round(v, 3) + 0.0 for v in (x, y, rz))


def _ref(value: str) -> dict:
    return {"type": "ExternalReference", "keys": [{"type": "GlobalReference", "value": value}]}


def request(capability: str, values: dict[str, tuple[float, str]] | None = None) -> dict:
    """A required capability (the name of its meaning) with values (name -> value, unit), as a
    product's required capability is written (IDTA 02020)."""
    def wanted(name, value, unit):
        return {"modelType": "SubmodelElementCollection", "idShort": name,
                "semanticId": _ref(f"{IDTA}/CapabilityDescription/PropertyContainer/1/0"), "value": [
                    {"modelType": "Property", "idShort": "Value", "valueType": "xs:double", "value": str(value),
                     "semanticId": _ref(f"{IDTA}/CapabilityPropertyType/Property/1/0"),
                     "supplementalSemanticIds": [_ref(f"{MEANS}/{name}")],
                     "qualifiers": [{"type": "Unit", "valueType": "xs:string", "value": unit, "kind": "ConceptQualifier"}]}]}
    found = [{"modelType": "Capability", "idShort": "Capability", "semanticId": _ref(f"{IDTA}/CapabilityDescription/Capability/1/0"),
              "supplementalSemanticIds": [_ref(f"{MEANS}/{capability}")]}]
    if values:
        found.append({"modelType": "SubmodelElementCollection", "idShort": "PropertySet",
                      "semanticId": _ref(f"{IDTA}/CapabilityDescription/PropertySet/1/0"),
                      "value": [wanted(name, value, unit) for name, (value, unit) in values.items()]})
    return {"modelType": "SubmodelElementCollection", "idShort": capability,
            "semanticId": _ref(f"{IDTA}/CapabilityDescription/CapabilityContainer/1/0"), "value": found}


def transport_request(x: float, y: float, rz: float) -> dict:
    """A required Transporting to (x, y, rz) on the table."""
    return request("Transporting", {"TargetX": (x, "mm"), "TargetY": (y, "mm"), "TargetRz": (rz, "deg")})


def state_element(values: dict[str, object]) -> dict:
    """A product's state (meaning -> value) as an interaction element of a call or a result."""
    def kind(value):
        return "xs:boolean" if isinstance(value, bool) else "xs:double" if isinstance(value, (int, float)) else "xs:string"
    return {"modelType": "SubmodelElementCollection", "idShort": "State", "value": [
        {"modelType": "Property", "idShort": meaning.rsplit("/", 1)[-1], "valueType": kind(value),
         "value": str(value).lower() if isinstance(value, bool) else str(value), "semanticId": _ref(meaning)}
        for meaning, value in values.items()]}


def state_of(elements: list[dict]) -> dict[str, object]:
    """The state among interaction elements, by meaning (empty if there is none)."""
    return {meaning: _typed(prop) for element in elements if element.get("idShort") == "State"
            for prop in children(element) for meaning in semantic_ids(prop)[:1]}
