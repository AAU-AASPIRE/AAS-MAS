"""Quotes (mas-framework.md, 5.2): what a resource could do for a step and when, **binding nothing**,
so a product agent can look ahead over its frontier without holding anybody.

``requestQuote`` (the required capability, the unit's state, the earliest time the unit can be there)
goes to every resource serving the capability's key, as one query; each answers with a ``quote``:

| Field | |
| --- | --- |
| Kind | ``Ready`` (a built skill), ``AfterReconfiguration`` (described or planned: created first), ``Busy`` (booked until then), ``CannotDo`` (with the reasons), ``Unavailable`` (faulted, stopped) |
| Resource, Agent | the module's AAS idShort, its agent |
| Skill, Arguments | as a proposal would carry them |
| EarliestStart | from the resource's booking list (seconds since the epoch) |
| Duration | the step's expected duration on this resource (seconds) |
| Setup | a reconfiguration's time first (seconds) |
| Station | where a shuttle hands the unit over (x, y, rz) |
| ValidUntil | a stale quote dies by itself |
| Busy | the windows (Range: start, end) the resource plans this unit around: its bookings and its step running |

``Quote.finish`` (start + setup + duration) is what a product agent compares; with ``Busy`` it can tell
the start for any later arrival (``start``) without asking again.
"""
from __future__ import annotations

from dataclasses import dataclass, field

QUOTING = "https://smartproductionlab.aau.dk/agents/quoting"
REQUEST, QUOTE = "requestQuote", "quote"
READY, AFTER_RECONFIGURATION, BUSY, CANNOT_DO, UNAVAILABLE = "Ready", "AfterReconfiguration", "Busy", "CannotDo", "Unavailable"
DOABLE = (READY, AFTER_RECONFIGURATION, BUSY)


def _prop(name: str, value, kind: str = "xs:string") -> dict:
    return {"modelType": "Property", "idShort": name, "valueType": kind, "value": "" if value is None else str(value)}


@dataclass
class Quote:
    kind: str
    resource: str = ""
    agent: str = ""
    skill: str = ""
    arguments: dict = field(default_factory=dict)
    earliest: float = 0.0
    duration: float = 0.0
    setup: float = 0.0
    station: tuple[float, float, float] | None = None
    valid_until: float = 0.0
    reasons: list[str] = field(default_factory=list)
    busy: list[tuple[float, float]] | None = None    # None: not said (only ``earliest`` is known)

    @property
    def doable(self) -> bool:
        return self.kind in DOABLE

    @property
    def finish(self) -> float:
        return self.earliest + self.setup + self.duration

    def start(self, arrival: float) -> float:
        """The earliest start for a unit there at ``arrival``."""
        if arrival <= self.earliest:
            return self.earliest
        if self.busy is None:
            return arrival
        from .bookings import fit
        return fit(self.busy, self.setup + self.duration, arrival)

    def element(self) -> dict:
        values = [_prop("Kind", self.kind), _prop("Resource", self.resource), _prop("Agent", self.agent),
                  _prop("Skill", self.skill), _prop("EarliestStart", self.earliest, "xs:double"),
                  _prop("Duration", self.duration, "xs:double"), _prop("Setup", self.setup, "xs:double"),
                  _prop("ValidUntil", self.valid_until, "xs:double"),
                  {"modelType": "SubmodelElementCollection", "idShort": "Arguments",
                   "value": [_prop(k, v, "xs:double" if isinstance(v, (int, float)) else "xs:string") for k, v in self.arguments.items()]},
                  {"modelType": "SubmodelElementCollection", "idShort": "Reasons",
                   "value": [_prop(f"Reason{i:02d}", r) for i, r in enumerate(self.reasons)]}]
        if self.busy is not None:
            values.append({"modelType": "SubmodelElementCollection", "idShort": "Busy", "value": [
                {"modelType": "Range", "idShort": f"Window{i:02d}", "valueType": "xs:double", "min": str(a), "max": str(z)}
                for i, (a, z) in enumerate(self.busy)]})
        if self.station is not None:
            values.append({"modelType": "SubmodelElementCollection", "idShort": "Station",
                           "value": [_prop(n, v, "xs:double") for n, v in zip(("X", "Y", "Rz"), self.station)]})
        return {"modelType": "SubmodelElementCollection", "idShort": "Quote", "value": values}

    @classmethod
    def from_element(cls, element: dict) -> "Quote":
        values = {e["idShort"]: e for e in element.get("value") or []}

        def text(name):
            return str((values.get(name) or {}).get("value") or "")

        def number(name):
            try:
                return float(text(name))
            except ValueError:
                return 0.0

        def typed(e):
            try:
                return float(e.get("value"))
            except (TypeError, ValueError):
                return e.get("value")
        station = values.get("Station")
        busy = values.get("Busy")
        return cls(text("Kind"), text("Resource"), text("Agent"), text("Skill"),
                   {e["idShort"]: typed(e) for e in (values.get("Arguments") or {}).get("value") or []},
                   number("EarliestStart"), number("Duration"), number("Setup"),
                   tuple(float(e["value"]) for e in station["value"]) if station else None, number("ValidUntil"),
                   [str(e.get("value")) for e in (values.get("Reasons") or {}).get("value") or []],
                   [(float(w["min"]), float(w["max"])) for w in busy.get("value") or []] if busy is not None else None)


def quotes_of(answers) -> list[Quote]:
    """The quotes in a round's answers (each answer's first interaction element)."""
    found = []
    for answer in answers:
        for element in answer.elements:
            if element.get("idShort") == "Quote":
                quote = Quote.from_element(element)
                quote.agent = quote.agent or answer.sender
                found.append(quote)
    return found
