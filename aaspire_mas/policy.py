"""The line's policy (mas-framework.md, section 8): what an agent may do, as data, checked at every
step of a protocol. An agent asks ``agent.permitted(action, **facts)``; None lets it, a refusal names
the rule, and the agent traces it.

Modes: **development** (anything a resource can do), **GMP** (only qualified resources, validated
skills, parameters inside their validated ranges; a skill created online is a change and needs an
approval before a GMP unit uses it, mas-framework.md 12.13). The mode is set by a person (journaled by
whoever sets it); the rules are versioned data, to come from the process AAS (AProSO's Policy, to be
remade).

The actions the protocols check, and the facts they give:

| Action | Facts |
| --- | --- |
| ``offer`` | resource, skill, built (bool), capability |
| ``accept`` | resource, skill, built, capability (a product agent accepting a proposal) |
| ``reconfigure`` | resource, skill, planned (bool: planned by the agent, not described by a person) |
| ``run`` | resource, skill, arguments (dict) |
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

DEVELOPMENT, GMP = "development", "gmp"


@dataclass
class Policy:
    mode: str = DEVELOPMENT
    version: str = "0"
    qualified: set[str] = field(default_factory=set)            # resources (AAS idShorts) qualified for GMP
    validated: set[tuple[str, str]] = field(default_factory=set)  # (resource, skill) validated for GMP
    approved: set[tuple[str, str]] = field(default_factory=set)   # skills created online, approved (change control)
    ranges: dict[tuple[str, str, str], tuple[float, float]] = field(default_factory=dict)  # (resource, skill, argument)
    online_skills: bool = True                                   # may resources create skills online at all

    def check(self, agent: Any, action: str, facts: dict) -> str | None:
        resource, skill = str(facts.get("resource") or ""), str(facts.get("skill") or "")
        if action == "reconfigure" and not self.online_skills:
            return "the line's policy: no skill is created online"
        if self.mode != GMP:
            return None
        if action in ("offer", "accept", "run", "reconfigure") and resource and resource not in self.qualified:
            return f"GMP: {resource} is not a qualified resource"
        if action in ("offer", "accept") and skill and facts.get("built") is False and (resource, skill) not in self.approved:
            return f"GMP: {skill} on {resource} would be created online and is not approved"
        if action in ("accept", "run") and skill and facts.get("built", True) and (resource, skill) not in self.validated \
                and (resource, skill) not in self.approved:
            return f"GMP: {skill} on {resource} is not validated"
        if action == "run":
            for argument, value in (facts.get("arguments") or {}).items():
                bounds = self.ranges.get((resource, skill, argument))
                if bounds is not None and isinstance(value, (int, float)) and not bounds[0] <= value <= bounds[1]:
                    return f"GMP: {argument} = {value} is outside its validated range {bounds[0]}..{bounds[1]}"
        return None
