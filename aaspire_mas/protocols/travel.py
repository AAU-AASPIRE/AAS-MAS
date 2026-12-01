"""How long a unit takes to get from one station to another on the planar table (mas-framework.md 5.8):
the product agent's estimate, until the table's agent gives its own.

A pose is (x, y, rz): mm and degrees in the table's frame, as a station's transfer point is.

- **Distance**: Euclidean (free mode: the controller moves a shuttle straight), Manhattan (along rows and
  columns), or along the line's lanes (line mode: the shortest way on the lane graph of the controller's
  routing, ``PlanarRouting``, the same JSON the controller reads).
- **Time**: each straight leg at a trapezoidal profile (``speed``, ``accel``: the controller's defaults,
  0.5 m/s and 2 m/s²), a turn (a change of rz) at ``turn_speed``, and a fixed ``overhead`` per move (the
  commands, the controller's planning), to be fitted from the journal's Transporting steps.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import heapq
import json
import math

Pose = tuple[float, float, float]
EUCLIDEAN, MANHATTAN, LANES = "euclidean", "manhattan", "lanes"
GRID = 60.0                     # mm: the lanes' points are slot centres, a slot is 120 mm


def leg_seconds(distance: float, speed: float, accel: float) -> float:
    """A straight move from standstill to standstill: accelerate, cruise, brake (or a triangle when too
    short to reach the speed)."""
    if distance <= 0:
        return 0.0
    if distance >= speed * speed / accel:
        return distance / speed + speed / accel
    return 2.0 * math.sqrt(distance / accel)


def turn_degrees(a: float, b: float) -> float:
    return abs((b - a + 180.0) % 360.0 - 180.0)


@dataclass
class Lanes:
    """The lane graph: nodes every ``GRID`` mm along each lane, edges along them (one way or both)."""
    edges: dict[tuple[float, float], list[tuple[tuple[float, float], float]]] = field(default_factory=dict)

    @classmethod
    def parse(cls, text: str) -> "Lanes":
        """From the controller's line layout (``{"lanes": [{"points": [[x, y], ...], "oneWay": false}]}``,
        mm), or a JSON string holding it (an AAS Property's value), or the AAS form (``Lanes``, ``Points``)."""
        data = json.loads(text)
        if isinstance(data, str):
            data = json.loads(data)
        lanes = data.get("lanes") or data.get("Lanes") or []
        found = cls()
        for lane in lanes:
            points = [(float(p[0]), float(p[1])) for p in lane.get("points") or lane.get("Points") or []]
            one_way = str(lane.get("oneWay", lane.get("OneWay", False))).lower() == "true"
            for a, b in zip(points, points[1:]):
                found._segment(a, b, one_way)
        return found

    def _segment(self, a, b, one_way: bool) -> None:
        length = math.dist(a, b)
        n = max(1, round(length / GRID))
        nodes = [(round(a[0] + (b[0] - a[0]) * i / n, 3), round(a[1] + (b[1] - a[1]) * i / n, 3)) for i in range(n + 1)]
        for u, v in zip(nodes, nodes[1:]):
            self.edges.setdefault(u, []).append((v, length / n))
            self.edges.setdefault(v, [])
            if not one_way:
                self.edges[v].append((u, length / n))

    def nearest(self, point) -> tuple[float, float]:
        return min(self.edges, key=lambda n: (abs(n[0] - point[0]) + abs(n[1] - point[1]), n))

    def path(self, a, b) -> list[tuple[float, float]]:
        """The shortest way from the node nearest ``a`` to the one nearest ``b`` (empty: none)."""
        start, goal = self.nearest(a), self.nearest(b)
        best, back, queue = {start: 0.0}, {}, [(0.0, start)]
        while queue:
            cost, node = heapq.heappop(queue)
            if node == goal:
                way = [node]
                while way[-1] in back:
                    way.append(back[way[-1]])
                return way[::-1]
            if cost > best[node]:
                continue
            for nxt, length in self.edges[node]:
                if cost + length < best.get(nxt, math.inf):
                    best[nxt], back[nxt] = cost + length, node
                    heapq.heappush(queue, (cost + length, nxt))
        return []


@dataclass
class TravelModel:
    metric: str = MANHATTAN
    speed: float = 500.0            # mm/s
    accel: float = 2000.0           # mm/s²
    turn_speed: float = 172.0       # degrees/s (3 rad/s)
    overhead: float = 0.0           # s per move
    lanes: Lanes | None = None

    def legs(self, a: Pose, b: Pose) -> list[float]:
        """The straight legs of the way from ``a`` to ``b`` (mm)."""
        path = self.lanes.path(a, b) if self.metric == LANES and self.lanes is not None and self.lanes.edges else []
        if path:                                       # (no way along the lanes: counted as Manhattan)
            way = [(a[0], a[1]), *path, (b[0], b[1])]
            legs, run, heading = [], 0.0, None
            for p, q in zip(way, way[1:]):
                length = math.dist(p, q)
                if length < 1e-6:
                    continue
                direction = (round((q[0] - p[0]) / length, 3), round((q[1] - p[1]) / length, 3))
                if heading is not None and direction != heading:
                    legs.append(run)
                    run = 0.0
                run, heading = run + length, direction
            return [*legs, run] if run else legs
        dx, dy = abs(b[0] - a[0]), abs(b[1] - a[1])
        if self.metric == EUCLIDEAN:
            return [math.hypot(dx, dy)] if dx or dy else []
        return [d for d in (dx, dy) if d]

    def distance(self, a: Pose | None, b: Pose | None) -> float:
        if a is None or b is None:
            return 0.0
        return sum(self.legs(a, b))

    def seconds(self, a: Pose | None, b: Pose | None) -> float:
        """The time from ``a`` to ``b``; 0 when either is unknown (no position: no travel counted)."""
        if a is None or b is None:
            return 0.0
        legs = self.legs(a, b)
        turn = turn_degrees(a[2], b[2]) / self.turn_speed if self.turn_speed else 0.0
        if not legs and turn == 0.0:
            return 0.0
        return sum(leg_seconds(d, self.speed, self.accel) for d in legs) + turn + self.overhead


@dataclass
class TableTravel:
    """The table's own travel times between stations, as its transport agent publishes them (from its
    route graph: the way along the lanes, the turns): ``times`` by (from, to) pose, rounded to the mm and
    degree. A way it did not publish (a unit not at a station) is ``fallback``'s estimate. So a unit costs its
    plans with the table's times, without asking the table for each."""
    times: dict = field(default_factory=dict)         # ((x, y, rz), (x, y, rz)): seconds
    distances: dict = field(default_factory=dict)     # ((x, y, rz), (x, y, rz)): mm along the way
    fallback: TravelModel = field(default_factory=TravelModel)

    @staticmethod
    def key(pose: Pose) -> tuple:
        return (round(pose[0]), round(pose[1]), round(pose[2]) % 360)

    @classmethod
    def from_json(cls, text: str | bytes, fallback: TravelModel | None = None) -> "TableTravel":
        """From the transport agent's publication: ``[{"from": [x, y, rz], "to": [...], "seconds", "mm"}]``."""
        found = cls(fallback=fallback or TravelModel())
        for leg in json.loads(text):
            k = (cls.key(leg["from"]), cls.key(leg["to"]))
            found.times[k] = float(leg["seconds"])
            found.distances[k] = float(leg.get("mm", 0.0))
        return found

    def seconds(self, a: Pose | None, b: Pose | None) -> float:
        if a is None or b is None:
            return 0.0
        k = (self.key(a), self.key(b))
        return 0.0 if k[0] == k[1] else self.times.get(k, self.fallback.seconds(a, b))

    def distance(self, a: Pose | None, b: Pose | None) -> float:
        if a is None or b is None:
            return 0.0
        k = (self.key(a), self.key(b))
        return 0.0 if k[0] == k[1] else self.distances.get(k, self.fallback.distance(a, b))


class Stationed:
    """A resource agent at a station on the table (``station``: its transfer point, a pose; None: not on
    the table). ``relocate`` moves it: its interface and state say where it is now, and ``Relocated`` tells
    the units (those that booked it plan again). The first placement is no move: no event."""

    station: Pose | None = None

    def station_element(self) -> list[dict]:
        """The station as a proposal's interaction element (none when it is not on the table)."""
        if self.station is None:
            return []
        return [{"modelType": "SubmodelElementCollection", "idShort": "Station", "value": [
            {"modelType": "Property", "idShort": n, "valueType": "xs:double", "value": str(v)}
            for n, v in zip(("X", "Y", "Rz"), self.station)]}]

    async def relocate(self, station: Pose | None) -> bool:
        """Whether it moved."""
        from .events import RELOCATED
        station = tuple(float(v) for v in station) if station is not None else None
        if station == self.station:
            return False
        before, self.station = self.station, station
        self.trace("lifecycle", event="relocated", station=list(station) if station else None,
                   before=list(before) if before else None)
        if not self.running:
            return True
        await self._announce(self.lifecycle)
        await self.publish_state()
        if before is not None:
            await self.events.publish(RELOCATED, station=json.dumps(list(station) if station else None),
                                      before=json.dumps(list(before)))
        return True
