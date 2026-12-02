"""A hand-made golden batch: every move and turn of every shuttle written out by rule, on the simulated full
table's stations (``sim-full``), timed by who holds which slot, and replayed on planar's simulated table
(collisions and the PMC's turn rule checked). A reference run to follow, and the rules that make it.

The rules:

1. **One loop round the edge, clockwise.** Infeed, up the left to the fillers, along the top (Stoppering,
   Capping), down the right (Inspection, Outfeed), back along the bottom.
2. **The fixture faces the station.** 90 deg on the left, 0 on top, -90 on the right: a 90 deg turn after
   filling, a 90 deg turn before the Inspection, 180 deg on the way back. The shuttles are set on the table
   turned 90 (facing the fillers).
3. **Turns only on flyway centres** (the PMC refuses a turn anywhere else, even 1 mm off), **where no one
   waits**:
   * after Filling at (360, 360), in the middle;
   * after Filling2 in its own flyway (the next one for it waits below that flyway);
   * before the Inspection at (840, 600), the Inspection queue's flyway (the loop does not queue there);
   * on the way back at (600, 120), the far end of the Infeed's queue.
4. **No stopping on the way into a dock.** A shuttle enters a station's flyway only when it can drive on
   to the dock (``group``). The column beside the fillers is one way (up); Filling2's shuttles leave along
   the top.
5. **The PMC's obstacle check obeyed.** No move into another's trail (its path and a slot behind it) while
   that one has longer than ``TRAIL_S`` to go (as planar's simulated table stops it).
6. **Fillers by a fixed pattern** (``--fillers``, alternating by default); where two shuttles want the same
   slots, the one carrying the vial loaded first goes first.

    python -m aaspire_mas.baby.choreography [--shuttles 3] [--vials 6] [--speed 0.5] [--fillers 121121]
                                            [--out golden.json]

What it showed (the design log, 2 Dec): 3 shuttles, 6 vials in 69.2 s at 0.5 m/s with fillers 121121 (the
agents 73-75 s, the proven bound 67.7 s), 65.0 s at 1 m/s; 6 shuttles, 12 vials 89.5 s (bound 81.1 s).
"""
import argparse
import json
import math

import aaspire_mas.baby.planar_port  # noqa: F401  (finds planar-controller)
from planar.planned import Timing

TABLE = "sim-full"
CELL = 120                                 # mm, a slot
INF, F1, F2, ST, CP, IN, OUT = (60, 180), (60, 420), (60, 660), (420, 660), (660, 660), (900, 420), (900, 60)
DUR = {"Infeed": 2.0, "Filling": 8.0, "Filling2": 8.0, "Stoppering": 3.0, "Capping": 3.0, "Inspection": 2.0,
       "Outfeed": 2.0}
FLYWAY_CENTRES = {(x, y) for x in (120, 360, 600, 840) for y in (120, 360, 600)}
STARTS = [INF, (60, 60), (180, 60), (300, 60), (420, 60), (540, 60)]   # the Infeed's dock, then its queue
START_RZ = 90


def M(*pts, group=False):
    """Moves through these points (mm), each from rest to rest; group: all their slots free before the first."""
    return ("moves", [tuple(p) for p in pts], group)


def T(rz):
    return ("turn", rz)


def D(station):
    return ("dwell", station)


def trip(filler, last, park):
    """One vial's trip from the Infeed's dock (loaded, turned 90) back to it (or to its parking place)."""
    if filler == "Filling":
        s = [M(F1, group=True), D(filler),
             M((300, 420), (360, 360)), T(0), M((420, 420), ST, group=True)]       # turned in the middle
    else:
        s = [M((180, 180), (180, 300)), M((180, 660), F2, group=True), D(filler),
             M((120, 600)), T(0), M((180, 660), ST, group=True)]                    # turned in its own flyway
    s += [D("Stoppering"),
          M(CP, group=True), D("Capping"),
          M((780, 660), (840, 600)), T(-90), M((900, 540), IN, group=True), D("Inspection"),
          M(OUT, group=True), D("Outfeed")]
    if last:
        s += [M(park) if park[0] >= 660 else M((660, 60), park)]                  # parked along the bottom
    else:
        s += [M((660, 60), (600, 120)), T(90), M((540, 180), INF, group=True)]
    return s


def _cells(x0, y0, x1, y1):
    """The slots (by their centres, mm) a box overlaps."""
    return {(cx, cy) for cx in range(60, 960, CELL) for cy in range(60, 720, CELL)
            if cx + 60 > x0 + 1e-6 and cx - 60 < x1 - 1e-6 and cy + 60 > y0 + 1e-6 and cy - 60 < y1 - 1e-6}


def _foot(p):
    return _cells(p[0] - 60, p[1] - 60, p[0] + 60, p[1] + 60)


def _swept(a, b):
    return _cells(min(a[0], b[0]) - 60, min(a[1], b[1]) - 60, max(a[0], b[0]) + 60, max(a[1], b[1]) + 60)


def _turn_cells(p):
    return _cells(p[0] - 120, p[1] - 120, p[0] + 120, p[1] + 120)


class _Shuttle:
    def __init__(self, xid, pos, rz):
        self.xid, self.pos, self.rz = xid, pos, rz
        self.script, self.k = [], 0
        self.busy_until = 0.0
        self.queue = []                    # the current script item's actions: (kind, arg, slots, seconds)
        self.prio = 0                      # the vial it carries (loaded first: goes first)
        self.log = []                      # (time, kind, arg, seconds)


def run(shuttles=3, vials=6, speed=0.5, fillers=None, turns=True, dt=0.01, limit=600.0):
    """The batch played out: (makespan, the last inspection's end, or None if stuck; {xid: _Shuttle} with
    its ``log``). ``fillers``: a string of 1 (Filling) and 2 (Filling2), one per vial (alternating if
    None); ``turns``: False to time turns as free (fixtures that take any heading: a what-if)."""
    from aaspire_mas.baby import planned_line as pl
    from planar.layout import overlap
    from planar.sim_driver import TRAIL_S
    tm = Timing(speed=speed, accel=4.0 * speed)
    lay = pl.layout(TABLE)
    sh = {k + 1: _Shuttle(k + 1, p, START_RZ) for k, p in enumerate(STARTS[:shuttles])}
    approach = {k: [M((60 + CELL * j, 60)) for j in range(k - 3, -1, -1)] + [M(INF, group=True)]
                for k in range(2, 7)}      # along the Infeed's queue, then up to its dock
    fill = (lambda v: "Filling" if fillers[v] == "1" else "Filling2") if fillers else \
        (lambda v: "Filling" if v % 2 == 0 else "Filling2")
    park = {x: (180 + CELL * (x - 1), 60) for x in sh}   # the first done furthest in
    for x, s in sh.items():
        mine = [v for v in range(vials) if v % shuttles == x - 1]
        for j, v in enumerate(mine):
            s.script.append(("vial", v))
            if j == 0:
                s.script += approach.get(x, [])
            s.script += [D("Infeed")] + trip(fill(v), j == len(mine) - 1, park[x])
    held_by, trails, ends = {}, {}, {}

    def free(cells, x):
        return all(held_by.get(c, x) == x for c in cells)

    def hold(x, cells):
        for c in cells:
            held_by[c] = x

    def release(x, keep):
        for c in [c for c, o in held_by.items() if o == x and c not in keep]:
            del held_by[c]

    for x, s in sh.items():
        hold(x, _foot(s.pos))
    t = last_progress = 0.0
    while t < limit:
        progressed = False
        for x in sorted(sh, key=lambda x: (sh[x].prio, x)):
            s = sh[x]
            if t < s.busy_until - 1e-9:
                continue
            release(x, _foot(s.pos))        # its action done: it holds only where it stands
            if not s.queue:
                if s.k >= len(s.script):
                    continue
                item = s.script[s.k]
                if item[0] == "vial":
                    s.prio = item[1]
                    s.k += 1
                    item = s.script[s.k]
                if item[0] == "moves":
                    prims, p = [], s.pos
                    for q in item[1]:
                        prims.append(("move", q, _swept(p, q), tm.move(math.dist(p, q) / 1000)))
                        p = q
                    if item[2] and not free(set().union(*[c for _, _, c, _ in prims]), x):
                        continue           # waits where it is
                    s.queue = prims
                elif item[0] == "turn":
                    if s.pos not in FLYWAY_CENTRES:
                        raise ValueError(f"shuttle {x}: a turn off a flyway centre, at {s.pos}")
                    ang = math.radians(abs(((item[1] - s.rz + 180) % 360) - 180))
                    s.queue = [("turn", item[1], _turn_cells(s.pos), tm.turn(ang) if turns else 0.0)]
                else:
                    s.queue = [("dwell", item[1], _foot(s.pos), DUR[item[1]])]
                s.k += 1
            kind, arg, cells, dur = s.queue[0]
            if not free(cells, x):
                continue
            if kind == "move":
                a, b = (s.pos[0] / 1000, s.pos[1] / 1000), (arg[0] / 1000, arg[1] / 1000)
                ahead = lay.ahead(a, b)
                if any(o != x and end - t > TRAIL_S - 1e-9 and overlap(ahead, box) for o, (box, end) in trails.items()):
                    continue
                trails[x] = (lay.trail(a, b), t + dur)
            s.queue.pop(0)
            hold(x, cells)
            s.log.append((round(t, 2), kind, arg, round(dur, 2)))
            if kind == "move":
                s.pos = arg
            elif kind == "turn":
                s.rz = arg
            elif kind == "dwell" and arg == "Inspection":
                ends[s.prio] = t + dur
            s.busy_until = t + dur
            progressed = True
        if progressed:
            last_progress = t
        if all(s.k >= len(s.script) and not s.queue and t >= s.busy_until for s in sh.values()):
            break
        if t - last_progress > 30.0:
            return None, sh
        t += dt
    return (max(ends.values()) if len(ends) == vials else None), sh


def replay(sh, speed=0.5, dt=0.01, limit=600.0):
    """The moves and turns sent to planar's simulated table at their times, each once the shuttle is idle
    (the table turns only on flyway centres, as the PMC): (collisions, the latest a command went late, s)."""
    from aaspire_mas.baby import planned_line as pl
    from planar.sim_driver import SimDriver
    sim = SimDriver(pl.layout(TABLE), {x: (STARTS[x - 1][0] / 1000, STARTS[x - 1][1] / 1000, math.radians(START_RZ))
                                       for x in sh})
    todo = {x: [e for e in s.log if e[1] in ("move", "turn")] for x, s in sh.items()}
    late = t = 0.0
    while t < limit and any(todo.values()):
        sim.advance(t)
        readings = sim.read()
        for x, q in todo.items():
            if q and q[0][0] <= t + 1e-9 and readings[x].state == "idle":
                when, kind, arg, _ = q.pop(0)
                late = max(late, t - when)
                if kind == "move":
                    sim.move(x, arg[0] / 1000, arg[1] / 1000, speed, 4 * speed)
                else:
                    sim.rotate(x, math.radians(arg))
        t += dt
    sim.advance(t + 5.0)
    return sim.collisions, late


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--shuttles", type=int, default=3, choices=range(1, 7))
    ap.add_argument("--vials", type=int, default=6)
    ap.add_argument("--speed", type=float, default=0.5, help="m/s (the acceleration 4 times that, per s)")
    ap.add_argument("--fillers", default=None, help="one per vial: 1 Filling, 2 Filling2 (alternating if not given)")
    ap.add_argument("--out", default=None, help="the run's commands (time, shuttle, what, where) as JSON")
    a = ap.parse_args()
    if a.fillers and len(a.fillers) < a.vials:
        ap.error("--fillers needs one digit per vial")
    ms, sh = run(a.shuttles, a.vials, a.speed, a.fillers)
    if ms is None:
        raise SystemExit("the choreography got stuck")
    collisions, late = replay(sh, a.speed)
    commands = sorted((e[0], x, e[1], e[2], e[3]) for x, s in sh.items() for e in s.log)
    waited = sum(max(0.0, e[0] - (p[0] + p[3])) for s in sh.values() for p, e in zip(s.log, s.log[1:]))
    print(f"{a.shuttles} shuttles, {a.vials} vials, {a.speed} m/s, fillers {a.fillers or 'alternating'}: makespan "
          f"{ms:.1f} s; {sum(1 for c in commands if c[2] in ('move', 'turn'))} moves and turns; {waited:.1f} s waiting "
          f"in all; replayed on the simulated table: {len(collisions)} collisions, commands at most {late:.2f} s late")
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump({"table": TABLE, "speed": a.speed, "start_rz": START_RZ, "makespan": ms,
                       "starts": {x: STARTS[x - 1] for x in sh},
                       "commands": [{"t": t, "shuttle": x, "what": k, "arg": arg, "seconds": d}
                                    for t, x, k, arg, d in commands]}, f, indent=1)
        print(f"written to {a.out}")


if __name__ == "__main__":
    main()
