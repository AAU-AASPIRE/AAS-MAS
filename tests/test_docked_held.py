"""A shuttle docked at a station stays there for the station's step: the transport port does not send it
off (to a buffer, out of another's way) while it is docked, nor does the planner route it while pinned."""
import json

import aaspire_mas.baby.planar_port  # noqa: F401  (finds planar-controller)
from aaspire_mas import SimClock, run
from aaspire_mas.baby import planned_bench as pb
from aaspire_mas.baby import planned_line as pl


def test_no_motion_is_sent_to_a_shuttle_during_its_step_at_a_station(monkeypatch):
    keep = {}
    start = pl.start_planned

    async def kept(*a, **k):
        p = await start(*a, **k)
        keep["port"] = p.port
        return p
    monkeypatch.setattr(pl, "start_planned", kept)
    monkeypatch.setenv("BENCH_MOTION", json.dumps({"paths": "windowed", "stable_s": 0.5}))
    r = run(pb.scenario("sim-full", 6, 3, 1.0, 0), SimClock())
    assert r["complete"] == 6 and not r["collisions"]
    port = keep["port"]
    sent_off = []
    for x in port.shuttles:
        since = None
        for t, xx, what, station in port.events:
            if xx != x:
                continue
            if what == "arrived":
                since = t
            elif what in ("left", "abandoned") and since is not None:
                sent_off += [(x, station, c[0]) for c in port.driver.commands
                             if c[1] == x and c[2] in ("move", "blend", "rotate") and since + 0.15 < c[0] < t - 0.05]
                since = None
    assert sent_off == []
