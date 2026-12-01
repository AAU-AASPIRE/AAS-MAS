"""python -m aaspire_mas.baby: the baby line run, its timeline printed.

    python -m aaspire_mas.baby --units 6 --wip 3                         # one process, simulated time
    python -m aaspire_mas.baby --units 6 --fault capper-1:1 --take-out filler-2
    python -m aaspire_mas.baby --table lab --policy nearest       # the lab's table, two fillers, travel
    python -m aaspire_mas.baby --transport zenoh --scale 0.1 --units 3   # one process over Zenoh, wall time
    python -m aaspire_mas.baby --transport zenoh --role resources --listen tcp/127.0.0.1:7447 --scale 0.1
    python -m aaspire_mas.baby --transport zenoh --role order --connect tcp/127.0.0.1:7447 --units 3 --scale 0.1
    python -m aaspire_mas.baby --transport zenoh --connect tcp/localhost:7447 --router --mongo mongodb://localhost:27017

With ``--role resources`` the stations run (until Ctrl-C); with ``--role order`` the batch, its product
agents finding the stations by their capability keys over the network.
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys

from aaspire_mas import Runtime, SimClock, run
from aaspire_mas.governance import TAKE_OUT, order as give_order
from aaspire_mas.journal import JournalTracer, MemoryJournal, MongoJournal

from . import lab, order, recipe, start, stations
from .product import Settings


def timeline(line, t0: float, width: int = 72) -> str:
    """Each station's steps on one row (a letter per unit), the units' steps below."""
    runs = {name: r.runs for name, r in line.resources.items()}
    end = max([x.end for rs in runs.values() for x in rs] + [t0 + 1])
    scale = width / (end - t0)
    units = {u.unit: chr(ord("A") + i) for b in line.batches for i, u in enumerate(b.units)}
    rows = [f"{'':12}0{'':{width - len(f'{end - t0:.0f} s') - 1}}{end - t0:.0f} s"] if runs else []
    for name, rs in runs.items():
        row = [" "] * width
        for x in rs:
            mark = units.get(x.unit, "?") if x.outcome == "done" else "x"
            for i in range(int((x.start - t0) * scale), max(int((x.end - t0) * scale), int((x.start - t0) * scale) + 1)):
                row[min(i, width - 1)] = mark.lower() if x.reconfigured else mark
        rows.append(f"{name:12}{''.join(row)}")
    if runs:
        rows.append("(a letter per unit; lower case: after a reconfiguration; x: a failed step)")
    for b in line.batches:
        for u in b.units:
            rows.append(f"{units.get(u.unit, '?')} {u.address}: " + ", ".join(
                f"{d.step}@{d.resource or '-'} {d.outcome}" + (f" ({d.start - t0:.1f}-{d.end - t0:.1f})" if d.end else "")
                for d in u.history))
    return "\n".join(rows)


def transport(args):
    if args.transport == "inprocess":
        from aaspire_mas.transport.inprocess import InProcessTransport
        return InProcessTransport(args.line)
    from aaspire_mas.transport.zenoh import ZenohTransport
    return ZenohTransport(args.line, listen=args.listen, connect=args.connect, mode="client" if args.router else "peer")


async def main_async(args) -> int:
    faults = {k: int(v or 1) for k, _, v in (f.partition(":") for f in args.fault)}
    journal = MongoJournal(args.mongo) if args.mongo else MemoryJournal() if args.role != "order" else None
    tracer = JournalTracer() if journal is not None or args.journal else None
    async with Runtime(transport(args), tracer=tracer) as runtime:
        clock = runtime.clock
        t0 = clock.now()
        settings = Settings(renew_seconds=5.0 * args.scale, answer_seconds=max(0.2, args.scale),
                            again_seconds=args.scale, late_seconds=2.0 * args.scale, priority_rule=args.priority)
        if args.table == "lab":
            skills, poses, steps, settings = lab(args.layout, args.scale, policy=args.policy, settings=settings)
        else:
            skills, poses, steps = stations(args.scale, faults), None, recipe(args.scale)
            settings.policy = args.policy
        line = await start(f"supervisor-{args.role}-{os.getpid()}", skills if args.role != "order" else {},
                           journal, watch_line=args.role != "order", stations=poses, module_seconds=0.2 * args.scale)
        print(f"ready: {', '.join(sorted(runtime.agents))}", flush=True)
        for name in args.take_out:
            print(f"{name}: {await give_order(runtime.transport, name, TAKE_OUT, 'baby', 'taken out for the run')}", flush=True)
        if args.role == "resources":
            while True:
                await asyncio.sleep(3600)
        batch = await order(line, args.units, args.wip, steps, settings=settings)
        await batch.done.wait()
        print(timeline(line, t0), flush=True)
        if args.table == "lab":
            travelled = sum(m.distance for u in batch.units for m in u.moves) / 1000
            print(f"policy {args.policy}, {args.layout} layout: the units travelled {travelled:.1f} m", flush=True)
        if journal is not None:
            for _ in range(100):                                  # the outbox recorded
                if not runtime.tracer.pending:
                    break
                await clock.sleep(0.1)
            entries = await journal.entries()
            print(f"journal: {len(entries)} entries, {len(await journal.breaks())} breaks", flush=True)
        print(f"{sum(u.complete for u in batch.units)} of {len(batch.units)} units done in {clock.now() - t0:.1f} s", flush=True)
        return 0 if all(u.complete for u in batch.units) else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m aaspire_mas.baby", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--units", type=int, default=6)
    parser.add_argument("--table", choices=("none", "lab"), default="none",
                        help="lab: the stations around the lab's 3 x 4 table, units travelling between them")
    parser.add_argument("--layout", choices=("asymmetric", "symmetric", "adjacent"), default="asymmetric",
                        help="on the lab's table: the second filler farther away, or as far, or the fillers side by "
                             "side with an inspector (the planned table's layout)")
    parser.add_argument("--priority", choices=("state", "slack", "fifo"), default="state",
                        help="units ranked by product state (filled open, open, closed), by slack, or by release")
    parser.add_argument("--policy", default="earliest-finish",
                        help="how units choose stations: earliest-finish, nearest, fastest, least-loaded, weighted")
    parser.add_argument("--wip", type=int, default=3, help="units on the line at once")
    parser.add_argument("--scale", type=float, default=1.0, help="every time scaled (0.1: ten times faster)")
    parser.add_argument("--fault", action="append", default=[], help="station[:n]: its first skill fails n times")
    parser.add_argument("--take-out", action="append", default=[], help="a station taken out by an order before the batch")
    parser.add_argument("--role", choices=("all", "resources", "order"), default="all")
    parser.add_argument("--transport", choices=("inprocess", "zenoh"), default="inprocess")
    parser.add_argument("--line", default="baby")
    parser.add_argument("--listen", action="append", default=[])
    parser.add_argument("--connect", action="append", default=[])
    parser.add_argument("--router", action="store_true", help="--connect names a Zenoh router: this process is its client")
    parser.add_argument("--mongo", help="the journal in this MongoDB (default: in memory)")
    parser.add_argument("--journal", action="store_true", help="publish the trace to a recorder in another process")
    args = parser.parse_args(argv)
    if args.transport == "inprocess" and args.role != "all":
        parser.error("--role needs --transport zenoh")
    try:
        return run(main_async(args), SimClock() if args.transport == "inprocess" and not args.mongo else None)
    except (KeyboardInterrupt, asyncio.CancelledError):
        return 0


if __name__ == "__main__":
    sys.exit(main())
