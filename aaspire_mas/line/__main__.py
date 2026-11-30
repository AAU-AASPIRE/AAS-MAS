"""python -m aaspire_mas: the line's agents, started in the order they need each other.

    python -m aaspire_mas --aas http://localhost:8081 --transport inprocess --executor simulated --order Vial2mLAAS:3
    python -m aaspire_mas --aas http://aas-environment:8081 --mqtt mosquitto:1883 --connect tcp/zenohd:7447 \\
        --mongo mongodb://mongo:27017 --http 8095                                       # the lab stack

The start-up sequence of a process (docs: aaspire-internal docs/mas-startup.md):

1. **The runtime**: the transport (Zenoh: to the stack's router with ``--connect``, else this process
   listens, ``--listen``, default ``tcp/0.0.0.0:7447``; or ``--transport inprocess``), the tracer (with
   ``--mongo`` or ``--journal``, the journal's: every entry published and kept until the recorder has it;
   ``--trace`` a file as well) and the line's policy (``--policy``: a JSON file; development by default).
2. **The supervisor** of this process (``supervisor-<host>-<pid>``); it also watches the line's
   liveliness (``Down``/``Up``) unless ``--no-line-watch`` (one per line does).
3. **The recorder** (with ``--mongo``), the supervisor's child: retried while MongoDB is not there,
   restarted if it crashes. The outbox keeps every entry until it is recorded, so the journal still has
   every agent's start, the supervisor's too.
4. **The manager**: the AAS server read (``--aas``; again on its MQTT events with ``--mqtt``, and every
   ``--every`` seconds), a **resource agent** per module (each through its start-up procedure to ready:
   its AAS, its executor, its capability keys, then its servers), then the **order agent**.
5. Ready: what runs, from the agents' interfaces. Orders come as messages to ``orders``, over HTTP
   (``--http``), or from ``--order``; each is a **batch agent** that admits **product agents**.

Skills run over the module's OPC UA (``--executor opcua``), through the AAS server and the DMP
(``dmp``), or simulated (``simulated``). ``--no-reconfigure``: no resource agent creates a skill online.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import socket
import sys

from aaspire_mas import Runtime, run
from aaspire_mas.journal import JournalTracer, MongoJournal, Recorder
from aaspire_mas.policy import Policy
from aaspire_mas.supervisor import Child, Supervisor
from aaspire_mas.trace import JsonLinesTracer

from .manager import Manager

LISTEN = "tcp/0.0.0.0:7447"


def transport(args):
    if args.transport == "inprocess":
        from aaspire_mas.transport.inprocess import InProcessTransport
        return InProcessTransport(args.line)
    from aaspire_mas.transport.zenoh import ZenohTransport
    listen = args.listen if args.listen or args.connect else [LISTEN]
    return ZenohTransport(args.line, listen=listen, connect=args.connect, mode="client" if args.router else "peer")


def policy(path: str | None) -> Policy:
    if not path:
        return Policy()
    data = json.loads(open(path, encoding="utf-8").read())
    return Policy(mode=data.get("mode", "development"), version=str(data.get("version", "0")),
                  qualified=set(data.get("qualified", [])), validated={tuple(v) for v in data.get("validated", [])},
                  approved={tuple(v) for v in data.get("approved", [])}, online_skills=data.get("online_skills", True),
                  ranges={tuple(k.split("/")): tuple(v) for k, v in data.get("ranges", {}).items()})


def stop_on_terminate() -> None:
    """SIGTERM (``docker stop``) ends the process as Ctrl-C does: every agent stopped, its interface
    saying so, the outbox flushed. (Not on Windows: there is no SIGTERM to handle.)"""
    import signal
    task = asyncio.current_task()
    try:
        asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, task.cancel)
    except (NotImplementedError, AttributeError, RuntimeError):
        pass


async def main_async(args) -> int:
    stop_on_terminate()
    file = JsonLinesTracer(args.trace) if args.trace else None
    tracer = JournalTracer(also=file) if (args.mongo or args.journal) else file
    async with Runtime(transport(args), tracer=tracer, policy=policy(args.policy)) as runtime:
        supervisor = Supervisor(f"supervisor-{socket.gethostname().lower().replace('.', '-')}-{os.getpid()}",
                                watch_line=not args.no_line_watch)
        await supervisor.start()                                      # 2. the supervisor
        if args.mongo:                                                # 3. the recorder, its child
            await supervisor.supervise(Child("recorder", lambda previous: Recorder(MongoJournal(args.mongo))))
        manager = Manager(args.aas, args.executor, args.every, not args.no_reconfigure, args.mqtt, args.http,
                          supervisor=supervisor)
        await manager.start()                                         # 4. resource agents, the order agent
        print(f"agents: {', '.join(sorted(runtime.agents))}; orders to {manager.taker.address if manager.taker else '-'}"
              f"{f' and http://localhost:{args.http}/orders' if args.http else ''}; watching {args.aas}", flush=True)
        try:
            for asked in args.order:
                product, _, quantity = asked.partition(":")
                await manager.place(product, int(quantity or 1))
            for batch in manager.batches:
                await batch.done.wait()
            await asyncio.sleep(0.1)
            for order in manager.orders:
                print(f"{order.address} ({order.unit}):", flush=True)
                for done in order.history:
                    print(f"  {done.step}: {done.outcome} by {done.resource or '-'} ({done.skill or '-'}), "
                          f"{done.proposals} proposals, {done.refusals} refusals, {done.seconds:.1f} s"
                          f"{'; ' + done.detail if done.detail else ''}", flush=True)
            if args.order and not args.stay:
                return 0 if all(o.complete for o in manager.orders) else 1
            while True:
                await asyncio.sleep(3600)
        finally:
            await manager.stop()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="aaspire-mas", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--aas", required=True, help="the AAS server, e.g. http://localhost:8081")
    parser.add_argument("--line", default="lab", help="the line: the agents' keys are under aaspire/<line>/")
    parser.add_argument("--transport", choices=("zenoh", "inprocess"), default="zenoh",
                        help="zenoh: agents in other processes reach these; inprocess: every agent in this process")
    parser.add_argument("--listen", action="append", default=[],
                        help=f"a Zenoh endpoint to listen on (default {LISTEN} unless --connect is given)")
    parser.add_argument("--connect", action="append", default=[], help="a Zenoh endpoint to connect to")
    parser.add_argument("--router", action="store_true", help="--connect names the line's router: this process is its client")
    parser.add_argument("--executor", choices=("opcua", "dmp", "simulated"), default="opcua",
                        help="how skills run: over the module's OPC UA, through the AAS server and the DMP, or simulated")
    parser.add_argument("--every", type=float, default=5.0, help="seconds between reading the AAS server")
    parser.add_argument("--mqtt", help="the broker the AAS server publishes its events to (host:port): an agent starts "
                                       "as soon as its module's AAS is published")
    parser.add_argument("--no-reconfigure", action="store_true", help="never create a skill on a module")
    parser.add_argument("--order", nargs="*", default=[], help="products to order once the agents run: AAS idShort[:quantity]")
    parser.add_argument("--http", type=int, help="take orders over HTTP on this port as well (POST /orders, GET /orders)")
    parser.add_argument("--mongo", help="run the recorder here, the journal in this MongoDB (e.g. mongodb://localhost:27017)")
    parser.add_argument("--journal", action="store_true", help="publish the trace to a recorder in another process")
    parser.add_argument("--trace", help="write every agent's trace to this file as well (JSON lines)")
    parser.add_argument("--policy", help="the line's policy, a JSON file (mode, qualified, validated, approved, ranges)")
    parser.add_argument("--no-line-watch", action="store_true", help="another process's supervisor watches the line")
    parser.add_argument("--stay", action="store_true", help="keep running after the orders")
    args = parser.parse_args(argv)
    try:
        return run(main_async(args))
    except (KeyboardInterrupt, asyncio.CancelledError):
        return 0


if __name__ == "__main__":
    sys.exit(main())
