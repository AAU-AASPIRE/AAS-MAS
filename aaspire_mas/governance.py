"""People's orders to agents (mas-framework.md, section 8): pause, resume, stop, and what an agent's
kind adds (a resource taken out and put back, a unit quarantined). An order goes to the agent's
``control/<name>`` as a query, so whoever gives it learns at once whether it was carried out:

    {"action": "take out", "by": "operator", "why": "cleaning", "arguments": {}, "id": "..."}

The agent journals every order (kind ``control``: who, what, why) before it carries it out, and
refuses one that does not say who gives it and why. The web interface's gateway will give these
orders (signed, by role); until then this module, from a program or the command line:

    python -m aaspire_mas.governance capper-1 "take out" --by martin --why "cleaning" --connect tcp/localhost:7447
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys

from .message import new_id
from .transport import Transport

PAUSE, RESUME, STOP = "pause", "resume", "stop"
TAKE_OUT, PUT_BACK = "take out", "put back"                 # a resource agent's
QUARANTINE = "quarantine"                                   # a product agent's


async def order(transport: Transport, agent: str, action: str, by: str, why: str, seconds: float = 3.0,
                **arguments) -> dict:
    """Give ``agent`` an order; its answer (``accepted``, and ``why`` not), or ``accepted: False`` with
    why if nobody answered."""
    payload = json.dumps({"action": action, "by": by, "why": why, "arguments": arguments, "id": new_id()}).encode()
    for sample in await transport.query(f"control/{agent}", payload, seconds):
        try:
            return json.loads(sample.payload)
        except ValueError:
            continue
    return {"accepted": False, "agent": agent, "action": action, "why": f"{agent} did not answer"}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m aaspire_mas.governance", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("agent")
    parser.add_argument("action", help="pause, resume, stop, take out, put back, quarantine, ...")
    parser.add_argument("--by", required=True, help="who gives the order")
    parser.add_argument("--why", required=True, help="why (journaled with the order)")
    parser.add_argument("--line", default="lab")
    parser.add_argument("--connect", action="append", default=[], help="a Zenoh endpoint (the line's router)")
    args = parser.parse_args(argv)

    async def give() -> dict:
        from .transport.zenoh import ZenohTransport
        async with ZenohTransport(args.line, connect=args.connect, mode="client" if args.connect else "peer") as transport:
            return await order(transport, args.agent, args.action, args.by, args.why)
    answer = asyncio.run(give())
    print(json.dumps(answer, indent=2))
    return 0 if answer.get("accepted") else 1


if __name__ == "__main__":
    sys.exit(main())
