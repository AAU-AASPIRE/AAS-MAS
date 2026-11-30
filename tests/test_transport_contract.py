"""The transport's contract, the same for each implementation: two ends (in-process: one bus seen
twice; Zenoh: two sessions, as two processes) and what one sees of the other."""
import asyncio
import json

import pytest

from aaspire_mas.clock import SimClock, run
from aaspire_mas.keyexpr import concrete, intersects
from aaspire_mas.transport import DELETE, PUT
from aaspire_mas.transport.inprocess import InProcessTransport


class InProcess:
    clock = SimClock

    async def __aenter__(self):
        bus = InProcessTransport()
        return bus, bus

    async def __aexit__(self, *exc):
        pass


class Zenoh:
    """Two sessions, peer to peer over loopback TCP: one listens, the other connects."""
    clock = None

    async def __aenter__(self):
        from aaspire_mas.transport.zenoh import ZenohTransport
        endpoint = f"tcp/127.0.0.1:{free_port()}"
        self.ends = [ZenohTransport(line="test", listen=[endpoint]), ZenohTransport(line="test", connect=[endpoint])]
        for end in self.ends:
            await end.open()
        await asyncio.sleep(0.5)                              # connected
        return self.ends

    async def __aexit__(self, *exc):
        for end in self.ends:
            await end.close()


def free_port():
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


ENDS = {"inprocess": InProcess}
try:
    import zenoh                                                  # noqa: F401
    ENDS["zenoh"] = Zenoh
except ImportError:                                               # pragma: no cover
    pass
SETTLE = 0.3          # for a network's declarations to reach the other end; nothing in-process


def scenario(ends, body):
    async def main():
        async with ends() as (a, b):
            return await body(a, b)
    return run(main(), ends.clock() if ends.clock else None)


@pytest.fixture(params=sorted(ENDS))
def ends(request):
    return ENDS[request.param]


def test_key_expressions():
    assert intersects("cap/**/Filling/**", "cap/Joining/Filling/BottomUpFilling/filling")
    assert intersects("cap/**/Filling/**", "cap/Joining/Filling/filling")
    assert not intersects("cap/**/Filling/**", "cap/Joining/Stoppering/stopper")
    assert intersects("agent/*/inbox", "agent/filling/inbox") and not intersects("agent/*/inbox", "agent/a/b/inbox")
    assert intersects("cap/Filling/filling$*", "cap/Filling/filling2") and intersects("**", "a/b/c")
    assert not intersects("**", "@latest/x") and intersects("@latest/**", "@latest/x")
    assert concrete("agent/filling/inbox") and not concrete("agent/*/inbox")


def test_a_message_reaches_the_agents_inbox_only(ends):
    async def body(a, b):
        mine, other = await b.inbox("fillingmodule"), await b.inbox("stopperingmodule")
        await asyncio.sleep(SETTLE)
        for i in range(100):
            await a.send("fillingmodule", str(i).encode())
        got = [(await mine.get(5)).payload for _ in range(100)]
        late = await other.get(0.2)
        await mine.close(), await other.close()
        return got, late

    got, late = scenario(ends, body)
    assert got == [str(i).encode() for i in range(100)] and late is None       # all, in order


def test_a_query_reaches_every_server_whose_key_meets_it_until_the_timeout(ends):
    async def body(a, b):
        def server(name, delay=0.0, silent=False):
            async def handler(key, payload):
                await asyncio.sleep(delay)
                if not silent:
                    return json.dumps({"from": name, "asked": (payload or b"").decode()}).encode()
            return handler
        handles = [await a.serve(f"cap/Joining/Filling/filling{i}", server(f"filling{i}")) for i in range(3)]
        handles.append(await a.serve("cap/Joining/Filling/BottomUpFilling/slow", server("slow", delay=2.0)))
        handles.append(await a.serve("cap/Joining/Filling/silent", server("silent", silent=True)))
        handles.append(await a.serve("cap/Joining/Stoppering/stopper", server("stopper")))
        await asyncio.sleep(SETTLE)
        quick = await b.query("cap/**/Filling/**", b"2 mL", timeout=1.0)
        patient = await b.query("cap/**/Filling/**", None, timeout=4.0)
        nobody = await b.query("cap/**/Capping/**", None, timeout=1.0)
        for h in handles:
            await h.close()
        return quick, patient, nobody

    quick, patient, nobody = scenario(ends, body)
    answered = sorted(json.loads(s.payload)["from"] for s in quick)
    assert answered == ["filling0", "filling1", "filling2"]                 # the slow one missed the timeout
    assert {json.loads(s.payload)["asked"] for s in quick} == {"2 mL"}
    assert sorted(s.key for s in quick) == [f"cap/Joining/Filling/filling{i}" for i in range(3)]
    assert sorted(json.loads(s.payload)["from"] for s in patient) == ["filling0", "filling1", "filling2", "slow"]
    assert nobody == []


def test_liveliness_tells_who_comes_and_goes(ends):
    async def body(a, b):
        watch = await b.watch_alive("product-$*")
        token = await a.declare_alive("product-1")
        other = await a.declare_alive("resource-1")
        came = await watch.get(5)
        alive = await b.alive("product-1"), await b.alive("product-2")
        await token.close()
        went = await watch.get(5)
        after = await b.alive("product-1")
        await other.close(), await watch.close()
        return came, alive, went, after

    came, alive, went, after = scenario(ends, body)
    assert (came.key, came.kind) == ("product-1", PUT) and alive == (True, False)
    assert (went.key, went.kind) == ("product-1", DELETE) and after is False


def test_the_latest_value_kept_under_each_key(ends):
    async def body(a, b):
        for state in (b"Idle", b"Execute", b"Complete"):
            await a.publish("resource/filling/state", state, keep=True)
        await a.publish("resource/stoppering/state", b"Idle", keep=True)
        await a.publish("resource/capping/state", b"Execute")                       # not kept
        await asyncio.sleep(SETTLE)
        return sorted((s.key, s.payload) for s in await b.latest("resource/*/state"))

    assert scenario(ends, body) == [("resource/filling/state", b"Complete"), ("resource/stoppering/state", b"Idle")]


def test_a_subscription_with_wildcards(ends):
    async def body(a, b):
        events = await b.subscribe("events/**")
        await asyncio.sleep(SETTLE)
        await a.publish("events/Down/filling", b"1")
        await a.publish("resource/filling/state", b"x")
        await a.publish("events/Late/product-1", b"2")
        got = [await events.get(5), await events.get(5), await events.get(0.2)]
        await events.close()
        return got

    first, second, none = scenario(ends, body)
    assert (first.key, second.key, none) == ("events/Down/filling", "events/Late/product-1", None)
