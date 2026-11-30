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
            async def handler(request):
                await asyncio.sleep(delay)
                if not silent:
                    return json.dumps({"from": name, "asked": (request.payload or b"").decode(),
                                       "by": (request.attachment or {}).get("by")}).encode()
            return handler
        handles = [await a.serve(f"cap/Joining/Filling/filling{i}", server(f"filling{i}")) for i in range(3)]
        handles.append(await a.serve("cap/Joining/Filling/BottomUpFilling/slow", server("slow", delay=2.0)))
        handles.append(await a.serve("cap/Joining/Filling/silent", server("silent", silent=True)))
        handles.append(await a.serve("cap/Joining/Stoppering/stopper", server("stopper")))
        await asyncio.sleep(SETTLE)
        quick = await b.query("cap/**/Filling/**", b"2 mL", timeout=1.0, attachment={"by": "product-1"})
        patient = await b.query("cap/**/Filling/**", None, timeout=4.0)
        nobody = await b.query("cap/**/Capping/**", None, timeout=1.0)
        for h in handles:
            await h.close()
        return quick, patient, nobody

    quick, patient, nobody = scenario(ends, body)
    answered = sorted(json.loads(s.payload)["from"] for s in quick)
    assert answered == ["filling0", "filling1", "filling2"]                 # the slow one missed the timeout
    assert {json.loads(s.payload)["asked"] for s in quick} == {"2 mL"}
    assert {json.loads(s.payload)["by"] for s in quick} == {"product-1"}           # the attachment reached them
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


def test_send_says_whether_the_agent_is_there_and_carries_the_attachment(ends):
    async def body(a, b):
        inbox = await b.inbox("resource-1")
        await asyncio.sleep(SETTLE)
        there = await a.send("resource-1", b"call", attachment={"unit": "urn:uuid:1", "step": "Filling"})
        gone = await a.send("nobody", b"call")
        got = await inbox.get(5)
        await inbox.close()
        return there, gone, got

    there, gone, got = scenario(ends, body)
    assert (there, gone) == (True, False)
    assert got.payload == b"call" and got.attachment == {"unit": "urn:uuid:1", "step": "Filling"}
    assert got.timestamp                                                          # the publisher's clock


def test_a_late_subscriber_gets_the_history_kept_for_it(ends):
    async def body(a, b):
        for i in range(5):
            await a.publish("events/Down/filling", str(i).encode(), history=3)
        await asyncio.sleep(SETTLE)
        late = await b.subscribe("events/**", history=True)
        early = [await late.get(5) for _ in range(3)]
        await a.publish("events/Down/filling", b"5", history=3)
        after = await late.get(5)
        plain = await b.subscribe("events/**")
        nothing = await plain.get(0.3)
        await late.close(), await plain.close()
        return early, after, nothing

    early, after, nothing = scenario(ends, body)
    assert [s and s.payload for s in early] == [b"2", b"3", b"4"], early
    assert after is not None and after.payload == b"5" and nothing is None, (after, nothing)


def test_a_query_stream_gives_each_answer_as_it_comes_and_can_stop_early(ends):
    async def body(a, b):
        def server(name, delay):
            async def handler(request):
                await asyncio.sleep(delay)
                return name.encode()
            return handler
        handles = [await a.serve(f"cap/Filling/{name}", server(name, delay))
                   for name, delay in (("slow", 2.0), ("quick", 0.1), ("middle", 0.5))]
        await asyncio.sleep(SETTLE)
        order = [s.payload async for s in b.query_stream("cap/Filling/*", timeout=4.0)]
        first = None
        async for s in b.query_stream("cap/Filling/*", timeout=4.0):
            first = s.payload
            break                                                                   # the rest given up
        offered, nobody = await b.providers("cap/Filling/**"), await b.providers("cap/Capping/**")
        for h in handles:
            await h.close()
        return order, first, offered, nobody

    order, first, offered, nobody = scenario(ends, body)
    assert order == [b"quick", b"middle", b"slow"] and first == b"quick"
    assert (offered, nobody) == (True, False)


def test_who_is_alive_and_timestamps_that_only_go_forward(ends):
    async def body(a, b):
        tokens = [await a.declare_alive(n) for n in ("product-1", "product-2", "resource-1")]
        await asyncio.sleep(SETTLE)
        names = await b.alive_names("product-$*")
        stamps = [a.timestamp() for _ in range(3)]
        for t in tokens:
            await t.close()
        return names, stamps

    names, stamps = scenario(ends, body)
    assert names == ["product-1", "product-2"] and len(set(stamps)) == 3 and stamps == sorted(stamps)


def test_a_closed_subscription_ends_whoever_iterates_over_it(ends):
    async def body(a, b):
        subscription = await b.subscribe("events/**")
        got = []

        async def read():
            async for sample in subscription:
                got.append(sample.payload)
        reader = asyncio.ensure_future(read())
        await asyncio.sleep(SETTLE)
        await a.publish("events/x/y", b"1")
        await asyncio.sleep(SETTLE)
        await subscription.close()
        await asyncio.wait_for(reader, 5)
        return got, await subscription.get(0.1)

    got, after = scenario(ends, body)
    assert got == [b"1"] and after is None
