"""Agents on the runtime, in-process and in simulated time: behaviours and their filters,
conversations that end by completion or deadline, liveliness, and the trace with its correlation ids,
causation chains and hash chains."""
import asyncio

import pytest

from aaspire_mas.agent import Agent, Match, OnMessage, OneShot, Periodic
from aaspire_mas.clock import SimClock, run
from aaspire_mas.message import I40Message, new_id
from aaspire_mas.runtime import Runtime
from aaspire_mas.trace import MemoryTracer, verify

ASK, ANSWER, IGNORED = "ask", "answer", "other"


class Answerer(Agent):
    """Answers every ``ask`` after ``delay`` seconds (none: never), and counts the others."""

    def __init__(self, address, delay=0.0):
        super().__init__(address)
        self.delay, self.others = delay, []

    async def setup(self):
        agent = self

        class Answer(OnMessage):
            matches = Match(type=ASK)

            async def handle(self, message):
                if agent.delay is None:
                    return
                await agent.clock.sleep(agent.delay)
                await self.send(message.answer(ANSWER, [{"idShort": "From", "value": agent.address}]))

        class Others(OnMessage):
            matches = Match(type=IGNORED)

            async def handle(self, message):
                agent.others.append(message.type)

        self.add_behaviour(Answer())
        self.add_behaviour(Others())


class Asker(Agent):
    def __init__(self, address, to, seconds):
        super().__init__(address)
        self.to, self.seconds, self.got, self.ended, self.took = to, seconds, [], None, None
        self.done = asyncio.Event()

    async def setup(self):
        agent = self

        class Ask(OneShot):
            async def run(self):
                started = agent.clock.monotonic()
                with agent.conversation(deadline=agent.clock.deadline(agent.seconds), expect=agent.to) as c:
                    for to in agent.to:
                        await c.send(I40Message(ASK, agent.address, to, c.id, reply_by=c.reply_by))
                    async for answer in c.answers(types=(ANSWER,)):
                        agent.got.append(answer.sender)
                    agent.ended = c.ended
                agent.took = agent.clock.monotonic() - started
                agent.done.set()

        self.add_behaviour(Ask())


def ask(delays: dict, seconds: float):
    async def main():
        async with Runtime(tracer=MemoryTracer()) as runtime:
            answerers = [Answerer(name, delay) for name, delay in delays.items()]
            for a in answerers:
                await a.start()
            asker = Asker("asker", list(delays), seconds)
            await asker.start()
            await asker.done.wait()
            return asker, runtime.tracer
    return run(main(), SimClock())


def test_a_conversation_ends_when_every_awaited_agent_has_answered():
    asker, _ = ask({"a": 1.0, "b": 2.0, "c": 3.0}, seconds=10)
    assert asker.got == ["a", "b", "c"] and asker.ended == "completed" and asker.took == 3.0


def test_a_conversation_ends_at_its_deadline_without_the_late_answers():
    asker, _ = ask({"a": 1.0, "b": 20.0, "c": None}, seconds=10)
    assert asker.got == ["a"] and asker.ended == "deadline" and asker.took == 10.0


def test_a_message_goes_to_the_behaviours_whose_filter_it_matches():
    async def main():
        async with Runtime():
            answerer = Answerer("a")
            await answerer.start()
            sender = Agent("s")
            await sender.start()
            for kind in (IGNORED, "nobody's", IGNORED):
                await sender.send(I40Message(kind, "s", "a", new_id()))
            await asyncio.sleep(0.1)
            return answerer.others
    assert run(main(), SimClock()) == [IGNORED, IGNORED]


def test_liveliness_follows_the_agents_life():
    async def main():
        async with Runtime() as runtime:
            watch = await runtime.transport.watch_alive("**")
            agent = Agent("resource-1")
            await agent.start()
            came = await watch.get(1)
            await agent.stop()
            went = await watch.get(1)
            return came, went, await runtime.transport.alive("resource-1")
    came, went, alive = run(main(), SimClock())
    assert (came.key, came.kind, went.kind, alive) == ("resource-1", "put", "delete", False)


def test_a_periodic_behaviour_runs_on_the_agents_clock():
    async def main():
        async with Runtime():
            agent, ticks = Agent("ticker"), []
            started = None

            class Tick(Periodic):
                async def run(self):
                    ticks.append(agent.clock.monotonic() - started)

            started = agent.clock.monotonic()
            agent.add_behaviour(Tick(5.0))
            await agent.start()
            await agent.clock.sleep(21)
            return ticks
    assert run(main(), SimClock()) == [0.0, 5.0, 10.0, 15.0, 20.0]


def test_every_message_and_decision_is_traced_with_its_causation_and_chained():
    async def main():
        async with Runtime(tracer=MemoryTracer()) as runtime:
            answerer = Answerer("a", 1.0)
            await answerer.start()
            agent = Agent("unit-agent")
            agent.context.update(unit="urn:uuid:1234", batch="batch-1")
            await agent.start()

            class Work(OneShot):
                async def run(self):
                    with agent.correlated(step="Filling"):
                        with agent.conversation(deadline=agent.clock.deadline(5), expect=["a"]) as c:
                            await c.send(I40Message(ASK, agent.address, "a", c.id))
                            answer = await c.receive(types=(ANSWER,))
                            agent.decide("resource for Filling", "a", alternatives=[{"resource": "a", "score": 1}],
                                         criteria="first answer", inputs=[answer.message_id])
                            await c.send(I40Message(IGNORED, agent.address, "a", c.id))

            work = agent.add_behaviour(Work())
            await work.join()
            return runtime.tracer
    tracer = run(main(), SimClock())
    history = tracer.where(unit="urn:uuid:1234")                 # one unit's history: one query
    # The answerer's handling of the unit's messages is in it: the context travelled with them.
    assert [(e["agent"], e["kind"], e.get("step")) for e in history if e["agent"] == "a"] == [
        ("a", "received", "Filling"), ("a", "sent", "Filling"), ("a", "received", "Filling")]
    mine = [e for e in history if e["agent"] == "unit-agent"]
    assert all(e["hlc"] for e in history) and [e["hlc"] for e in mine] == sorted(e["hlc"] for e in mine)
    assert [e["kind"] for e in mine] == ["lifecycle", "lifecycle", "sent", "received", "decision", "sent", "conversation", "lifecycle"]
    assert all(e["batch"] == "batch-1" for e in mine) and [e.get("step") for e in mine] == [None, None] + ["Filling"] * 5 + [None]
    assert (mine[6]["reason"], mine[6]["messages"], mine[-1]["event"]) == ("closed", 3, "stopped")
    last = mine[5]
    assert [e["kind"] for e in tracer.causes(last)] == ["sent", "decision", "received"]   # why it was sent
    assert tracer.causes(last)[-1]["message"]["frame"]["sender"]["identification"]["id"] == "a"
    # The answerer's answer was caused by the ask it received.
    answered = tracer.where(agent="a", kind="sent")[0]
    assert answered["causation"] == mine[2]["message_id"]
    assert verify(tracer.entries)
    tampered = [dict(e) for e in tracer.entries]
    tampered[3]["chosen"] = "someone else"
    assert not verify(tampered) and not verify(tracer.entries[:2] + tracer.entries[3:])


def test_a_failing_handler_is_traced_and_the_next_message_handled():
    async def main():
        async with Runtime(tracer=MemoryTracer()) as runtime:
            agent, handled = Agent("fragile"), []

            class Fragile(OnMessage):
                async def handle(self, message):
                    if message.type == "bad":
                        raise RuntimeError("cannot")
                    handled.append(message.type)

            agent.add_behaviour(Fragile())
            await agent.start()
            sender = Agent("s")
            await sender.start()
            for kind in ("bad", "good"):
                await sender.send(I40Message(kind, "s", "fragile", new_id()))
            await asyncio.sleep(0.1)
            return handled, runtime.tracer.where(agent="fragile", kind="error")
    handled, errors = run(main(), SimClock())
    assert handled == ["good"] and errors[0]["error"] == "RuntimeError: cannot" and errors[0]["where"] == "Fragile"


def test_names_are_one_key_chunk():
    with pytest.raises(ValueError):
        Agent("filling@localhost")


def test_a_message_to_an_agent_that_is_not_there_is_not_awaited():
    async def main():
        async with Runtime(tracer=MemoryTracer()) as runtime:
            await Answerer("a", 1.0).start()
            agent = Agent("asker")
            await agent.start()
            with agent.conversation(deadline=agent.clock.deadline(60), expect=["a", "gone"]) as c:
                for to in ("a", "gone"):
                    await c.send(I40Message(ASK, "asker", to, c.id))
                got = [m.sender async for m in c.answers()]
            return got, c.undelivered, c.ended, agent.clock.monotonic(), runtime.tracer
    got, undelivered, ended, took, tracer = run(main(), SimClock())
    assert (got, undelivered, ended) == (["a"], {"gone"}, "completed") and took < 60   # not the deadline
    assert tracer.where(agent="asker", kind="sent", delivered=False)[0]["message"]["frame"]["receiver"]["identification"]["id"] == "gone"


def test_the_policy_refuses_and_says_by_which_rule():
    from aaspire_mas.policy import GMP, Policy

    async def main():
        policy = Policy(mode=GMP, qualified={"FillingModuleAAS"}, validated={("FillingModuleAAS", "Dispensing")},
                        ranges={("FillingModuleAAS", "Dispensing", "Volume"): (0.5, 3.0)})
        async with Runtime(tracer=MemoryTracer(), policy=policy) as runtime:
            agent = Agent("filling")
            await agent.start()
            return [agent.permitted("run", resource="FillingModuleAAS", skill="Dispensing", arguments={"Volume": 2.0}),
                    agent.permitted("run", resource="FillingModuleAAS", skill="Dispensing", arguments={"Volume": 5.0}),
                    agent.permitted("offer", resource="FillingModuleAAS", skill="BottomUpFilling", built=False),
                    agent.permitted("offer", resource="StopperingModuleAAS", skill="Stoppering", built=True)], runtime.tracer
    answers, tracer = run(main(), SimClock())
    assert answers[0] is None and "outside its validated range" in answers[1]
    assert "not approved" in answers[2] and "not a qualified resource" in answers[3]
    assert len(tracer.where(kind="policy")) == 3


def test_an_agent_is_ready_only_after_its_start_up_procedure_and_says_so_in_its_interface():
    import json
    from aaspire_mas.agent import NotReady

    class Module(Agent):
        kind = "resource"
        protocols = (("bidding", "serviceProvider"),)

        def __init__(self, address, reachable):
            super().__init__(address)
            self.reachable = reachable

        async def prepare(self):
            if not self.reachable:
                raise NotReady("its module does not answer")

        async def setup(self):
            async def quote(request):
                return b"{}"
            await self.serve(f"cap/Filling/{self.address}", quote)

        def describe(self):
            return {"capabilities": ["Filling"]}

    async def main():
        async with Runtime(tracer=MemoryTracer()) as runtime:
            transport = runtime.transport
            try:
                await Module("down", False).start()
            except NotReady as e:
                refused = str(e)
            up = Module("up", True)
            await up.start()
            interfaces = {json.loads(s.payload)["name"]: json.loads(s.payload) for s in await transport.latest("agent/*/interface")}
            alive = await transport.alive_names()
            served = await transport.providers("cap/**/Filling/**")
            await up.stop()
            after = json.loads((await transport.latest("agent/up/interface"))[0].payload)["state"]
            return refused, interfaces, alive, served, after, runtime.tracer
    refused, interfaces, alive, served, after, tracer = run(main(), SimClock())
    assert refused == "its module does not answer" and alive == ["up"] and served
    assert interfaces["down"]["state"] == "stopped" and interfaces["up"]["state"] == "ready"
    up = interfaces["up"]
    assert (up["kind"], up["serves"], up["capabilities"], up["inbox"]) == ("resource", ["cap/Filling/up", "control/up"], ["Filling"], "agent/up/inbox")
    assert up["protocols"] == [{"protocol": "bidding", "role": "serviceProvider"}] and after == "stopped"
    assert [e["event"] for e in tracer.where(agent="down", kind="lifecycle")] == ["starting", "not ready"]


def test_a_crashed_agent_tells_its_watchers():
    async def main():
        async with Runtime(tracer=MemoryTracer()):
            agent, told = Agent("fragile"), []

            class Work(OneShot):
                async def run(self):
                    raise RuntimeError("broke")

            agent.watchers.append(lambda a, why: told.append((a.address, why)))
            agent.add_behaviour(Work())
            await agent.start()
            await asyncio.sleep(0.1)
            return told, agent.lifecycle
    told, state = run(main(), SimClock())
    assert told == [("fragile", "Work: RuntimeError: broke")] and state == "crashed"


def test_an_agent_takes_peoples_orders_journaled_with_who_and_why():
    from aaspire_mas.governance import order
    import json

    async def main():
        async with Runtime(tracer=MemoryTracer()) as runtime:
            agent = Agent("worker")
            await agent.start()
            transport = runtime.transport
            answers = [await order(transport, "worker", "pause", "operator", "a look at it"),
                       await order(transport, "worker", "resume", "operator", ""),
                       await order(transport, "worker", "explode", "operator", "why not")]
            interface = json.loads((await transport.latest("agent/worker/interface"))[0].payload)
            stopped = await order(transport, "worker", "stop", "operator", "done for today")
            await asyncio.sleep(0.1)
            return answers, interface, stopped, agent, runtime.tracer
    answers, interface, stopped, agent, tracer = run(main(), SimClock())
    assert answers[0]["accepted"] and answers[0]["paused"]
    assert not answers[1]["accepted"] and "why" in answers[1]["why"]
    assert not answers[2]["accepted"] and "explode" in answers[2]["why"]
    assert interface["paused"] and "control/worker" in interface["serves"] and interface["controls"] == ["pause", "resume", "stop"]
    assert stopped["accepted"] and not agent.running and agent.lifecycle == "stopped"
    assert [(e["action"], e["accepted"]) for e in tracer.where(agent="worker", kind="control")] == [
        ("pause", True), ("resume", False), ("explode", False), ("stop", True)]
