"""Agents, their behaviours and their conversations (mas-framework.md, 3.1).

An ``Agent`` has a name (one chunk of a key: its inbox is ``agent/<name>/inbox``), a lifecycle
(``start``: its inbox, its liveliness token, ``setup``, its behaviours; ``stop``), behaviours, and
conversations. A message that comes in goes to the conversation it belongs to if the agent has it
open, else to every behaviour whose filter it matches, else to ``unhandled``.

Behaviours are asyncio tasks: ``OneShot`` (``run`` once), ``Cyclic`` (``run`` until killed),
``Periodic`` (``run`` every ``period`` seconds on the agent's clock) and ``OnMessage`` (``handle`` each
message its filter lets through, one after the other). A filter is a ``Match`` on the frame
(``Match(type=CALL)``, ``Match(protocol=P, type=(A, B))``, combined with ``|`` and ``&``) or any
function of the message.

A ``Conversation`` is one exchange: its id, its messages in order, a deadline, the agents it still
awaits an answer from; ``answers()`` gives each answer until every awaited agent has answered or the
deadline has passed. ``with agent.conversation(deadline=...) as c:`` opens it and closes it after.

Everything an agent sends, receives and decides is traced (``aaspire_mas.trace``) with its correlation
ids: ``agent.context`` (batch, unit) and ``with agent.correlated(step=...)`` say what it is about, a
message received or a decision taken (``decide``) is the causation of what follows in the same task.
A message carries what it is about (``CARRIED``: batch, unit, product, step) beside its frame, so the
agent that handles it traces its work under the same unit: a resource agent's steps are in the unit's
history. A message to an agent that is not there is traced as undelivered, and a conversation stops
awaiting that agent's answer.

What an agent may do is the line's policy's (``aaspire_mas.policy``): ``permitted`` asks it, and a
refusal is traced with the rule that refused.

**Governance** (mas-framework.md, section 8): every agent serves ``control/<name>``, where people's
orders reach it (``aaspire_mas.governance``: pause, resume, stop, and what its kind adds in
``controls``, e.g. a resource taken out). An order names who gives it and why; one that does not is
refused, and every order is journaled (kind ``control``) before it is carried out, so an agent never
acts on an unjournaled order. A paused agent says so in its interface; what pausing means is its
kind's (``await agent.unpaused()`` where its work may wait).

**Starting** (``start``), in this order: the agent is registered and subscribes its inbox (a message
sent to it meanwhile waits there); it publishes its interface with the state ``starting``; its
start-up procedure runs (``prepare``: what must hold before it can do its work, e.g. its AAS read and
its module reached; ``NotReady`` says what does not, and the agent is not started); its behaviours and
servers are declared (``setup``); then it is **ready**: its liveliness token is declared (others now
see it), its interface is published with the state ``ready``, and its behaviours run. **Stopping**:
its interface says ``stopped`` before its token goes, so whoever watches tells a stop from a death.

**Its interface** (``interface()``, published at ``agent/<name>/interface``, kept for late readers):
its kind and version, this run, the protocols it speaks and in which role, the keys it serves,
subscribes to and publishes (``serve``, ``subscribe`` and ``publishes`` record them), its state, and
what its kind adds (``describe``: a resource agent its capabilities).

**A crash** is a one-shot, cyclic or periodic behaviour that ends with an error (a message whose
handling fails is not: the next one is handled). The agent is then ``crashed``, and whoever watches it
(``watchers``: its supervisor) is told.
"""
from __future__ import annotations

import asyncio
from contextlib import contextmanager
import contextvars
from contextvars import ContextVar
import logging
from typing import Any, AsyncIterator, Callable, Iterable

from . import clock as clocks
from . import runtime as runtimes
from .message import I40Message, new_id
from .trace import Chain
from .transport import check_name

log = logging.getLogger("aaspire_mas")

_cause: ContextVar[str | None] = ContextVar("aaspire_mas_cause", default=None)
_correlation: ContextVar[dict | None] = ContextVar("aaspire_mas_correlation", default=None)
CARRIED = ("batch", "unit", "product", "step")          # what a message's context carries to its receiver


def _fresh() -> contextvars.Context:
    """The current context (its runtime) with nothing of its trace: no unit, no causation."""
    context = contextvars.copy_context()
    context.run(_cause.set, None)
    context.run(_correlation.set, None)
    return context


def _carried(message: I40Message) -> dict:
    return {k: v for k, v in (message.context or {}).items() if k in CARRIED}


def _taking(message: I40Message, own: bool = True) -> None:
    """The task now handles ``message``: it is the causation of what follows, and what the message was
    about is what the task's trace is about (``own``: under what the task says itself)."""
    _cause.set(message.message_id)
    carried = _carried(message)
    if carried:
        _correlation.set({**carried, **(_correlation.get() or {})} if own else carried)

Filter = Callable[[I40Message], bool]


async def _get(queue: asyncio.Queue, timeout: float | None):
    """The next item, waiting up to ``timeout`` (none: for ever); None if none came."""
    try:
        return queue.get_nowait()
    except asyncio.QueueEmpty:
        pass
    if timeout is not None and timeout <= 0:
        return None
    try:
        return await asyncio.wait_for(queue.get(), timeout)
    except asyncio.TimeoutError:
        return None


class Match:
    """A filter on a message's frame: each field one value or a tuple of values it may have."""

    FIELDS = ("type", "protocol", "conversation", "sender", "receiver")

    def __init__(self, predicate: Filter | None = None, **fields):
        unknown = set(fields) - set(self.FIELDS)
        if unknown:
            raise ValueError(f"Match on {', '.join(self.FIELDS)}, not {', '.join(sorted(unknown))}")
        self._fields = {k: tuple(v) if isinstance(v, (tuple, list, set, frozenset)) else (v,) for k, v in fields.items()}
        self._predicate = predicate

    def __call__(self, message: I40Message) -> bool:
        if self._predicate is not None:
            return self._predicate(message)
        return all(getattr(message, k) in values for k, values in self._fields.items())

    def __or__(self, other: Filter) -> "Match":
        return Match(lambda m: self(m) or other(m))

    def __and__(self, other: Filter) -> "Match":
        return Match(lambda m: self(m) and other(m))


class NotReady(Exception):
    """An agent's start-up procedure found something that must hold first (its reason)."""


def NOTHING(message: I40Message) -> bool:
    """The filter of a behaviour that reads no messages (its mailbox stays empty)."""
    return False


class Behaviour:
    """What an agent does, as a task of its own. ``matches`` (on the class) or ``filter`` (given)
    says which messages come to its mailbox; none: every message no conversation takes. A behaviour
    that is ``critical`` crashes its agent when it ends with an error."""

    matches: Filter | None = None
    critical = True

    def __init__(self, filter: Filter | None = None):
        self.filter = filter if filter is not None else type(self).matches
        self.agent: Agent | None = None
        self.mailbox: asyncio.Queue[I40Message] = asyncio.Queue()
        self.error: BaseException | None = None
        self._task: asyncio.Task | None = None
        self._killed = False

    async def on_start(self) -> None:
        pass

    async def on_end(self) -> None:
        pass

    async def run(self) -> None:                       # pragma: no cover (an interface)
        raise NotImplementedError

    async def _main(self) -> None:                     # pragma: no cover (an interface)
        raise NotImplementedError

    async def send(self, message: I40Message) -> None:
        await self.agent.send(message)

    async def receive(self, timeout: float | None = None) -> I40Message | None:
        """The next message in this behaviour's mailbox within ``timeout`` seconds, else None."""
        message = await _get(self.mailbox, timeout)
        if message is not None:
            _taking(message)
        return message

    def kill(self) -> None:
        self._killed = True
        if self._task is not None and self._task is not asyncio.current_task():
            self._task.cancel()

    @property
    def killed(self) -> bool:
        return self._killed

    def done(self) -> bool:
        return self._task is not None and self._task.done()

    async def join(self, timeout: float | None = None) -> None:
        """Until the behaviour has ended."""
        await asyncio.wait_for(asyncio.shield(self._task), timeout)

    def _start(self) -> None:
        self._task = self.agent.spawn(self._life(), type(self).__name__, fresh=True)

    async def _life(self) -> None:
        try:
            await self.on_start()
            await self._main()
        except asyncio.CancelledError:
            raise
        except Exception as e:                       # noqa: BLE001 (traced; a critical one crashes the agent)
            self.error = e
            self.agent._failed(type(self).__name__, e)
            if self.critical:
                self.agent._crash(f"{type(self).__name__}: {type(e).__name__}: {e}")
        finally:
            try:
                await self.on_end()
            except Exception as e:                   # noqa: BLE001
                self.agent._failed(type(self).__name__, e)


class OneShot(Behaviour):
    async def _main(self) -> None:
        await self.run()


class Cyclic(Behaviour):
    async def _main(self) -> None:
        while not self._killed:
            await self.run()


class Periodic(Behaviour):
    """``run`` every ``period`` seconds of the agent's clock, from its start (no drift)."""

    def __init__(self, period: float, filter: Filter | None = None):
        super().__init__(filter)
        self.period = period

    async def _main(self) -> None:
        clock = self.agent.clock
        due = clock.monotonic()
        while not self._killed:
            await self.run()
            due += self.period
            await clock.sleep(due - clock.monotonic())


class OnMessage(Behaviour):
    """``handle`` each message that comes to it, one after the other. A message whose handling fails
    is traced, and the next one handled."""

    critical = False

    async def handle(self, message: I40Message) -> None:     # pragma: no cover (an interface)
        raise NotImplementedError

    async def _main(self) -> None:
        while not self._killed:
            message = await self.mailbox.get()
            _correlation.set(None)
            _taking(message, own=False)
            try:
                await self.handle(message)
            except Exception as e:                   # noqa: BLE001 (traced, the next message handled)
                self.agent._failed(type(self).__name__, e, message)


class Conversation:
    """One exchange (see the module's description)."""

    def __init__(self, agent: "Agent", id: str | None = None, deadline: float | None = None,
                 expect: Iterable[str] = ()):
        self.agent, self.id, self.deadline = agent, id or new_id(), deadline
        self.messages: list[I40Message] = []          # sent and received, in order
        self.awaiting: set[str] = set(expect)         # the agents whose answer is still awaited
        self.undelivered: set[str] = set()            # the agents a message did not reach (not there)
        self.ended: str | None = None                 # completed, deadline, closed
        self.correlation = dict(_correlation.get() or {})   # what it is about (a step): its messages' trace too
        self._queue: asyncio.Queue[I40Message] = asyncio.Queue()

    @property
    def reply_by(self) -> int | None:
        """The deadline as a frame's replyBy (ms since the epoch)."""
        return None if self.deadline is None else int(self.deadline * 1000)

    def expect(self, *agents: str) -> None:
        self.awaiting.update(agents)

    async def send(self, message: I40Message) -> bool:
        """Send ``message`` in this conversation; whether its receiver was there (if not, its answer
        is no longer awaited)."""
        message.conversation = self.id
        self.messages.append(message)
        delivered = await self.agent.send(message)
        if not delivered:
            self.undelivered.add(message.receiver)
            self.awaiting.discard(message.receiver)
        return delivered

    def _deliver(self, message: I40Message) -> None:
        self.messages.append(message)
        self.awaiting.discard(message.sender)
        self._queue.put_nowait(message)

    async def receive(self, timeout: float | None = None, types: Iterable[str] | None = None) -> I40Message | None:
        """The next message (of one of ``types``; others are passed over) within ``timeout`` seconds,
        or by the deadline; None if none came."""
        clock = self.agent.clock
        limit = clock.left(self.deadline) if timeout is None else timeout
        end = None if limit is None else clock.monotonic() + limit
        wanted = None if types is None else set(types)
        while True:
            message = await _get(self._queue, None if end is None else end - clock.monotonic())
            if message is None:
                return None
            if wanted is None or message.type in wanted:
                _taking(message)
                return message

    async def answers(self, types: Iterable[str] | None = None) -> AsyncIterator[I40Message]:
        """Each answer until every awaited agent has answered or the deadline has passed."""
        while self.awaiting or not self._queue.empty():
            message = await self.receive(types=types)
            if message is None:
                self.ended = "deadline"
                return
            yield message
        self.ended = "completed"

    def close(self, reason: str = "closed") -> None:
        if self.agent.conversations.pop(self.id, None) is not None:
            self.ended = self.ended or reason
            self.agent.trace("conversation", conversation=self.id, event="ended", reason=self.ended,
                             messages=len(self.messages), awaiting=sorted(self.awaiting))

    def __enter__(self) -> "Conversation":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


STARTING, READY, STOPPED, CRASHED = "starting", "ready", "stopped", "crashed"
RESERVED = frozenset({"time", "hlc", "agent", "version", "kind", "run", "seq", "prev", "hash"})   # a trace entry's own


class Agent:
    """An agent (see the module's description). ``prepare`` is its start-up procedure, ``setup`` adds
    its behaviours and servers, ``describe`` adds to its interface."""

    version = "0.1"
    kind = "agent"
    protocols: tuple[tuple[str, str], ...] = ()        # (protocol id, role) it speaks
    controls: tuple[str, ...] = ("pause", "resume", "stop")   # the orders it takes on control/<name>

    def __init__(self, address: str, runtime: runtimes.Runtime | None = None):
        self.address = check_name(address)
        self._runtime = runtime
        self.behaviours: list[Behaviour] = []
        self.conversations: dict[str, Conversation] = {}
        self.context: dict[str, Any] = {}             # what its trace is about: batch, unit, ...
        self.running = False
        self._tasks: set[asyncio.Task] = set()
        self._inbox = self._token = None
        self._chain = Chain()
        self.lifecycle = "created"
        self.crashed: str | None = None                # why, if it crashed
        self.watchers: list = []                       # called with (agent, why) when it crashes
        self._serves: list[str] = []
        self._subscribes: list[str] = []
        self._publishes: list[str] = []
        self._handles: list = []                       # servers and subscriptions, closed at stop
        self._stop_asked = False
        self.paused = False                            # by a person's order (control/<name>)
        self._resumed = asyncio.Event()
        self._resumed.set()

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.address}>"

    @property
    def runtime(self) -> runtimes.Runtime:
        if self._runtime is None:
            self._runtime = runtimes.current()
        return self._runtime

    @property
    def clock(self) -> clocks.Clock:
        try:
            return self.runtime.clock
        except LookupError:                           # made outside a runtime
            return clocks.current()

    async def prepare(self) -> None:
        """The start-up procedure: what must hold before the agent can work (NotReady if not)."""

    async def setup(self) -> None:
        """Add the behaviours (``add_behaviour``) and servers (``serve``)."""

    def describe(self) -> dict:
        """What this kind of agent adds to its interface."""
        return {}

    def interface(self) -> dict:
        return {"name": self.address, "kind": self.kind, "version": self.version, "run": self._chain.run,
                "state": self.lifecycle, "line": self.runtime.transport.line,
                "protocols": [{"protocol": p, "role": r} for p, r in self.protocols],
                "inbox": self.runtime.transport.inbox_key(self.address),
                "serves": list(self._serves), "subscribes": list(self._subscribes), "publishes": list(self._publishes),
                "controls": list(self.controls), "paused": self.paused, **self.describe()}

    async def _announce(self, state: str) -> None:
        import json
        self.lifecycle = state
        await self.runtime.transport.publish(f"agent/{self.address}/interface", json.dumps(self.interface()).encode(),
                                             keep=True, history=1)

    async def serve(self, key: str, handler) -> None:
        """Serve queries under ``key`` (in the interface; closed when the agent stops)."""
        self._handles.append(await self.runtime.transport.serve(key, handler))
        self._serves.append(key)

    async def subscribe(self, key: str, history: bool = False):
        """A subscription (in the interface; closed when the agent stops)."""
        found = await self.runtime.transport.subscribe(key, history)
        self._handles.append(found)
        self._subscribes.append(key)
        return found

    def publishes(self, *keys: str) -> None:
        """Say in the interface which keys this agent publishes."""
        self._publishes += [k for k in keys if k not in self._publishes]

    async def start(self) -> None:
        # Started with nothing of the starter's trace: its unit and causation are not the new agent's.
        await asyncio.get_running_loop().create_task(self._starting(), context=_fresh())

    async def _starting(self) -> None:
        runtime = self.runtime
        if self.address in runtime.agents:
            raise ValueError(f"an agent {self.address} runs already")
        runtime.agents[self.address] = self
        self._chain = Chain()                                # a new run: its own chain
        self.crashed = None
        self._stop_asked = False
        self._inbox = await runtime.transport.inbox(self.address)
        self.publishes(f"agent/{self.address}/interface")
        await self._announce(STARTING)
        self.trace("lifecycle", event="starting")
        try:
            await self.prepare()
            if self._stop_asked:
                raise NotReady("stopped while it started")
            self.running = True
            await self.setup()
            await self.serve(f"control/{self.address}", self._order)
            self._token = await runtime.transport.declare_alive(self.address)
        except BaseException as e:                       # not ready, failed, or cancelled: nothing left behind
            self.running = False
            self.trace("lifecycle", event="not ready", why=f"{type(e).__name__}: {e}")
            await self._abandon()
            raise
        await self._announce(READY)
        self.trace("lifecycle", event="started")
        self.spawn(self._read(), "inbox", fresh=True)
        for behaviour in self.behaviours:
            if behaviour._task is None:
                behaviour._start()

    async def _abandon(self) -> None:
        """A start given up: what it spawned cancelled, what it declared taken back, its interface stopped."""
        tasks = [t for t in self._tasks if t is not asyncio.current_task()]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await self._closed()
        if self._token is not None:
            await self._token.close()
            self._token = None
        await self._announce(STOPPED)
        self.runtime.agents.pop(self.address, None)

    async def _closed(self) -> None:
        for handle in reversed(self._handles):
            await handle.close()
        self._handles.clear()
        if self._inbox is not None:
            await self._inbox.close()

    def _crash(self, why: str) -> None:
        if self.crashed is None and self.running:
            self.crashed = why
            self.lifecycle = CRASHED
            self.trace("lifecycle", event="crashed", why=why)
            for watcher in list(self.watchers):
                watcher(self, why)

    async def stop(self) -> None:
        if not self.running:
            self._stop_asked = True                      # while it starts: it does not become ready
            return
        self.running = False
        me = asyncio.current_task()
        tasks = [t for t in self._tasks if t is not me]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        for conversation in list(self.conversations.values()):
            conversation.close("stopped")
        await self._closed()
        await self._announce(CRASHED if self.crashed else STOPPED)
        if self._token is not None:
            await self._token.close()
        self.trace("lifecycle", event="stopped", **({"crashed": self.crashed} if self.crashed else {}))
        self.runtime.agents.pop(self.address, None)

    def add_behaviour(self, behaviour: Behaviour, filter: Filter | None = None) -> Behaviour:
        if filter is not None:
            behaviour.filter = filter
        behaviour.agent = self
        self.behaviours.append(behaviour)
        if self.running:
            behaviour._start()
        return behaviour

    def spawn(self, coroutine, name: str | None = None, fresh: bool = False) -> asyncio.Task:
        """A task of this agent's, cancelled when it stops; its failure is traced. It inherits what the
        spawning task's trace is about (its unit, its causation), unless ``fresh`` (the agent's own
        behaviours and its inbox start with nothing of whoever started the agent)."""
        task = asyncio.get_running_loop().create_task(coroutine, name=f"{self.address}:{name or 'task'}",
                                                      context=_fresh() if fresh else None)
        self._tasks.add(task)
        task.add_done_callback(self._ended)
        return task

    def _ended(self, task: asyncio.Task) -> None:
        self._tasks.discard(task)
        if not task.cancelled() and task.exception() is not None:
            self._failed(task.get_name(), task.exception())

    def _failed(self, where: str, error: BaseException, message: I40Message | None = None) -> None:
        log.error("%s: %s failed: %r", self.address, where, error, exc_info=error)
        self.trace("error", message, where=where, error=f"{type(error).__name__}: {error}")

    def conversation(self, id: str | None = None, deadline: float | None = None,
                     expect: Iterable[str] = ()) -> Conversation:
        """Open a conversation: the messages of its id come to it until it is closed."""
        found = Conversation(self, id, deadline, expect)
        self.conversations[found.id] = found
        return found

    async def send(self, message: I40Message) -> bool:
        """Send ``message`` to its receiver; whether the receiver was there to take it."""
        if not message.sender:
            message.sender = self.address
        about = {k: v for k, v in {**self.context, **(_correlation.get() or {})}.items() if k in CARRIED}
        message.context = about
        delivered = await self.runtime.transport.send(message.receiver, message.to_bytes(),
                                                     attachment={"context": about, "causation": _cause.get()})
        self.trace("sent", message, **({} if delivered else {"delivered": False}))
        return delivered

    async def ask(self, key: str, message: I40Message, seconds: float):
        """``message`` as a query to every agent serving a key that meets ``key`` (its receiver is the
        key); each answer, as it comes, until all have answered or ``seconds`` have passed."""
        message.sender = message.sender or self.address
        about = {k: v for k, v in {**self.context, **(_correlation.get() or {})}.items() if k in CARRIED}
        message.context = about
        self.trace("sent", message, key=key)
        async for sample in self.runtime.transport.query_stream(
                key, message.to_bytes(), seconds, attachment={"context": about, "causation": _cause.get()}):
            try:
                answer = I40Message.from_json(sample.payload)
            except (ValueError, KeyError, TypeError, IndexError) as e:
                self.trace("error", where="ask", error=f"not an I4.0 message from {sample.key}: {e}")
                continue
            answer.context = dict(about)
            self.trace("received", answer, **_carried(answer))
            yield answer

    async def answer_requests(self, key: str, answer) -> None:
        """Serve ``key``: each request is an I4.0 message, handed to ``answer(message)``, whose message
        (or None) is the reply; both traced under what the request was about."""
        async def handler(request):
            try:
                message = I40Message.from_json(request.payload or b"")
            except (ValueError, KeyError, TypeError, IndexError):
                return None
            carried = (request.attachment or {}).get("context")
            message.context = dict(carried) if isinstance(carried, dict) else {}
            message.receiver = self.address              # asked by key: received by this agent, answered from it
            _correlation.set(None)
            _taking(message, own=False)
            self.trace("received", message, **_carried(message), key=key)
            try:
                reply = await answer(message)
            except Exception as e:                       # noqa: BLE001 (traced, nothing answered)
                self._failed(f"answering {key}", e, message)
                return None
            if reply is None:
                return None
            reply.context = message.context
            self.trace("sent", reply, key=key)
            return reply.to_bytes()

        async def in_agent(request):                    # in a context of the agent's, not the transport's
            return await asyncio.get_running_loop().create_task(handler(request), context=_fresh())
        await self.serve(key, in_agent)

    async def _read(self) -> None:
        async for sample in self._inbox:
            try:
                message = I40Message.from_json(sample.payload)
            except (ValueError, KeyError, TypeError, IndexError) as e:
                self.trace("error", where="inbox", error=f"not an I4.0 message: {e}")
                continue
            carried = (sample.attachment or {}).get("context")
            message.context = dict(carried) if isinstance(carried, dict) else {}
            self._dispatch(message)

    def _dispatch(self, message: I40Message) -> None:
        conversation = self.conversations.get(message.conversation)
        if conversation is not None:
            self.trace("received", message, **{**_carried(message), **conversation.correlation})
            conversation._deliver(message)
            return
        self.trace("received", message, **_carried(message))
        taken = False
        for behaviour in self.behaviours:
            if behaviour.filter is None or behaviour.filter(message):
                behaviour.mailbox.put_nowait(message)
                taken = True
        if not taken:
            self.unhandled(message)

    def unhandled(self, message: I40Message) -> None:
        """A message no conversation and no behaviour takes."""
        self.trace("lifecycle", message, event="unhandled")

    # Governance ---------------------------------------------------------------------------------------

    async def _order(self, request) -> bytes:
        """A person's order on ``control/<name>``: checked, journaled, carried out; the answer says so."""
        import json
        try:
            order = json.loads(request.payload or b"")
            action, by, why = str(order["action"]), str(order.get("by") or ""), str(order.get("why") or "")
            arguments = dict(order.get("arguments") or {})
        except (ValueError, KeyError, TypeError, AttributeError):
            return json.dumps({"accepted": False, "why": "not an order: {action, by, why, arguments}"}).encode()
        refused = None
        if not by or not why:
            refused = "an order names who gives it (by) and why"
        elif action not in self.controls:
            refused = f"{self.kind} agents take {', '.join(self.controls)}, not {action!r}"
        self.trace("control", action=action, by=by, why=why, order=str(order.get("id") or ""),
                   accepted=refused is None, **({"refused": refused} if refused else {}),
                   **{k: v for k, v in arguments.items() if isinstance(v, (str, int, float, bool))})
        if refused is None:
            try:
                refused = await self.control(action, arguments)
            except Exception as e:                       # noqa: BLE001 (the person is told)
                refused = f"{type(e).__name__}: {e}"
                self._failed(f"control {action}", e)
        return json.dumps({"accepted": refused is None, "agent": self.address, "action": action,
                           "paused": self.paused, "state": self.lifecycle,
                           **({"why": refused} if refused else {})}).encode()

    async def control(self, action: str, arguments: dict) -> str | None:
        """Carry out an order (already journaled); None, or why it could not be. A kind that adds
        orders to ``controls`` carries them out here and leaves the rest to this one."""
        if action == "pause":
            self.paused = True
            self._resumed.clear()
        elif action == "resume":
            self.paused = False
            self._resumed.set()
        elif action == "stop":
            self.spawn(self._stop_soon(), "stop")         # after the answer has gone
            return None
        else:
            return f"{action!r} is not carried out by {type(self).__name__}"
        await self._announce(self.lifecycle)
        return None

    async def _stop_soon(self) -> None:
        await asyncio.sleep(0)
        await asyncio.shield(asyncio.get_running_loop().create_task(self.stop()))

    async def unpaused(self) -> None:
        """Until no order holds the agent paused."""
        await self._resumed.wait()

    def permitted(self, action: str, **facts) -> str | None:
        """None if the line's policy lets this agent do ``action`` (with ``facts``), else the rule that
        refuses it (traced)."""
        try:
            policy = self.runtime.policy
        except LookupError:
            return None
        refused = policy.check(self, action, facts)
        if refused:
            self.trace("policy", action=action, refused=refused, mode=policy.mode,
                       **{k: v for k, v in facts.items() if isinstance(v, (str, int, float, bool))})
        return refused

    def decide(self, what: str, chosen: Any, alternatives: Iterable[Any] = (), criteria: str | None = None,
               inputs: Iterable[str] = (), **fields) -> str:
        """Record a decision (what, the choice, the alternatives it was chosen from, by which criteria,
        on which inputs: message ids); it is the causation of what this task does next. Its id."""
        decision = new_id()
        self.trace("decision", decision=decision, what=what, chosen=chosen, alternatives=list(alternatives),
                   criteria=criteria, inputs=list(inputs), **fields)
        _cause.set(decision)
        return decision

    @contextmanager
    def correlated(self, **fields):
        """What the trace of this task is about meanwhile (a step, ...), beside ``context``."""
        token = _correlation.set({**(_correlation.get() or {}), **fields})
        try:
            yield
        finally:
            _correlation.reset(token)

    def trace(self, kind: str, message: I40Message | None = None, **fields) -> None:
        try:
            runtime = self.runtime
        except LookupError:
            return
        entry = {"time": self.clock.now(), "hlc": runtime.transport.timestamp(), "agent": self.address,
                 "version": self.version, "kind": kind, **self.context, **(_correlation.get() or {})}
        if kind in ("sent", "decision", "error", "lifecycle", "conversation"):
            entry["causation"] = _cause.get()
        if message is not None:
            entry.update(conversation=message.conversation, message_id=message.message_id,
                         in_reply_to=message.reply_to, message=message.to_dict())
        # A field never overwrites what the entry is (whose, which run, where in its chain): an event
        # about another agent says so as ``about_agent``.
        entry.update({f"about_{k}" if k in RESERVED else k: v for k, v in fields.items()})
        runtime.tracer.record(self._chain.link(entry))
