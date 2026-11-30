"""Time for the agents: the wall clock on the line, simulated time in tests and the discrete-event
simulation. Nothing in an agent reads ``time`` or sleeps on its own: it asks its clock.

Simulated time is the event loop's own: ``VirtualTimeLoop`` is an asyncio loop whose ``time()`` is a
number it moves itself. When nothing is ready to run it jumps to the next timer instead of waiting,
so ``asyncio.sleep``, ``wait_for`` and every timeout take no wall time, and an hour of a line runs
in a moment. Work handed to a thread (``asyncio.to_thread``) is waited for in wall time, with the
simulated time standing still, so a blocking call does not let timeouts fire around it.

    run(main(), SimClock())          # main() and everything it starts in simulated time
    run(main())                      # the wall clock

Simulated time is for agents that talk in-process; over a network (Zenoh) the clocks are the wall's.
"""
from __future__ import annotations

import asyncio
import selectors
import time
from typing import Awaitable, TypeVar

T = TypeVar("T")


class Clock:
    """What an agent asks of time."""

    def now(self) -> float:                                    # pragma: no cover (an interface)
        """Seconds since the epoch."""
        raise NotImplementedError

    def monotonic(self) -> float:                              # pragma: no cover (an interface)
        """Seconds that only go forward, for measuring how long something took."""
        raise NotImplementedError

    async def sleep(self, seconds: float) -> None:
        await asyncio.sleep(max(0.0, seconds))

    def deadline(self, seconds: float) -> float:
        """The time ``seconds`` from now (seconds since the epoch)."""
        return self.now() + seconds

    def left(self, deadline: float | None) -> float | None:
        """Seconds until ``deadline`` (none: no deadline), never below zero."""
        return None if deadline is None else max(0.0, deadline - self.now())


class WallClock(Clock):
    def now(self) -> float:
        return time.time()

    def monotonic(self) -> float:
        return time.monotonic()


class SimClock(Clock):
    """Simulated time: the ``VirtualTimeLoop``'s, counted from ``start`` (seconds since the epoch;
    default: when the clock is made)."""

    def __init__(self, start: float | None = None):
        self.start = time.time() if start is None else start
        self.loop: VirtualTimeLoop | None = None

    def monotonic(self) -> float:
        return self.loop.time() if self.loop is not None else 0.0

    def now(self) -> float:
        return self.start + self.monotonic()


WALL = WallClock()


class _Selector(selectors.DefaultSelector):
    """Looks for I/O without waiting; with nothing ready, moves the loop's time to its next timer
    instead of sleeping until then."""

    def __init__(self, loop: "VirtualTimeLoop"):
        super().__init__()
        self._loop = loop

    def select(self, timeout=None):
        ready = super().select(0)
        if ready or (timeout is not None and timeout <= 0):
            return ready
        if timeout is None or self._loop.in_threads:
            # Only I/O can wake the loop (nothing is scheduled), or a thread will answer (it wakes
            # the loop when it does): wait for it in wall time, the simulated time standing still.
            return super().select(None)
        self._loop.advance(timeout)
        return []


class VirtualTimeLoop(asyncio.SelectorEventLoop):
    """An event loop on simulated time (see the module's description)."""

    def __init__(self, clock: SimClock | None = None):
        self._now = 0.0
        self.in_threads = 0                       # work handed to threads, not answered yet
        self.clock = clock or SimClock()
        self.clock.loop = self
        super().__init__(_Selector(self))

    def time(self) -> float:
        return self._now

    def advance(self, seconds: float) -> None:
        self._now += seconds

    def run_in_executor(self, executor, func, *args):
        future = super().run_in_executor(executor, func, *args)
        self.in_threads += 1
        future.add_done_callback(self._answered)
        return future

    def _answered(self, _future) -> None:
        self.in_threads -= 1

    async def shutdown_default_executor(self, *args, **kwargs) -> None:
        # Python 3.12+ waits for the executor's threads with a timeout on this loop's (simulated) time,
        # which would pass at once: wait for them without one.
        await super().shutdown_default_executor()


def current() -> Clock:
    """The running loop's clock: simulated on a ``VirtualTimeLoop``, else the wall's."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return WALL
    return loop.clock if isinstance(loop, VirtualTimeLoop) else WALL


def run(main: Awaitable[T], clock: Clock | None = None) -> T:
    """Run ``main`` to its end on a new event loop: in simulated time with a ``SimClock``, else on
    the wall clock."""
    if isinstance(clock, SimClock):
        factory = lambda: VirtualTimeLoop(clock)              # noqa: E731
    else:
        factory = None
    with asyncio.Runner(loop_factory=factory) as runner:
        return runner.run(main)
