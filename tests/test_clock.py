"""The clock: simulated time runs timers without waiting for them, keeps their order, and stands
still while a thread works; the wall clock is the wall's."""
import asyncio
import time

from aaspire_mas import clock
from aaspire_mas.clock import SimClock, WallClock, run


def test_an_hour_of_simulated_time_takes_no_time():
    async def main():
        c = clock.current()
        started = c.now()
        await c.sleep(3600)
        return c, c.now() - started

    wall = time.monotonic()
    found, passed = run(main(), SimClock(start=1_800_000_000.0))
    assert isinstance(found, SimClock) and passed == 3600
    assert time.monotonic() - wall < 2


def test_timers_end_in_their_order_and_timeouts_fire_in_simulated_time():
    async def main():
        c, ended = clock.current(), []

        async def after(name, seconds):
            await c.sleep(seconds)
            ended.append((name, c.monotonic()))

        await asyncio.gather(after("c", 30), after("a", 10), after("b", 20))
        try:
            await asyncio.wait_for(asyncio.Event().wait(), 600)       # nobody sets it
        except asyncio.TimeoutError:
            ended.append(("timeout", c.monotonic()))
        return ended

    assert run(main(), SimClock()) == [("a", 10), ("b", 20), ("c", 30), ("timeout", 630)]


def test_simulated_time_stands_still_while_a_thread_works():
    async def main():
        c = clock.current()
        timer = asyncio.ensure_future(c.sleep(0.01))
        before = c.monotonic()
        await asyncio.to_thread(time.sleep, 0.2)        # a blocking call: no timer may fire meanwhile
        during = c.monotonic() - before
        await timer
        return during, timer.done()

    during, done = run(main(), SimClock())
    assert during == 0 and done


def test_the_wall_clock_outside_a_simulation():
    async def main():
        return clock.current()

    assert isinstance(run(main()), WallClock) and isinstance(clock.current(), WallClock)
    assert abs(clock.WALL.now() - time.time()) < 1
