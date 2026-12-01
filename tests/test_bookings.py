"""Bookings with priority (mas-framework.md 5.4 to 5.6): a unit plans around the bookings of the units
above it, never over one that is due or started; the answers to renew and confirm name the overlaps."""
import json

from aaspire_mas.message import I40Message
from aaspire_mas.protocols.bookings import (BOOK, BOOKED, BOOKING, CONFIRM, RENEW, STARTED, BookingList, answer,
                                            booked_of)
from aaspire_mas.protocols.planning import priority


def key(slack: float, unit: str) -> str:
    return json.dumps([1, slack, 0.0, 0.0, unit])


def test_a_unit_plans_over_the_bookings_of_units_below_it_that_are_not_due():
    bookings, now = BookingList(), 100.0
    low, high = key(50.0, "low"), key(5.0, "high")
    booked, _ = bookings.book("low", "low-agent", "label", 110.0, 4.0, now, tentative=True, priority=low)
    assert booked.above(high) is False and bookings.bookings[booked.id].above(json.dumps([2])) is True
    assert bookings.earliest(4.0, 108.0, now, "high", high) == 108.0          # the lower one gives way
    assert bookings.earliest(4.0, 108.0, now, "high") == 114.0                # without a priority: around it
    assert bookings.earliest(4.0, 108.0, now, "lower", key(90.0, "lower")) == 114.0   # a unit below: around it
    bookings.mark("low", "label", STARTED)
    assert bookings.earliest(4.0, 108.0, now, "high", high) == 114.0          # started: never taken over
    bookings.book("other", "other-agent", "fill", now, 4.0, now, tentative=False, priority=low)
    assert bookings.earliest(2.0, now, now, "high", high) == 104.0            # due now: never taken over


def test_renew_and_confirm_name_the_bookings_that_overlap_now():
    bookings, now = BookingList(), 100.0

    def message(type_, **values):
        return I40Message(type_, "low-agent", "station", "c", [
            {"modelType": "Property", "idShort": k, "valueType": "xs:string", "value": str(v)} for k, v in values.items()],
            protocol=BOOKING)
    first = booked_of(answer(bookings, message(BOOK, Unit="low", Step="label", Start=110.0, Duration=4.0,
                                               Tentative=True, Priority=key(50.0, "low")), now))
    assert first is not None and first[1] == []
    over = booked_of(answer(bookings, message(BOOK, Unit="high", Step="label", Start=108.0, Duration=4.0,
                                              Tentative=True, Priority=key(5.0, "high")), now))
    assert [c.unit for c in over[1]] == ["low"]
    renewed = answer(bookings, message(RENEW, BookingId=first[0].id), now + 1)
    assert renewed.type == BOOKED and [c.unit for c in booked_of(renewed)[1]] == ["high"]
    assert booked_of(renewed)[1][0].above(key(50.0, "low"))
    confirmed = booked_of(answer(bookings, message(CONFIRM, BookingId=first[0].id), now + 2))
    assert confirmed[0].state == "confirmed" and [c.unit for c in confirmed[1]] == ["high"]


def test_the_priority_key_ranks_least_slack_then_least_work_then_release():
    now = 0.0
    due_soon = priority(now, remaining=10.0, released=5.0, unit="a", due=30.0)
    no_due = priority(now, remaining=1.0, released=0.0, unit="b")
    less_work = priority(now, remaining=5.0, released=9.0, unit="c")
    more_work = priority(now, remaining=8.0, released=1.0, unit="d")
    critical = priority(now, remaining=50.0, released=9.0, unit="e", hold_critical=True)
    ranked = sorted([no_due, due_soon, less_work, more_work, critical], key=json.loads)
    assert [json.loads(k)[-1] for k in ranked] == ["e", "a", "b", "c", "d"]


def test_the_product_state_ranks_first_filled_open_then_open_then_closed():
    from aaspire_mas.protocols.planning import CLOSED, FILLED_OPEN, OPEN
    now = 0.0
    keys = {"closed, due soon": priority(now, 1.0, 0.0, "a", due=5.0, state=CLOSED),
            "open": priority(now, 9.0, 3.0, "b", state=OPEN),
            "filled open, much left": priority(now, 50.0, 9.0, "c", state=FILLED_OPEN),
            "unknown": priority(now, 2.0, 1.0, "d")}
    ranked = [n for n, k in sorted(keys.items(), key=lambda i: json.loads(i[1]))]
    assert ranked == ["filled open, much left", "unknown", "open", "closed, due soon"]
    # the other rules: the state left out (slack first), or the release order only
    slack = sorted("abc", key=lambda u: json.loads(priority(now, {"a": 1.0, "b": 9.0, "c": 50.0}[u], 0.0, u, due=60.0,
                                                               state={"a": CLOSED, "b": OPEN, "c": FILLED_OPEN}[u],
                                                               rule="slack")))
    assert slack == ["c", "b", "a"]                              # least slack first: the most work left
    fifo = sorted("abc", key=lambda u: json.loads(priority(now, 1.0, {"a": 2.0, "b": 1.0, "c": 3.0}[u], u,
                                                              state=FILLED_OPEN if u == "c" else CLOSED, rule="fifo")))
    assert fifo == ["b", "a", "c"]


def test_a_quote_tells_the_start_for_a_later_arrival_from_its_busy_windows():
    from aaspire_mas.protocols.quotes import Quote
    quote = Quote("Ready", "filler", "filler", earliest=100.0, duration=8.0, busy=[(108.0, 116.0), (120.0, 128.0)],
                  station=(60.0, 600.0, 90.0))
    again = Quote.from_element(quote.element())
    assert again.busy == quote.busy and again.station == quote.station
    assert again.start(90.0) == 100.0 and again.start(101.0) == 128.0 and again.start(130.0) == 130.0
    assert Quote("Ready", earliest=100.0, duration=8.0).start(105.0) == 105.0       # no windows: the arrival
