"""Bookings (mas-framework.md, 5.4): each resource's list of who will use it when.

A booking is a unit's claim on a resource for a window: ``tentative`` (expires unless renewed, so a
product agent that changes its plan or dies frees its slots by doing nothing) → ``confirmed`` (the
step is next: the binding call for proposals follows) → ``started`` → ``done`` | ``failed``; or
``expired`` | ``cancelled``. The answer to a booking names the bookings that overlap it: the unit's
**conflict set**, the only products it negotiates with (5.6). A booking is a plan; the station's
process queue is the truth on the floor (D35, D37): Occupy is called only when the booking is due.

Messages (protocol ``BOOKING``), to the resource agent's inbox: ``book`` (Unit, Step, Start, Duration,
Tentative, Priority), ``renew``, ``confirm``, ``cancel`` (BookingId); answered by ``booked`` (the
booking, the bookings it overlaps now) or ``refuseProposal`` (why). The list is served under
``resource/<name>/bookings``. A resource agent adds the ``Bookings`` behaviour and has ``bookings``
(a ``BookingList``) and ``publish_state``; a product agent books with ``request``.

**Priority** (5.5, 5.6): a booking carries its unit's priority key (``Priority``: a JSON list, the
smaller first), computed by every agent the same way from the same data, so no stalemate can arise.
A unit plans around the bookings of the units above it (prioritized planning): the earliest start a
resource quotes it leaves out the bookings of units below it that are not due yet, which give way
when they find the overlap: a tentative one when it is next renewed, a confirmed one (that unit's next
step) when it is confirmed again just before its call for proposals (the answers to ``renew`` and
``confirm`` name the overlaps too). A booking that is due or started is never taken over.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json

from ..agent import Match, OnMessage
from ..message import I40Message, new_id
from . import bidding as b

BOOKING = "https://smartproductionlab.aau.dk/agents/booking"
BOOK, RENEW, CONFIRM, CANCEL, BOOKED = "book", "renew", "confirm", "cancel", "booked"
TENTATIVE, CONFIRMED, STARTED, DONE, FAILED, EXPIRED, CANCELLED = (
    "tentative", "confirmed", "started", "done", "failed", "expired", "cancelled")
LIVE = (TENTATIVE, CONFIRMED, STARTED)
TTL = 10.0                       # seconds a tentative booking lives without a renewal (12.5: 5 s renewals)
OVERDUE = 600.0                  # a confirmed booking not started this long after its end has expired
KEPT = 3600.0                    # how long an ended booking stays listed


@dataclass
class Booking:
    id: str
    unit: str
    agent: str                   # the product agent's name
    step: str
    start: float
    end: float
    state: str = TENTATIVE
    expires: float = 0.0         # a tentative booking's
    priority: str = ""           # its unit's priority key (JSON), "" for none (below every key)

    def overlaps(self, start: float, end: float) -> bool:
        return self.start < end and start < self.end

    @property
    def key(self) -> list:
        return priority_of(self.priority)

    def above(self, priority: str) -> bool:
        """Whether its unit ranks above a unit of ``priority`` (no key: below every unit with one)."""
        mine, other = self.key, priority_of(priority)
        if not mine:
            return False
        return not other or mine < other

    def element(self) -> dict:
        return {"modelType": "SubmodelElementCollection", "idShort": "Booking", "value": [
            {"modelType": "Property", "idShort": k, "valueType": "xs:double" if isinstance(v, float) else "xs:string",
             "value": str(v)} for k, v in asdict(self).items()]}

    @classmethod
    def from_element(cls, element: dict) -> "Booking":
        v = {e["idShort"]: e.get("value") for e in element.get("value") or []}
        return cls(v["id"], v["unit"], v["agent"], v["step"], float(v["start"]), float(v["end"]), v["state"],
                   float(v.get("expires") or 0.0), str(v.get("priority") or ""))


def fit(windows, duration: float, after: float) -> float:
    """The first start at or after ``after`` where ``duration`` fits between busy ``windows`` ((start, end))."""
    start = after
    for begin, end in sorted(windows):
        if begin < start + duration and start < end:
            start = max(start, end)
    return start


def priority_of(text: str) -> list:
    try:
        found = json.loads(text) if text else []
    except ValueError:
        return []
    return found if isinstance(found, list) else []


class BookingList:
    """A resource's bookings. ``now`` is the agent's clock's."""

    def __init__(self, ttl: float = TTL):
        self.ttl, self.bookings = ttl, {}

    def expire(self, now: float) -> list[Booking]:
        """Tentative bookings not renewed, and confirmed ones never started, expire; ended ones are
        forgotten after ``KEPT`` seconds."""
        gone = [b for b in self.bookings.values()
                if (b.state == TENTATIVE and b.expires < now) or (b.state == CONFIRMED and b.end + OVERDUE < now)]
        for booking in gone:
            booking.state = EXPIRED
        for old in [k for k, b in self.bookings.items() if b.state not in LIVE and b.end + KEPT < now]:
            del self.bookings[old]
        return gone

    def live(self, now: float) -> list[Booking]:
        self.expire(now)
        return sorted((b for b in self.bookings.values() if b.state in LIVE), key=lambda b: b.start)

    def conflicts(self, start: float, end: float, now: float, unit: str = "") -> list[Booking]:
        return [b for b in self.live(now) if b.unit != unit and b.overlaps(start, end)]

    def blocking(self, now: float, unit: str = "", priority: str | None = None) -> list[Booking]:
        """The others' bookings ``unit`` plans around (with ``priority``: not those of units below it
        that are not due yet, see the module's description), by start."""
        found = []
        for booking in self.live(now):
            if booking.unit == unit:
                continue
            if priority is not None and booking.state != STARTED and booking.start > now and not booking.above(priority):
                continue                                 # not due yet: gives way to this unit
            found.append(booking)
        return found

    def earliest(self, duration: float, after: float, now: float, unit: str = "", priority: str | None = None) -> float:
        """The first start at or after ``after`` where ``duration`` fits between the bookings ``unit``
        plans around (``blocking``)."""
        return fit([(b.start, b.end) for b in self.blocking(now, unit, priority)], duration, max(after, now))

    def book(self, unit: str, agent: str, step: str, start: float, duration: float, now: float,
             tentative: bool = True, priority: str = "") -> tuple[Booking, list[Booking]]:
        """A booking (a unit's earlier one for the same step replaced) and the bookings it overlaps."""
        for old in [b for b in self.bookings.values() if b.unit == unit and b.step == step and b.state in (TENTATIVE, CONFIRMED)]:
            old.state = CANCELLED
        booking = Booking(new_id(), unit, agent, step, start, start + duration, TENTATIVE if tentative else CONFIRMED,
                          now + self.ttl if tentative else 0.0, priority)
        self.bookings[booking.id] = booking
        return booking, self.conflicts(booking.start, booking.end, now, unit)

    def _get(self, booking_id: str) -> Booking:
        if booking_id not in self.bookings:
            raise KeyError(f"no booking {booking_id}")
        return self.bookings[booking_id]

    def renew(self, booking_id: str, now: float) -> Booking:
        self.expire(now)
        booking = self._get(booking_id)
        if booking.state != TENTATIVE:
            raise ValueError(f"booking {booking_id} is {booking.state}, not tentative")
        booking.expires = now + self.ttl
        return booking

    def confirm(self, booking_id: str, now: float | None = None) -> Booking:
        if now is not None:
            self.expire(now)
        booking = self._get(booking_id)
        if booking.state not in (TENTATIVE, CONFIRMED):
            raise ValueError(f"booking {booking_id} is {booking.state}")
        booking.state = CONFIRMED
        return booking

    def mark(self, unit: str, step: str, state: str) -> None:
        """The unit's live booking for ``step`` started, done or failed (the step's own course)."""
        for booking in self.bookings.values():
            if booking.unit == unit and booking.step == step and booking.state in LIVE:
                booking.state = state

    def cancel(self, booking_id: str) -> Booking:
        booking = self._get(booking_id)
        if booking.state in LIVE:
            booking.state = CANCELLED
        return booking

    def drop(self, unit: str) -> list[Booking]:
        """Every live booking of ``unit`` cancelled (its unit released, its agent gone)."""
        found = [b for b in self.bookings.values() if b.unit == unit and b.state in LIVE]
        for booking in found:
            booking.state = CANCELLED
        return found


# The resource's side: its booking desk ----------------------------------------------------------------

def refusal(why: str) -> list[dict]:
    return [{"modelType": "MultiLanguageProperty", "idShort": "Reason", "value": [{"language": "en", "text": why[:500]}]}]


def values_of(elements: list[dict]) -> dict:
    return {e.get("idShort"): e.get("value") for e in elements if e.get("modelType") == "Property"}


def answer(bookings: BookingList, message: I40Message, now: float) -> I40Message:
    """A booking message answered from ``bookings``: the booking and the bookings it overlaps now."""
    values = values_of(message.elements)
    try:
        if message.type == BOOK:
            booked, conflicts = bookings.book(str(values.get("Unit") or message.context.get("unit") or message.sender),
                                              message.sender, str(values.get("Step") or ""), float(values["Start"]),
                                              float(values["Duration"]), now,
                                              str(values.get("Tentative", "true")).lower() == "true",
                                              str(values.get("Priority") or ""))
        else:
            if message.type == RENEW:
                booked = bookings.renew(str(values["BookingId"]), now)
            elif message.type == CONFIRM:
                booked = bookings.confirm(str(values["BookingId"]), now)
            elif message.type == CANCEL:
                booked = bookings.cancel(str(values["BookingId"]))
            else:
                return message.answer(b.NOT_UNDERSTOOD, [], b.PROVIDER)
            conflicts = bookings.conflicts(booked.start, booked.end, now, booked.unit) if booked.state in LIVE else []
    except (KeyError, ValueError, TypeError) as e:
        return message.answer(b.REFUSE, refusal(f"{type(e).__name__}: {e}"), b.PROVIDER)
    return message.answer(BOOKED, [booked.element(), {"modelType": "SubmodelElementCollection", "idShort": "Conflicts",
                                                      "value": [c.element() for c in conflicts]}], b.PROVIDER)


def booked_of(message: I40Message) -> tuple[Booking, list[Booking]] | None:
    """The booking and its conflicts in a ``booked`` answer (None: refused)."""
    if message is None or message.type != BOOKED:
        return None
    found = {e.get("idShort"): e for e in message.elements}
    return (Booking.from_element(found["Booking"]),
            [Booking.from_element(c) for c in (found.get("Conflicts") or {}).get("value") or []])


# The unit's side ----------------------------------------------------------------------------------------

def _prop(name: str, value) -> dict:
    kind = "xs:double" if isinstance(value, float) else "xs:boolean" if isinstance(value, bool) else "xs:string"
    return {"modelType": "Property", "idShort": name, "valueType": kind,
            "value": str(value).lower() if isinstance(value, bool) else str(value)}


async def request(agent, resource: str, type_: str, seconds: float = 3.0, **values) -> I40Message | None:
    """A booking message to ``resource`` (Unit, Step, Start, Duration, Tentative, Priority for ``book``;
    BookingId for the others) and its answer, None if none came in ``seconds``."""
    message = I40Message(type_, agent.address, resource, new_id(), [_prop(k, v) for k, v in values.items()],
                         b.REQUESTER, b.PROVIDER, protocol=BOOKING)
    with agent.conversation(message.conversation, deadline=agent.clock.deadline(seconds), expect=[resource]) as talk:
        if not await talk.send(message):
            return None
        return await talk.receive(timeout=seconds)


class Bookings(OnMessage):
    """A resource agent's booking desk: each booking message answered by ``agent.booking(message)``
    (by default from ``agent.bookings``, its state published after)."""
    matches = Match(protocol=BOOKING, type=(BOOK, RENEW, CONFIRM, CANCEL))

    async def handle(self, message: I40Message) -> None:
        agent = self.agent
        if hasattr(agent, "booking"):
            found = await agent.booking(message)
        else:
            found = answer(agent.bookings, message, agent.clock.now())
            if hasattr(agent, "publish_state"):
                await agent.publish_state()
        await self.send(found)
