"""Bookings (mas-framework.md, 5.4): each resource's list of who will use it when.

A booking is a unit's claim on a resource for a window: ``tentative`` (expires unless renewed, so a
product agent that changes its plan or dies frees its slots by doing nothing) → ``confirmed`` (the
step is next: the binding call for proposals follows) → ``started`` → ``done`` | ``failed``; or
``expired`` | ``cancelled``. The answer to a booking names the bookings that overlap it: the unit's
**conflict set**, the only products it negotiates with (5.6). A booking is a plan; the station's
process queue is the truth on the floor (D35, D37): Occupy is called only when the booking is due.

Messages (protocol ``BOOKING``), to the resource agent's inbox: ``book`` (Unit, Step, Start, Duration,
Tentative), ``renew``, ``confirm``, ``cancel`` (BookingId); answered by ``booked`` (the booking, its
conflicts) or ``refuseProposal`` (why). The list is served under ``resource/<name>/bookings``.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

from ..message import new_id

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

    def overlaps(self, start: float, end: float) -> bool:
        return self.start < end and start < self.end

    def element(self) -> dict:
        return {"modelType": "SubmodelElementCollection", "idShort": "Booking", "value": [
            {"modelType": "Property", "idShort": k, "valueType": "xs:double" if isinstance(v, float) else "xs:string",
             "value": str(v)} for k, v in asdict(self).items()]}

    @classmethod
    def from_element(cls, element: dict) -> "Booking":
        v = {e["idShort"]: e.get("value") for e in element.get("value") or []}
        return cls(v["id"], v["unit"], v["agent"], v["step"], float(v["start"]), float(v["end"]), v["state"],
                   float(v.get("expires") or 0.0))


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

    def earliest(self, duration: float, after: float, now: float, unit: str = "") -> float:
        """The first start at or after ``after`` where ``duration`` fits between the others' bookings."""
        start = max(after, now)
        for booking in self.live(now):
            if booking.unit != unit and booking.overlaps(start, start + duration):
                start = max(start, booking.end)
        return start

    def book(self, unit: str, agent: str, step: str, start: float, duration: float, now: float,
             tentative: bool = True) -> tuple[Booking, list[Booking]]:
        """A booking (a unit's earlier one for the same step replaced) and the bookings it overlaps."""
        for old in [b for b in self.bookings.values() if b.unit == unit and b.step == step and b.state in (TENTATIVE, CONFIRMED)]:
            old.state = CANCELLED
        booking = Booking(new_id(), unit, agent, step, start, start + duration, TENTATIVE if tentative else CONFIRMED,
                          now + self.ttl if tentative else 0.0)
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
        booking.state = CANCELLED
        return booking
