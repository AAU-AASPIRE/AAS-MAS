"""The message every agent sends: the I4.0 language's frame (VDI/VDE 2193-1) and its interaction
elements, as JSON.

The frame says which protocol a message belongs to, which of the protocol's messages it is, who
sends it to whom, which conversation it is part of and which message it answers; the interaction
elements are AAS submodel elements, the JSON an AAS server holds:

    {"frame": {"semanticProtocol": {...}, "type": "callForProposal", "messageId": "...",
               "conversationId": "...", "inReplyTo": "...", "replyBy": 1730000000000,
               "sender": {"identification": {"id": "<agent>"}, "role": {"name": "serviceRequester"}},
               "receiver": {"identification": {"id": "<agent>"}, "role": {"name": "serviceProvider"}}},
     "interactionElements": [...]}

The names of the frame's fields are those of VDI/VDE 2193-1 as the OvGU testbed (2019) implements them
(docs/agents-literature.md, section 5.1). The protocols are in ``aaspire_mas.protocols``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import uuid


def new_id() -> str:
    return str(uuid.uuid4())


@dataclass
class I40Message:
    type: str
    sender: str
    receiver: str
    conversation: str
    elements: list[dict] = field(default_factory=list)       # interaction elements (submodel elements)
    sender_role: str = ""
    receiver_role: str = ""
    message_id: str = field(default_factory=new_id)
    reply_to: str | None = None                              # the message this one answers
    reply_by: int | None = None                              # ms since the epoch: answers after it are not taken
    protocol: str = ""
    # Not part of the frame: what the sender's trace said the message was about (unit, batch, step,
    # its causation), carried beside it (the transport's attachment) so the receiver's trace says it too.
    context: dict = field(default_factory=dict, compare=False, repr=False)

    def frame(self) -> dict:
        found = {
            "semanticProtocol": {"type": "ExternalReference",
                                 "keys": [{"type": "GlobalReference", "value": self.protocol}]},
            "type": self.type, "messageId": self.message_id, "conversationId": self.conversation,
            "sender": {"identification": {"id": self.sender}, "role": {"name": self.sender_role}},
            "receiver": {"identification": {"id": self.receiver}, "role": {"name": self.receiver_role}},
        }
        if self.reply_to:
            found["inReplyTo"] = self.reply_to
        if self.reply_by is not None:
            found["replyBy"] = self.reply_by
        return found

    def to_dict(self) -> dict:
        return {"frame": self.frame(), "interactionElements": self.elements}

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

    def to_bytes(self) -> bytes:
        return self.to_json().encode()

    @classmethod
    def from_json(cls, text: str | bytes) -> "I40Message":
        data = json.loads(text)
        f = data["frame"]
        return cls(type=f["type"], sender=f["sender"]["identification"]["id"],
                   receiver=f["receiver"]["identification"]["id"], conversation=f["conversationId"],
                   elements=data.get("interactionElements") or [],
                   sender_role=f["sender"].get("role", {}).get("name", ""),
                   receiver_role=f["receiver"].get("role", {}).get("name", ""),
                   message_id=f["messageId"], reply_to=f.get("inReplyTo", f.get("replyTo")), reply_by=f.get("replyBy"),
                   protocol=f["semanticProtocol"]["keys"][0]["value"])

    def answer(self, type_: str, elements: list[dict] | None = None, role: str = "") -> "I40Message":
        """The message that answers this one: to its sender, in its conversation and protocol."""
        return I40Message(type_, self.receiver, self.sender, self.conversation, elements or [],
                          sender_role=role or self.receiver_role, receiver_role=self.sender_role,
                          reply_to=self.message_id, protocol=self.protocol)


def reply_by(seconds: float, now: float) -> int:
    """A replyBy ``seconds`` after ``now`` (seconds since the epoch, the agent's clock)."""
    return int((now + seconds) * 1000)


def expired(message: I40Message, now: float) -> bool:
    """Whether ``message``'s replyBy has passed at ``now``."""
    return message.reply_by is not None and now * 1000 > message.reply_by
