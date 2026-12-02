"""The bidding protocol (VDI/VDE 2193-2) in the I4.0 language (VDI/VDE 2193-1, the message:
``aaspire_mas.message``).

The bidding protocol, one step at a time: the product agent sends a call for proposals to every
resource agent; each answers with a proposal, refuses, or says it did not understand; the product
agent accepts one proposal and rejects the others; the accepted resource agent carries the step out
and informs of the result (``informConfirm``) or of its failure (``failure``). The names of the frame's
fields, the message types and the roles are those of VDI/VDE 2193-1 and -2 as the OvGU testbed (2019)
implements them (docs/agents-literature.md, section 5.1).
"""
from __future__ import annotations

from aaspire_mas.message import I40Message, expired, new_id, reply_by        # noqa: F401 (the protocol's message)

# The bidding protocol's id. Placeholder until checked against VDI/VDE 2193-2.
BIDDING = "https://admin-shell.io/vdi/2193/2/0/biddingprotocol"
CALL, PROPOSAL, REFUSE, NOT_UNDERSTOOD = "callForProposal", "proposal", "refuseProposal", "notUnderstood"
ACCEPT, REJECT = "acceptProposal", "rejectProposal"
DONE, FAILED = "informConfirm", "failure"
TYPES = (CALL, PROPOSAL, REFUSE, NOT_UNDERSTOOD, ACCEPT, REJECT, DONE, FAILED)
REQUESTER, PROVIDER = "serviceRequester", "serviceProvider"           # the roles in a bidding

# Every resource agent: a product asks them all, and each decides from its own model whether it can do
# what is required (it answers with a quote or a proposal, or refuses with its reasons). Every resource
# agent serves at least one key under ``cap/``, and answers a request that meets several of them once.
EVERY_RESOURCE = "cap/**"
