"""The agent card: `GET /.well-known/agent-card.json`.

Specification: agent-spec.md, section 3 (the card as a protocol term), section 4 (requirements:
`url` equals the endpoint, both input/output modes, `capabilities.streaming: true`), section 5.2
(the platform fetches the card only at registration), section 11 (no push notifications).
"""

from typing import Any

from a2a_agent.agent import Agent

PROTOCOL_VERSION = "0.3.0"
"""The A2A protocol version this server implements."""

TEXT_MODE = "text"
DATA_MODE = "data"
"""Input and output modes: the `datapart-tools@v2` convention requires both."""

CONVENTION = "datapart-tools@v2"
"""The exchange convention this server implements (agent-spec.md, section 6).

**Declared as a card extension** (`capabilities.extensions`): the A2A card has no dedicated
field for a convention, and extensions are the place the protocol provides for agreements on
top of the base. At registration the platform checks it against the `convention` field of the
manifest (agent-spec.md, section 5.2)."""


def agent_card(url: str, agent: Agent) -> dict[str, Any]:
    """The agent card.

    `url` must equal the endpoint given at registration: the platform compares them
    (agent-spec.md, section 5). It is passed in rather than hard-coded because the public
    address is known only at deployment time.

    `securitySchemes` is empty: an endpoint without authentication is accepted
    (agent-spec.md, section 4, requirement 5).
    """
    return {
        "name": agent.name,
        "description": agent.description,
        "version": agent.version,
        "protocolVersion": PROTOCOL_VERSION,
        "url": url,
        "capabilities": {
            "streaming": True,
            "pushNotifications": False,
            "extensions": [
                {
                    "uri": CONVENTION,
                    "description": "Tool calls exchanged as structured data parts",
                    "required": True,
                }
            ],
        },
        "defaultInputModes": [TEXT_MODE, DATA_MODE],
        "defaultOutputModes": [TEXT_MODE, DATA_MODE],
        "skills": [
            {
                "id": "benchmark-episode",
                "name": "Benchmark episode",
                "description": "Solves a benchmark task with tool calls and replies to the user",
                "tags": ["evaluation"],
            }
        ],
        "securitySchemes": {},
    }
