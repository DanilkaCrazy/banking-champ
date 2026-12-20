"""Run the agent.

    python -m a2a_agent                                   # my_agent:MyAgent on port 8090
    python -m a2a_agent --port 9000 --agent pkg.mod:Cls   # another implementation
                        [--host 0.0.0.0] [--public-url https://agent.example/a2a]
                        [--idle-timeout 900] [--heartbeat-interval 5]

`--agent` is `module:Class`: the module is looked up on `sys.path` (the current directory is on
it with `python -m`), the class is built without arguments and implements `a2a_agent.Agent`.
The actual port is printed to stdout on start.
"""

import argparse
import importlib
import os
from collections.abc import Sequence

from a2a_agent.agent import Agent
from a2a_agent.server import (
    HEARTBEAT_INTERVAL,
    IDLE_TIMEOUT,
    AgentService,
    build_server,
    start_sweeper,
)

DEFAULT_AGENT = "my_agent:MyAgent"
DEFAULT_PORT = 8090
PUBLIC_URL_ENV = "AGENT_PUBLIC_URL"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(prog="a2a_agent", description="A2A agent endpoint")
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help="port to listen on; 0 lets the system pick one (printed to stdout)",
    )
    parser.add_argument("--host", default="", help="interface to bind; empty means all")
    parser.add_argument(
        "--agent",
        default=DEFAULT_AGENT,
        help=f"decision function implementation, module:Class (default {DEFAULT_AGENT})",
    )
    parser.add_argument(
        "--public-url",
        default=os.environ.get(PUBLIC_URL_ENV),
        help=(
            "endpoint URL announced in the agent card; must equal the endpoint you register "
            f"(default ${PUBLIC_URL_ENV}, otherwise derived from the Host header)"
        ),
    )
    parser.add_argument(
        "--idle-timeout",
        type=float,
        default=IDLE_TIMEOUT,
        help="seconds without platform messages after which a task is abandoned",
    )
    parser.add_argument(
        "--heartbeat-interval",
        type=float,
        default=HEARTBEAT_INTERVAL,
        help="heartbeat period on the turn stream, seconds",
    )
    return parser.parse_args(argv)


def agent_of(spec: str) -> Agent:
    """Build the implementation named `module:Class`."""
    module_name, _, class_name = spec.partition(":")
    if not module_name or not class_name:
        msg = f"--agent: expected module:Class, got {spec!r}"
        raise ValueError(msg)
    agent: Agent = getattr(importlib.import_module(module_name), class_name)()
    return agent


def main(argv: Sequence[str] | None = None) -> None:
    """Start the endpoint with the abandoned-task sweeper and serve until stopped."""
    args = parse_args(argv)
    service = AgentService(
        agent_of(args.agent),
        idle_timeout=args.idle_timeout,
        heartbeat_interval=args.heartbeat_interval,
        public_url=args.public_url,
    )
    start_sweeper(service)
    with build_server(service, args.port, args.host) as server:
        # Always print the actual port: with `--port 0` the system picks it, and the caller has
        # no other way to learn it.
        print(server.server_address[1], flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
