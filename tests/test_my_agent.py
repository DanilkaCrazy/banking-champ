"""The example agent over a real server: the episode it plays and the run state it keeps."""

from typing import Any

from client import (
    calls_of,
    data_parts,
    end_message,
    exchange,
    last_parts,
    opening,
    results_message,
    send_to,
    serving_service,
    stream,
    texts,
    user_message,
)

from my_agent import CLOSING_TEXT, MyAgent, placeholder_arguments


def test_an_episode_calls_a_tool_reports_and_closes() -> None:
    """Opening → a tool call with placeholder arguments → a report → a closing reply."""
    agent = MyAgent()
    with serving_service(agent) as (port, service, _):
        first = exchange(port, opening())
        (call,) = calls_of(first)
        assert (call["name"], call["arguments"]) == ("find_order", {"order_id": ""})
        assert data_parts(last_parts(first), "agent_note")

        report = exchange(port, send_to(first, results_message({call["id"]: "no such order"})))
        assert texts(last_parts(report)) == [
            f'Here is what I found: {{"{call["id"]}": "no such order"}}'
        ]

        closing = exchange(port, send_to(first, user_message("Thanks")))
        assert texts(last_parts(closing)) == [CLOSING_TEXT]

        stream(port, send_to(first, end_message("done")))
        held = service.tasks_held()

    assert held == 0
    assert agent._runs == {}


def test_without_a_tools_channel_the_agent_replies_to_the_user() -> None:
    """The first turn respects `rules.channels`."""
    rules: dict[str, Any] = {"max_turns": 5, "channels": ["user_messages"]}
    with serving_service(MyAgent()) as (port, _, _):
        final = exchange(port, opening(rules))
    assert texts(last_parts(final)) == [CLOSING_TEXT]


def test_without_a_user_channel_the_agent_does_not_reply_to_the_user() -> None:
    """In a tools-only run the example fails the task instead of breaking the convention."""
    rules: dict[str, Any] = {"max_turns": 5, "channels": ["tools"]}
    with serving_service(MyAgent()) as (port, _, _):
        first = exchange(port, opening(rules))
        (call,) = calls_of(first)
        final = exchange(port, send_to(first, results_message({call["id"]: "found"})))
    assert final["status"] == {"state": "failed"}


def test_placeholder_arguments_follow_the_schema() -> None:
    """Required parameters only; `default` wins over the type placeholder."""
    tool = {
        "type": "function",
        "function": {
            "name": "book",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "nights": {"type": "integer"},
                    "breakfast": {"type": "boolean", "default": True},
                    "note": {"type": "string"},
                },
                "required": ["city", "nights", "breakfast"],
            },
        },
    }
    assert placeholder_arguments(tool) == {"city": "", "nights": 0, "breakfast": True}
    assert placeholder_arguments({"function": {"name": "ping"}}) == {}
