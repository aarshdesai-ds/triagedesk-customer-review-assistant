"""Offline tests for the agent's message helpers. No model calls."""

from langchain_core.messages import AIMessage, HumanMessage

from triagedesk.agents.agent import text_of, to_messages


def test_text_of_plain_string():
    assert text_of(AIMessage(content="hi")) == "hi"


def test_text_of_joins_text_blocks_and_skips_others():
    message = AIMessage(
        content=[
            {"type": "text", "text": "a"},
            {"type": "tool_use", "id": "x", "name": "n", "input": {}},
            {"type": "text", "text": "b"},
        ]
    )
    assert text_of(message) == "ab"


def test_to_messages_alternates_human_and_ai():
    messages = to_messages([("q1", "a1"), ("q2", "a2")])
    assert [type(m) for m in messages] == [HumanMessage, AIMessage, HumanMessage, AIMessage]
    assert [m.content for m in messages] == ["q1", "a1", "q2", "a2"]
