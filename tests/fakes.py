"""Fake Claude API pieces, so tests never use the network or cost money."""

from types import SimpleNamespace

from anthropic.types import Message


def reply(*blocks: dict, stop: str = "end_turn", **usage: int) -> Message:
    """Build a real SDK response object from plain content blocks."""
    return Message.model_validate(
        {
            "id": "msg_test",
            "type": "message",
            "role": "assistant",
            "model": "claude-haiku-5-5",
            "content": list(blocks),
            "stop_reason": stop,
            "stop_sequence": None,
            "usage": {"input_tokens": 0, "output_tokens": 0, **usage},
        }
    )


def text(value: str) -> dict:
    return {"type": "text", "text": value}


def tool_use(block_id: str, name: str, **arguments: object) -> dict:
    return {"type": "tool_use", "id": block_id, "name": name, "input": arguments}


class FakeClient:
    """Stands in for anthropic.Anthropic; subclasses implement create()."""

    @property
    def messages(self) -> SimpleNamespace:
        return SimpleNamespace(create=self.create)
