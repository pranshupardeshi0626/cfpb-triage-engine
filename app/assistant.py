"""Server-side AI conversations for the /ask endpoints, one agent per browser session."""

from __future__ import annotations

import json
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

from agent.claude_agent import AgentAnswer, CfpbAgent, get_llm_backend

from app import services

MAX_SESSIONS = 200  # the least recently used conversation is dropped after this


class AssistantDisabled(RuntimeError):
    """The AI backend is switched off."""


@dataclass
class _Session:
    agent: CfpbAgent
    lock: threading.Lock = field(default_factory=threading.Lock)
    last: tuple[str, AgentAnswer] | None = None


_sessions: OrderedDict[str, _Session] = OrderedDict()
_sessions_lock = threading.Lock()


def _session(session_id: str) -> _Session:
    if get_llm_backend() == "off":
        raise AssistantDisabled("The AI assistant is switched off.")
    with _sessions_lock:
        if session_id not in _sessions:
            _sessions[session_id] = _Session(CfpbAgent(tools=services.get_tools()))
            if len(_sessions) > MAX_SESSIONS:
                _sessions.popitem(last=False)
        _sessions.move_to_end(session_id)
        return _sessions[session_id]


def _payload(session: _Session, suggestions: list[str] | None = None) -> dict[str, Any]:
    answer = None
    if not suggestions and session.last:
        question, result = session.last
        answer = {
            "question": question,
            "answer": result.answer,
            "source": result.source,
            "sql": result.sqls,
            "table": json.loads(result.tables[-1]) if result.tables else None,
        }
    return {
        "result": answer,
        "suggestions": suggestions or [],
        "questions_used": session.agent.session_questions,
        "questions_limit": session.agent.max_session_questions,
    }


def ask(
    session_id: str, question: str, follow_up: bool, refresh: bool, suggest: bool
) -> dict[str, Any]:
    """Answer a question, or first offer similar saved questions when ``suggest`` is set."""
    session = _session(session_id)
    with session.lock:
        if suggest and not follow_up and (similar := session.agent.suggest(question)):
            return _payload(session, similar)
        result = session.agent.answer(question, follow_up=follow_up, refresh=refresh)
        session.last = (question, result)
        return _payload(session)


def explain(session_id: str) -> dict[str, Any] | None:
    """Describe this session's last result in words, or return None when there is none."""
    session = _session(session_id)
    with session.lock:
        if session.last is None or not session.last[1].sqls:
            return None
        question, result = session.last
        session.last = (question, session.agent.explain(question, result.sqls))
        return _payload(session)
