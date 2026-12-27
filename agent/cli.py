"""Terminal chat: python -m agent.cli"""

from __future__ import annotations

import argparse

from dotenv import load_dotenv

from agent.claude_agent import CfpbAgent
from agent.tools import PREPARED_QUESTIONS


def _print_turn(agent: CfpbAgent, question: str) -> None:
    """Ask one question and print any SQL queries executed plus the answer."""
    follow_up = question.startswith("+")
    result = agent.answer(question.removeprefix("+"), follow_up=follow_up)
    for query in result.sqls:
        print(f"\n[SQL]\n{query}")
    print(f"\nAgent ({result.source}): {result.answer}")
    if result.source == "refreshed":
        for table in result.tables:
            print(table)


def main() -> None:
    """Run an interactive chat or scripted batch questions against the analytics agent."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-q", "--question", action="append", help="Single question to run and exit."
    )
    args = parser.parse_args()

    load_dotenv()
    agent = CfpbAgent()
    if args.question:
        for question in args.question:
            print(f"\nYou: {question}")
            _print_turn(agent, question)
        return

    print(f"CFPB analytics agent (LLM_BACKEND={agent.backend}). Type 'exit' to quit.")
    if agent.client is None:
        print("Live LLM disabled. Prepared queries:")
        labels = list(PREPARED_QUESTIONS)
        for idx, label in enumerate(labels, start=1):
            print(f"  {idx}. {label}")
        while True:
            raw = input("\nPick number (or exit): ").strip()
            if raw.lower() in {"", "exit", "quit"}:
                break
            if raw.isdigit() and 1 <= int(raw) <= len(labels):
                sql, result = agent.run_prepared(labels[int(raw) - 1])
                print(f"\n[SQL]\n{sql}\n\n[Result]\n{result}")
        return

    print("Start a line with + to follow up on the previous answer.")
    while True:
        try:
            question = input("\nYou: ").strip()
        except EOFError:
            break
        if question.lower() in {"", "exit", "quit"}:
            break
        _print_turn(agent, question)


if __name__ == "__main__":
    main()
