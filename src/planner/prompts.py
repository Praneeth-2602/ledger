"""Shared prompt templates and compact schema formatting for Planner Co-Pilot.

Single source of truth imported by both SFT data preparation (training) and
evaluation / drift replay (inference) so prompts and message formats can never
drift out of sync.
"""

from __future__ import annotations

import json
from typing import Any

from . import schemas


def compact_tools_json() -> str:
    """Serialize TOOL_SCHEMAS compactly to keep sequences well under max_seq_length."""
    return json.dumps(schemas.TOOL_SCHEMAS, separators=(",", ":"))


TOOL_CALLS_ONLY_SYSTEM = (
    "You are a meticulous supply-planning assistant. Output ONLY a JSON object "
    'with key "tool_calls" (a list of {{"name","args"}}). If the question '
    'cannot be answered from the tools, output {{"tool_calls": []}}.\n\n'
    "Tools:\n{tools}"
)

ANSWER_FROM_OUTPUTS_SYSTEM = (
    "You are a meticulous supply-planning assistant. Using ONLY the tool "
    'outputs provided by the user, output ONLY a JSON object with key "answer" '
    "(a short explanation). Use ONLY numbers that appear in the tool outputs. "
    "Do not compute, sum, or invent numbers not present in the tool outputs. "
    "If there are no tool outputs or the question cannot be answered, output "
    "a refusal or clarification answer."
)


def turn1_messages(question: str) -> list[dict[str, str]]:
    """Build Turn-1 messages (question -> tool_calls JSON)."""
    return [
        {
            "role": "system",
            "content": TOOL_CALLS_ONLY_SYSTEM.format(tools=compact_tools_json()),
        },
        {"role": "user", "content": f"Q: {question}\nA:"},
    ]


def compact_tool_results(
    tool_calls: list[dict[str, Any]], tool_outputs: list[Any]
) -> str:
    """Serialize executed tool outputs compactly for Turn 2."""
    payload = [
        {"tool": c.get("name"), "output": o}
        for c, o in zip(tool_calls, tool_outputs)
    ]
    return json.dumps(payload, separators=(",", ":"), default=str)


def turn2_messages(
    question: str,
    tool_calls: list[dict[str, Any]],
    tool_outputs: list[Any],
) -> list[dict[str, str]]:
    """Build Turn-2 messages (question + real tool outputs -> answer JSON)."""
    if tool_calls:
        tool_text = compact_tool_results(tool_calls, tool_outputs)
    else:
        tool_text = "[]"
    return [
        {"role": "system", "content": ANSWER_FROM_OUTPUTS_SYSTEM},
        {
            "role": "user",
            "content": (
                f"Q: {question}\n"
                f"Tool outputs:\n{tool_text}\n\n"
                "Now write ONLY the final answer as JSON."
            ),
        },
    ]


__all__ = [
    "compact_tools_json",
    "compact_tool_results",
    "TOOL_CALLS_ONLY_SYSTEM",
    "ANSWER_FROM_OUTPUTS_SYSTEM",
    "turn1_messages",
    "turn2_messages",
]
