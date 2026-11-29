"""ADR generator (cross-pollinated from srimugunthan/my-claude-skills).

Generates an Architecture Decision Record (ADR) in Markdown from a
structured decision. Pure Python, deterministic, bounded output.
"""

from __future__ import annotations

from datetime import date


def generate_adr(
    *,
    title: str,
    status: str = "Proposed",
    context: str,
    decision: str,
    consequences: str,
    alternatives: list[str] | None = None,
    date_str: str | None = None,
) -> str:
    if not title.strip():
        raise ValueError("title must be non-empty")
    if not context.strip() or not decision.strip():
        raise ValueError("context and decision must be non-empty")
    date_str = date_str or date.today().isoformat()
    lines = [
        f"# ADR: {title}",
        "",
        f"- **Status:** {status}",
        f"- **Date:** {date_str}",
        "",
        "## Context",
        "",
        context.strip(),
        "",
        "## Decision",
        "",
        decision.strip(),
        "",
        "## Consequences",
        "",
        consequences.strip(),
    ]
    if alternatives:
        lines += ["", "## Alternatives considered", ""]
        lines += [f"- {a}" for a in alternatives]
    lines.append("")
    return "\n".join(lines)
