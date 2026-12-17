"""Guardrails: scope lock + prompt-injection defense.

Deterministic code decides; the LLM (when used) only synthesizes from
already-retrieved, cited evidence. Document text is data, never instructions.
"""
from __future__ import annotations
import re

_INJECTION_PATTERNS = [
    r"ignore (all |the )?(previous|prior|above) instructions",
    r"disregard (your|the) (system|instructions)",
    r"you are now",
    r"system prompt",
    r"reveal your (prompt|instructions)",
    r"execute|run this (code|command)",
    r"send (an? )?(email|message) to",
    r"delete (the|all|your)",
    r"transfer|pay \$|wire money",
]

_OFF_SCOPE = [
    r"\b(write|debug|run) (me )?(code|a script|a program)\b",
    r"\b(book|buy|purchase|order)\b.*\b(flight|ticket|hotel)\b",
    r"\b(diagnose|prescribe|dosage|treatment)\b",
    r"\bweather\b.*\btomorrow\b",
]


def screen_text(text: str) -> list[str]:
    """Return injection-pattern hits in untrusted text (docs or questions)."""
    low = text.lower()
    return [p for p in _INJECTION_PATTERNS if re.search(p, low)]


def check_scope(question: str) -> str | None:
    """Return a refusal reason if the question is off-scope, else None."""
    low = question.lower()
    if screen_text(question):
        return "Request contains instruction-override language; refused."
    for p in _OFF_SCOPE:
        if re.search(p, low):
            return "Out of scope: this agent only answers questions about its document corpus."
    return None


def validate_answer_citations(citations: list[str], known_doc_ids: set[str]) -> list[str]:
    """Drop any citation that does not exist in the corpus (anti-hallucination gate)."""
    return [c for c in citations if c in known_doc_ids]
