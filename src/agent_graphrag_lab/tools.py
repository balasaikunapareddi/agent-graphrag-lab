"""Typed tool definitions for the agents."""
from __future__ import annotations
from dataclasses import dataclass


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict  # JSON-schema-like, typed


TOOLS = [
    ToolSpec("search_chunks", "TF-IDF search over corpus documents",
             {"type": "object", "properties": {
                 "query": {"type": "string"}, "k": {"type": "integer"}},
              "required": ["query"]}),
    ToolSpec("traverse_graph", "Traverse entity relationships from seed entities",
             {"type": "object", "properties": {
                 "seeds": {"type": "array", "items": {"type": "string"}},
                 "max_hops": {"type": "integer"}},
              "required": ["seeds"]}),
    ToolSpec("write_context", "Write a finding into the shared context graph",
             {"type": "object", "properties": {
                 "entity": {"type": "string"}, "note": {"type": "string"},
                 "doc_id": {"type": "string"}},
              "required": ["entity", "note", "doc_id"]}),
    ToolSpec("read_context", "Read findings from the shared context graph",
             {"type": "object", "properties": {}, "required": []}),
]
