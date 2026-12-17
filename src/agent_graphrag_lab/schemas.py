"""Typed schemas. User/document input is parsed into these, never executed."""
from __future__ import annotations
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str

    def __post_init__(self):
        if not self.doc_id or not self.text.strip():
            raise ValueError("document needs id and non-empty text")


@dataclass(frozen=True)
class Entity:
    name: str
    kind: str = "entity"


@dataclass(frozen=True)
class Relationship:
    source: str
    relation: str
    target: str
    doc_id: str  # provenance: which document asserted this


@dataclass(frozen=True)
class Question:
    text: str
    max_hops: int = 2

    def __post_init__(self):
        if not self.text.strip():
            raise ValueError("empty question")
        if not (0 <= self.max_hops <= 4):
            raise ValueError("max_hops must be 0..4")


@dataclass
class RetrievalResult:
    doc_ids: list[str]
    scores: dict[str, float] = field(default_factory=dict)
    paths: list[list[str]] = field(default_factory=list)  # entity paths used


@dataclass
class Answer:
    text: str
    citations: list[str]
    paths: list[list[str]] = field(default_factory=list)
    mode: str = "offline-deterministic"
    refused: bool = False
