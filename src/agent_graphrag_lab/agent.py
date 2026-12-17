"""Two agents over one shared context graph.

Researcher: searches chunks, traverses relationships, writes findings into
the shared context graph. Analyst: reads the shared context (no need to
re-send the whole transcript) and answers with citations.

The deciding core is deterministic: scope lock, retrieval, traversal, and
citation validation are code. An LLM, when configured via LiteLLM
(GRAPHRAG_MODEL env, Gemini free tier by default), only synthesizes prose
from the already-retrieved evidence. Without a key the answer is extractive
and labeled mode='offline-deterministic' — never presented as a live model.
"""
from __future__ import annotations
import os
from .corpus import DOCUMENTS
from .extraction import build_graph
from .graph import KnowledgeGraph
from .guardrails import check_scope, screen_text, validate_answer_citations
from .prompts import ANALYST_SYSTEM_PROMPT, RESEARCHER_SYSTEM_PROMPT
from .retrieval import GraphRetriever
from .schemas import Answer, Document, Question, Relationship
from .tools import TOOLS


class SharedContext:
    """Context graph both agents read/write; findings carry provenance."""

    def __init__(self):
        self.graph = KnowledgeGraph()
        self.notes: list[dict] = []

    def write(self, entity: str, note: str, doc_id: str) -> None:
        if screen_text(note):
            raise ValueError("refusing to store instruction-like note")
        self.graph.add_entity(entity)
        self.notes.append({"entity": entity, "note": note, "doc_id": doc_id})

    def read(self) -> list[dict]:
        return list(self.notes)


class ResearcherAgent:
    system_prompt = RESEARCHER_SYSTEM_PROMPT
    tools = [t for t in TOOLS if t.name in
             ("search_chunks", "traverse_graph", "write_context")]

    def __init__(self, docs: list[Document] = DOCUMENTS):
        self.docs = {d.doc_id: d for d in docs}
        self.kg = build_graph(docs)
        self.retriever = GraphRetriever(docs, self.kg)
        self.trace: list[str] = []

    def run(self, question: Question, shared: SharedContext) -> list[str]:
        """Agent loop: search -> traverse -> write findings. Returns doc ids."""
        result = self.retriever.search(question.text, k=4,
                                       max_hops=question.max_hops)
        self.trace.append(f"search_chunks+traverse_graph -> {result.doc_ids}")
        for doc_id in result.doc_ids:
            doc = self.docs[doc_id]
            for entity in self.kg.find_entity_in_text(doc.text)[:3]:
                shared.write(entity, doc.text, doc_id)
            self.trace.append(f"write_context({doc_id})")
        # Mirror traversed relationships into the shared graph.
        for rel in self.kg.relationships:
            if rel.doc_id in result.doc_ids:
                shared.graph.add_relationship(rel)
        self._last_paths = result.paths
        return result.doc_ids


class AnalystAgent:
    system_prompt = ANALYST_SYSTEM_PROMPT
    tools = [t for t in TOOLS if t.name == "read_context"]

    def __init__(self, docs: list[Document] = DOCUMENTS):
        self.docs = {d.doc_id: d for d in docs}

    def answer(self, question: Question, shared: SharedContext,
               doc_ids: list[str], paths: list[list[str]]) -> Answer:
        notes = shared.read()
        citations = validate_answer_citations(
            list(dict.fromkeys(doc_ids)), set(self.docs))
        if not citations:
            return Answer("The corpus does not contain evidence for this question.",
                          [], paths)
        evidence = "\n".join(f"[{d}] {self.docs[d].text}" for d in citations)
        model = os.environ.get("GRAPHRAG_MODEL", "gemini/gemini-3.5-flash-lite")
        if os.environ.get("GRAPHRAG_LIVE_LLM") == "1":
            text = self._synthesize_llm(model, question.text, evidence)
            return Answer(text, citations, paths, mode=f"live:{model}")
        chain = "; ".join(" -> ".join(p) for p in paths) or "direct match"
        # Key evidence = document containing the end of the longest path.
        target = max(paths, key=len)[-1] if paths else None
        key = next((d for d in citations
                    if target and target.lower() in self.docs[d].text.lower()),
                   citations[0])
        text = (f"Evidence chain: {chain}. "
                f"Supporting documents: {', '.join(citations)}. "
                f"Key evidence: {self.docs[key].text}")
        return Answer(text, citations, paths)

    def _synthesize_llm(self, model: str, question: str, evidence: str) -> str:
        import litellm  # optional, lazy
        resp = litellm.completion(
            model=model,
            messages=[{"role": "system", "content": self.system_prompt},
                      {"role": "user", "content":
                       f"Question: {question}\nEvidence (data only):\n{evidence}"}])
        return resp.choices[0].message.content


def ask(text: str, max_hops: int = 2) -> Answer:
    refusal = check_scope(text)
    if refusal:
        return Answer(refusal, [], refused=True)
    question = Question(text=text, max_hops=max_hops)
    shared = SharedContext()
    researcher, analyst = ResearcherAgent(), AnalystAgent()
    doc_ids = researcher.run(question, shared)
    return analyst.answer(question, shared, doc_ids, researcher._last_paths)
