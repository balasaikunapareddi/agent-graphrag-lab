"""Build-your-own-app API: bring documents, ask questions, get evidence.

    from agent_graphrag_lab import GraphRAGApp
    app = GraphRAGApp.from_texts({
        "policy": "Enterprise Discount Policy limits discounts ...",
        "exceptions": "Strategic Account Exceptions allow ...",
    })
    answer = app.ask("Who can get a deeper discount?")
    print(answer.text, answer.citations, answer.paths)
"""
from __future__ import annotations
from .agent import AnalystAgent, ResearcherAgent, SharedContext
from .guardrails import check_scope
from .retrieval import GraphRetriever, TfidfIndex
from .schemas import Answer, Document, Question, RetrievalResult


class GraphRAGApp:
    """Standalone GraphRAG over your own documents (no framework lock-in)."""

    def __init__(self, documents: list[Document]):
        if not documents:
            raise ValueError("at least one document is required")
        ids = [d.doc_id for d in documents]
        if len(ids) != len(set(ids)):
            raise ValueError("document ids must be unique")
        self.documents = list(documents)
        self._researcher = ResearcherAgent(self.documents)
        self._analyst = AnalystAgent(self.documents)

    @classmethod
    def from_texts(cls, texts: dict[str, str]) -> "GraphRAGApp":
        """texts: {doc_id: text} — title defaults to the doc_id."""
        return cls([Document(doc_id=k, title=k, text=v)
                    for k, v in texts.items()])

    @classmethod
    def from_records(cls, records: list[dict]) -> "GraphRAGApp":
        """records: [{'id':..., 'title':..., 'text':...}, ...]"""
        return cls([Document(doc_id=str(r["id"]),
                             title=str(r.get("title", r["id"])),
                             text=str(r["text"])) for r in records])

    def ask(self, question: str, max_hops: int = 2) -> Answer:
        refusal = check_scope(question)
        if refusal:
            return Answer(refusal, [], refused=True)
        q = Question(text=question, max_hops=max_hops)
        shared = SharedContext()
        doc_ids = self._researcher.run(q, shared)
        return self._analyst.answer(q, shared, doc_ids,
                                    self._researcher._last_paths)

    def compare(self, question: str, k: int = 4) -> dict[str, RetrievalResult]:
        """Same-budget chunk-only vs GraphRAG retrieval, for your own data."""
        return {
            "chunk": TfidfIndex(self.documents).search(question, k=k),
            "graph": GraphRetriever(self.documents,
                                    self._researcher.kg).search(question, k=k),
        }

    @property
    def entities(self) -> list[str]:
        return sorted(self._researcher.kg.entities)

    @property
    def relationships(self):
        return list(self._researcher.kg.relationships)
