"""Retrieval: TF-IDF chunk RAG (baseline) vs GraphRAG (same budget).

Fairness contract: both methods return at most `k` documents, both use the
identical TF-IDF scorer over the identical corpus. GraphRAG may *swap in*
documents reached by traversing relationships from seed entities found in the
question / top chunks, ranked by (graph proximity, TF-IDF). It gets no extra
context budget — that is the whole point of the comparison.
"""
from __future__ import annotations
import math
import re
from collections import Counter
from .graph import KnowledgeGraph
from .schemas import Document, RetrievalResult

_STOP = set("the a an and or of to in for on with was were is are which what who "
            "did does do how why when where that this from by at as it its".split())


def _tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower())
            if t not in _STOP and len(t) > 2]


class TfidfIndex:
    def __init__(self, docs: list[Document]):
        self.docs = {d.doc_id: d for d in docs}
        self._tf = {d.doc_id: Counter(_tokens(d.title + " " + d.text)) for d in docs}
        df = Counter()
        for tf in self._tf.values():
            df.update(tf.keys())
        n = len(docs)
        self._idf = {t: math.log((n + 1) / (c + 1)) + 1.0 for t, c in df.items()}

    def score(self, query: str, doc_id: str) -> float:
        q = Counter(_tokens(query))
        tf = self._tf[doc_id]
        return sum(q[t] * tf.get(t, 0) * self._idf.get(t, 1.0) ** 2 for t in q)

    def search(self, query: str, k: int = 4) -> RetrievalResult:
        ranked = sorted(self.docs, key=lambda d: self.score(query, d), reverse=True)
        top = [d for d in ranked[:k] if self.score(query, d) > 0]
        return RetrievalResult(top, {d: round(self.score(query, d), 3) for d in top})


class GraphRetriever:
    def __init__(self, docs: list[Document], graph: KnowledgeGraph):
        self.index = TfidfIndex(docs)
        self.graph = graph
        self.docs = self.index.docs

    def search(self, query: str, k: int = 4, max_hops: int = 2) -> RetrievalResult:
        base = self.index.search(query, k=k)
        seeds = self.graph.find_entity_in_text(query)
        for doc_id in base.doc_ids[:2]:
            seeds += self.graph.find_entity_in_text(self.docs[doc_id].text)
        seeds = list(dict.fromkeys(seeds))
        if not seeds or max_hops == 0:
            return base
        paths = self.graph.traverse(seeds, max_hops=max_hops)
        doc_entities = self.graph.docs_for_entities(paths.keys())

        def graph_score(doc_id: str) -> float:
            ents = doc_entities.get(doc_id, [])
            if not ents:
                return 0.0
            # Closer entities (shorter path) count more.
            return sum(1.0 / len(paths[e]) for e in ents)

        candidates = set(base.doc_ids) | set(doc_entities)
        ranked = sorted(
            candidates,
            key=lambda d: (graph_score(d), self.index.score(query, d)),
            reverse=True,
        )
        top = ranked[:k]
        used_paths = [paths[e] for d in top for e in doc_entities.get(d, [])
                      if len(paths[e]) > 1]
        return RetrievalResult(
            top,
            {d: round(graph_score(d), 3) for d in top},
            paths=[list(p) for p in dict.fromkeys(tuple(p) for p in used_paths)],
        )
