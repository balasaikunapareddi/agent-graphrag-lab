"""Pure-python knowledge graph (no external dependency)."""
from __future__ import annotations
from collections import defaultdict, deque
from .schemas import Relationship


class KnowledgeGraph:
    def __init__(self):
        self._edges: list[Relationship] = []
        self._adj: dict[str, list[Relationship]] = defaultdict(list)
        self._entities: set[str] = set()

    def add_entity(self, name: str) -> None:
        self._entities.add(name)

    def add_relationship(self, rel: Relationship) -> None:
        if rel in self._edges:
            return
        self._edges.append(rel)
        self._entities.update({rel.source, rel.target})
        self._adj[rel.source].append(rel)
        # Undirected traversal: relationships are navigable both ways,
        # direction is preserved on the edge itself.
        self._adj[rel.target].append(rel)

    @property
    def entities(self) -> set[str]:
        return set(self._entities)

    @property
    def relationships(self) -> list[Relationship]:
        return list(self._edges)

    def neighbors(self, entity: str) -> list[Relationship]:
        return list(self._adj.get(entity, []))

    def traverse(self, seeds: list[str], max_hops: int = 2) -> dict[str, list[str]]:
        """BFS from seed entities. Returns entity -> shortest entity path."""
        paths: dict[str, list[str]] = {s: [s] for s in seeds if s in self._entities}
        queue = deque(paths.items())
        while queue:
            entity, path = queue.popleft()
            if len(path) - 1 >= max_hops:
                continue
            for rel in self._adj.get(entity, []):
                nxt = rel.target if rel.source == entity else rel.source
                if nxt not in paths:
                    paths[nxt] = path + [nxt]
                    queue.append((nxt, paths[nxt]))
        return paths

    def docs_for_entities(self, entities) -> dict[str, list[str]]:
        """Map doc_id -> entities whose relationships that doc asserted."""
        wanted = set(entities)
        out: dict[str, list[str]] = defaultdict(list)
        for rel in self._edges:
            for e in (rel.source, rel.target):
                if e in wanted and e not in out[rel.doc_id]:
                    out[rel.doc_id].append(e)
        return dict(out)

    def find_entity_in_text(self, text: str) -> list[str]:
        low = text.lower()
        return sorted([e for e in self._entities if e.lower() in low],
                      key=len, reverse=True)
