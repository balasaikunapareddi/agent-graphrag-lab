"""Fair baseline comparison: chunk-only TF-IDF RAG vs GraphRAG.

Both get the same corpus, same TF-IDF scorer, same document budget k.
Metric per question: is the answer entity present in the retrieved
documents, and what fraction of gold supporting documents were retrieved?
Single-hop and negative questions are included so the graph can also
*not* help — those rows are reported, not hidden.
"""
from __future__ import annotations
from .corpus import DOCUMENTS, HARD_DOCUMENTS, HARD_QUESTIONS, QUESTIONS
from .extraction import build_graph
from .retrieval import GraphRetriever, TfidfIndex


def run_benchmark(k: int = 4, documents=None, questions=None) -> dict:
    documents = DOCUMENTS if documents is None else documents
    questions = QUESTIONS if questions is None else questions
    docs = {d.doc_id: d for d in documents}
    baseline = TfidfIndex(documents)
    graph = GraphRetriever(documents, build_graph(documents))
    rows = []
    for q in questions:
        row = {"question": q["text"], "kind": q["kind"], "answer": q["answer"]}
        for name, result in (("chunk", baseline.search(q["text"], k=k)),
                             ("graph", graph.search(q["text"], k=k))):
            text = " ".join(docs[d].text for d in result.doc_ids)
            row[name] = {
                "docs": result.doc_ids,
                "answer_found": q["answer"].lower() in text.lower() and bool(q["gold"]),
                "gold_recall": (len(set(result.doc_ids) & set(q["gold"])) / len(q["gold"])
                                if q["gold"] else 0.0),
            }
        rows.append(row)

    def agg(kind: str | None) -> dict:
        sel = [r for r in rows if kind is None or r["kind"] == kind]
        out = {}
        for name in ("chunk", "graph"):
            out[name] = {
                "answer_rate": round(sum(r[name]["answer_found"] for r in sel) / len(sel), 3) if sel else 0,
                "gold_recall": round(sum(r[name]["gold_recall"] for r in sel) / len(sel), 3) if sel else 0,
            }
        return out

    return {"k": k, "rows": rows,
            "multi_hop": agg("multi"), "single_hop": agg("single"),
            "overall_answerable": agg(None)}


def format_benchmark(result: dict) -> str:
    lines = [f"Benchmark (k={result['k']} docs for BOTH methods, same TF-IDF scorer)"]
    for r in result["rows"]:
        lines.append(
            f"[{r['kind']:8}] chunk docs={r['chunk']['docs']} answer={r['chunk']['answer_found']} | "
            f"graph docs={r['graph']['docs']} answer={r['graph']['answer_found']} | {r['question']}")
    for label, key in (("Multi-hop", "multi_hop"), ("Single-hop", "single_hop")):
        a = result[key]
        lines.append(f"{label}: chunk answer_rate={a['chunk']['answer_rate']} "
                     f"gold_recall={a['chunk']['gold_recall']} | "
                     f"graph answer_rate={a['graph']['answer_rate']} "
                     f"gold_recall={a['graph']['gold_recall']}")
    return "\n".join(lines)


def run_hard_benchmark(k: int = 4) -> dict:
    """Vocabulary-trap stress set: topical distractors fill the chunk
    budget; the answer document shares almost no words with the question
    and is reachable only through a relationship hop. Same scorer and
    same k for both methods as the standard benchmark."""
    return run_benchmark(k=k, documents=HARD_DOCUMENTS,
                         questions=HARD_QUESTIONS)
