"""Local UI: traditional RAG vs GraphRAG, side by side.

Run:  python3 examples/ui.py            # http://127.0.0.1:8765
Live model synthesis (optional, real LLM via LiteLLM):
      pip install .[llm]
      GRAPHRAG_LIVE_LLM=1 GEMINI_API_KEY=... python3 examples/ui.py
      # or GRAPHRAG_MODEL=openai/gpt-4o-mini OPENAI_API_KEY=...

The page shows the system prompt, both retrievers' documents under the
same k=4 budget, citations, and the evidence path. Without a live key
the answer is extractive and labeled offline-deterministic.
"""
from __future__ import annotations
import html
import os
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

from .agent import AnalystAgent, ResearcherAgent, SharedContext
from .benchmark import run_benchmark, run_hard_benchmark
from .corpus import HARD_DOCUMENTS, HARD_QUESTIONS
from .extraction import build_graph
from .guardrails import check_scope
from .prompts import ANALYST_SYSTEM_PROMPT, RESEARCHER_SYSTEM_PROMPT
from .retrieval import GraphRetriever, TfidfIndex
from .schemas import Question

DOCS = {d.doc_id: d for d in HARD_DOCUMENTS}
CHUNK = TfidfIndex(HARD_DOCUMENTS)
GRAPH = GraphRetriever(HARD_DOCUMENTS, build_graph(HARD_DOCUMENTS))
DEFAULT_Q = HARD_QUESTIONS[0]["text"]


def compare(question: str) -> dict:
    chunk = CHUNK.search(question, k=4)
    graph = GRAPH.search(question, k=4)
    shared = SharedContext()
    researcher = ResearcherAgent(HARD_DOCUMENTS)
    analyst = AnalystAgent(HARD_DOCUMENTS)
    q = Question(text=question)
    doc_ids = researcher.run(q, shared)
    answer = analyst.answer(q, shared, doc_ids, researcher._last_paths)
    return {"chunk": chunk, "graph": graph, "answer": answer}


def _doc_list(ids):
    items = "".join(
        f"<li><b>[{html.escape(i)}]</b> {html.escape(DOCS[i].text)}</li>"
        for i in ids) or "<li><i>no documents</i></li>"
    return f"<ol>{items}</ol>"


def render(question: str = DEFAULT_Q) -> str:
    refusal = check_scope(question)
    if refusal:
        body = f"<p class='warn'>{html.escape(refusal)}</p>"
        result = None
    else:
        result = compare(question)
        paths = "<br>".join(" → ".join(map(html.escape, p))
                             for p in result["graph"].paths) or "direct match"
        body = f"""
        <div class="cols">
          <section><h2>Traditional RAG (chunk similarity)</h2>
            <p>Top 4 documents by similarity to your question:</p>
            {_doc_list(result['chunk'].doc_ids)}</section>
          <section><h2>GraphRAG (similarity + relationship map)</h2>
            <p>Same 4-document budget, re-ranked by evidence path:</p>
            {_doc_list(result['graph'].doc_ids)}
            <h3>Evidence path</h3><p>{paths}</p></section>
        </div>
        <section><h2>Answer <small>({html.escape(result['answer'].mode)})</small></h2>
          <p>{html.escape(result['answer'].text)}</p>
          <p>Citations: {html.escape(', '.join(result['answer'].citations))}</p>
        </section>"""
    hard, std = run_hard_benchmark(), run_benchmark()
    options = "".join(
        f"<option value=\"{html.escape(q['text'])}\">{html.escape(q['text'])}</option>"
        for q in HARD_QUESTIONS)
    live = os.environ.get("GRAPHRAG_LIVE_LLM") == "1"
    model = os.environ.get("GRAPHRAG_MODEL", "gemini/gemini-3.5-flash-lite")
    return f"""<!doctype html><html><head><meta charset="utf-8">
<title>Agent GraphRAG Lab — traditional vs GraphRAG</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1100px;margin:2rem auto;
padding:0 1rem;color:#16324a;background:#f4f8fb}} .cols{{display:grid;
grid-template-columns:1fr 1fr;gap:1rem}} section{{background:#fff;border:1px
solid #c9d9e6;border-radius:12px;padding:1rem}} input,select{{width:100%;
padding:.6rem;margin:.3rem 0}} button{{padding:.6rem 1.2rem}} pre{{white-space:
pre-wrap;background:#eaf2f8;padding:1rem;border-radius:8px}} .warn{{color:#a33}}
</style></head><body>
<h1>Your AI found the policy. It missed the exception.</h1>
<p>Ask a question whose answer spans documents. Both methods get the same
4-document budget. Mode: <b>{'LIVE model: ' + html.escape(model) if live
else 'offline-deterministic (set GRAPHRAG_LIVE_LLM=1 + a provider key for live synthesis)'}</b></p>
<form method="get"><label>Try a hard-set question
<select name="q">{options}</select></label>
<label>…or type your own<input name="custom" placeholder="Your question"></label>
<button>Compare</button></form>
<p><b>Question:</b> {html.escape(question)}</p>{body}
<section><h2>Benchmark (rerun on every page load)</h2>
<p>Standard set multi-hop: chunk {std['multi_hop']['chunk']['answer_rate']}
vs GraphRAG {std['multi_hop']['graph']['answer_rate']} ·
Hard vocabulary-trap set multi-hop: chunk
{hard['multi_hop']['chunk']['answer_rate']} vs GraphRAG
{hard['multi_hop']['graph']['answer_rate']} ·
Single-hop both {hard['single_hop']['graph']['answer_rate']}</p></section>
<section><h2>System prompts (inspectable)</h2>
<h3>Researcher</h3><pre>{html.escape(RESEARCHER_SYSTEM_PROMPT)}</pre>
<h3>Analyst</h3><pre>{html.escape(ANALYST_SYSTEM_PROMPT)}</pre></section>
</body></html>"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        params = parse_qs(urlparse(self.path).query)
        question = (params.get("custom", [""])[0].strip()
                    or params.get("q", [DEFAULT_Q])[0])
        page = render(question).encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(page)))
        self.end_headers()
        self.wfile.write(page)

    def log_message(self, *args):
        pass


def main(port: int = 8765) -> int:
    print(f"Agent GraphRAG Lab UI: http://127.0.0.1:{port}")
    HTTPServer(("127.0.0.1", port), Handler).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
