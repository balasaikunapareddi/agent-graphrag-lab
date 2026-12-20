# Agent GraphRAG Lab

**Your AI found the policy. It missed the exception.**

A customer asks for a 20% discount. Your AI assistant finds the pricing
document — discounts above 15% did not improve conversion — and says no.
But a separate document says strategic accounts can still request deeper
discounts. Both documents were available. The AI missed the one that
mattered, because nothing connected them.

This repo is a complete, runnable GraphRAG agent that fixes exactly that:
it keeps normal document search, adds a **relationship map** between
documents, and follows the path — with citations and the evidence chain
shown. Pure Python, zero required dependencies, one command to run.

![Traditional RAG vs GraphRAG](assets/concept.png)

## Quickstart (one command, no API key)

```bash
git clone https://github.com/balasaikunapareddi/agent-graphrag-lab
cd agent-graphrag-lab
python3 examples/demo.py            # prompt + multi-hop answer + benchmarks
python3 examples/ui.py              # UI: traditional vs GraphRAG side by side
python3 examples/build_your_app.py  # build an app on your own documents
python3 -m unittest discover -s tests -v
```

**Test it yourself in the UI** — open http://127.0.0.1:8765 after
`python3 examples/ui.py`. Pick any hard-set question and watch traditional
RAG fill its 4-document budget with meeting notes, dashboards and FAQs
while GraphRAG follows the relationship path to the answer, with
citations, the evidence chain, and both system prompts visible on the page.

![UI: traditional RAG vs GraphRAG side by side](assets/ui-screenshot.png)

**Live model in the UI** (real LLM synthesis, nothing mocked):

```bash
pip install .[llm]
GRAPHRAG_LIVE_LLM=1 GEMINI_API_KEY=... python3 examples/ui.py
# or: GRAPHRAG_MODEL=openai/gpt-4o-mini OPENAI_API_KEY=... GRAPHRAG_LIVE_LLM=1 python3 examples/ui.py
```

Without a key the UI still runs fully offline and labels answers
`offline-deterministic` — it never pretends to be a live model.

## First, the context (plain English)

**RAG** (Retrieval-Augmented Generation) is how an AI assistant looks up
relevant information in your documents before answering.

| Approach | How it searches | Where it breaks |
|---|---|---|
| **Traditional RAG** | Cuts documents into chunks, finds chunks most *similar* to your question | The answer lives in a document that shares almost no words with the question, so similarity never fetches it |
| **Agentic RAG** | An agent searches again, refines the question, looks for more | Better searching still needs a way to *discover* connections between documents |
| **GraphRAG (this repo)** | Chunk search **plus** a relationship map; follows entity → relationship → entity paths | Adds extraction cost/complexity; pointless for simple single-document questions |

Think of it as giving the AI a map, not just a search box:

```text
Pricing Experiment Results
        ↓  influenced
Enterprise Discount Policy
        ↓  approved
Strategic Account Exceptions   ← the document similarity search missed
```

![Architecture](assets/architecture.png)

## Build an application on top of it

Bring your own documents; get cited answers with evidence paths:

```python
from agent_graphrag_lab import GraphRAGApp

app = GraphRAGApp.from_texts({
    "experiment": "Pricing Experiment Results influenced Enterprise Discount Policy. "
                  "Discounts above 15% did not improve conversion.",
    "policy": "Enterprise Discount Policy approved Strategic Account Exceptions. "
              "Standard discounts are capped at 15%.",
    "exceptions": "Strategic Account Exceptions allow named strategic "
                  "accounts to request deeper discounts with finance approval.",
})

answer = app.ask("Who can still request a deeper discount than the policy cap?")
print(answer.text)       # evidence chain + key evidence
print(answer.citations)  # ['policy', 'experiment', 'exceptions']
print(answer.paths)      # entity paths the graph followed

# Measure chunk-only vs GraphRAG on YOUR data, same document budget:
print({k: v.doc_ids for k, v in app.compare("deeper discount?").items()})
```

Install as a library with `pip install .` (add `.[llm]` for live models).
`GraphRAGApp.from_records([...])` accepts `{"id", "title", "text"}` dicts
from your database or API. Full runnable version:
[`examples/build_your_app.py`](examples/build_your_app.py).

## Architecture

```mermaid
flowchart LR
    Q[Question] --> G[Guardrails<br/>scope lock + injection screen]
    G --> R[Researcher agent]
    R --> C[TF-IDF chunk search]
    R --> T[Graph traversal<br/>entity paths]
    C --> S[(Shared context graph<br/>findings + provenance)]
    T --> S
    S --> A[Analyst agent]
    A --> V[Citation validation<br/>invented citations dropped]
    V --> Ans[Cited answer + evidence path]
    D[Your documents] --> E[Entity/relationship extraction]
    E --> KG[(Knowledge graph)]
    KG --> T
```

Two agents, one shared context graph: the researcher searches, traverses,
and writes findings with provenance; the analyst reads that structured
context instead of re-reading a whole transcript, and answers with
citations. System prompts live in their own inspectable module
(`prompts.py`); tools are typed (`tools.py`); the deciding core —
retrieval, traversal, guardrails, citation checks — is deterministic code.
An LLM, when configured, only synthesizes prose from retrieved evidence.

**Live model (optional):** provider-agnostic via LiteLLM, model from
`GRAPHRAG_MODEL` (default `gemini/gemini-3.5-flash-lite`, free tier).
Set `GRAPHRAG_LIVE_LLM=1` with a provider key. Without it, answers are
extractive and honestly labeled `offline-deterministic` — never presented
as a live model.

## Fair benchmark — honest numbers, including where similarity fails

Two sets, same TF-IDF scorer and same budget `k=4` documents for **both**
methods in each. Reproduce: `python3 examples/demo.py benchmark`.

**Standard set** (20 documents, mild distractors):

| Question type | Chunk-only RAG | GraphRAG |
|---|---|---|
| Multi-hop answer found | 5/6 | **6/6** |
| Multi-hop gold-document recall | 0.917 | **1.0** |
| Single-hop answer found | 2/2 | 2/2 (graph adds nothing) |
| Negative (not in corpus) | not found | not found |

Chunk RAG is already strong here — the hop document usually still ranks
in the top 4. So we built the set that actually breaks it:

**Hard set — the vocabulary trap** (50 documents). Real document stores
are full of meeting notes, dashboards, training pages and FAQs that
*mention* a topic. Those share vocabulary with your question, so
similarity search fills its whole budget with them. The answer document,
written by another team in different words, is only reachable through a
relationship. Eight such chains: discount exception, churn → renewal,
outage → rewrite, audit → upgrade, ticket surge → rotation, crash →
release, discharge → pharmacist callback, supplier → EV launch.

![Eight hard cases: chunk missed, graph found](assets/worked-example.png)

| Question type | Chunk-only RAG | GraphRAG |
|---|---|---|
| Multi-hop answer found | **0/8** | **8/8** |
| Multi-hop gold-document recall | 0.0 | **1.0** |
| Single-hop answer found | 2/2 | 2/2 (graph adds nothing) |
| Negative (not in corpus) | not found | not found |

Read this honestly: the hard set is a stress test of one specific,
common failure mode — topical noise crowding out the answer document —
not a production benchmark and not a comparison against agentic RAG
(an agent that searches repeatedly still needs a way to discover the
connection). The standard set above shows the milder everyday case.
Both sets, the scorer, and the budget are in the repo so you can check
the fairness yourself.

## When to use it — and when not to

- ✅ Questions like *"why did this change?"*, *"what did that affect?"*,
  *"which decision came from which finding?"* — answers spanning documents.
- ✅ You need an auditable evidence path, not just retrieved chunks.
- ❌ Simple lookups ("what is the refund window?") — chunk RAG is enough;
  the graph adds cost and noise documents for zero benefit.
- ❌ Very large corpora without real extraction: the default extractor is
  pattern-based (Title-Case entities + relation verbs), so differently
  phrased relationships will be missed. An optional LLM extractor
  (typed-schema validated) is included for that case.

## Guardrails (on by default)

- **Scope lock** — answers corpus questions only; off-scope asks refused.
- **Prompt-injection defense** — questions, documents, and shared-context
  notes are screened; input is parsed into typed schemas, never executed;
  the deciding core is deterministic code an LLM cannot steer.
- **Citation gate** — invented citations are dropped before display;
  unknown questions return no fake evidence.
- **Honest mode label** — offline extractive vs live model is always stated.

## Repository layout

```text
src/agent_graphrag_lab/
  app.py         GraphRAGApp — build your application on this
  prompts.py     system prompts, separate and inspectable
  schemas.py     typed Document / Entity / Relationship / Question / Answer
  guardrails.py  scope lock + injection screening + citation gate
  extraction.py  deterministic + optional LLM extraction (with provenance)
  graph.py       knowledge graph + BFS multi-hop traversal
  retrieval.py   TF-IDF baseline + GraphRAG (same budget)
  corpus.py      sample documents + benchmark questions
  benchmark.py   fair chunk-vs-graph comparison
  tools.py       typed tool definitions
  agent.py       researcher + analyst + shared context graph
  cli.py         demo CLI (shows the prompt)
examples/        demo.py · ui.py (side-by-side UI) · build_your_app.py
tests/           20 unittest tests, no external dependencies
assets/          concept + worked-example + architecture diagrams, UI screenshot
```

Why no framework: the graph, traversal, and fairness contract are the
point; pure stdlib keeps every number reproducible with zero installs.
LiteLLM is the only optional dependency, for the live model layer.

## Contributing

Issues and PRs welcome — especially harder multi-hop corpora where the
graph *loses*, extraction improvements, and fair-baseline critiques.
Run `python3 -m unittest discover -s tests -v` before submitting.
See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT — see [LICENSE](LICENSE). Build on it freely; a star helps others
find it. ⭐
