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
python3 examples/demo.py            # prompt + multi-hop answer + benchmark
python3 examples/build_your_app.py  # build an app on your own documents
python3 -m unittest discover -s tests -v
```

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

![Worked example: the evidence path](assets/worked-example.png)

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

## Fair benchmark — honest numbers

Same 20-document corpus (with vocabulary-sharing distractors), same TF-IDF
scorer, same budget `k=4` documents for **both** methods. 6 multi-hop
questions, 2 single-hop controls, 1 negative (answer not in corpus).

| Question type | Chunk-only RAG | GraphRAG |
|---|---|---|
| Multi-hop answer found | 5/6 (0.833) | **6/6 (1.0)** |
| Multi-hop gold-document recall | 0.917 | **1.0** |
| Single-hop answer found | 2/2 | 2/2 (graph adds nothing) |
| Negative (not in corpus) | not found | not found |

Read this honestly: chunk RAG is already strong — it gets 5 of 6 because
the hop document often still ranks in the top 4. The graph's win is the
remaining case (the pricing-exception question above), where the answer
document shares too little vocabulary with the question, **plus** an
explicit evidence path chunk retrieval cannot show. This is a
20-document pilot measuring whether retrieved documents contain the
answer — not a production benchmark, and not a comparison against
agentic RAG. Reproduce it: `python3 examples/demo.py benchmark`.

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
examples/        demo.py (one command) · build_your_app.py (your documents)
tests/           19 unittest tests, no external dependencies
assets/          concept + worked-example diagrams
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
