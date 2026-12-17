# Agent GraphRAG Lab — multi-hop questions need relationships, not just similar chunks

A complete, runnable GraphRAG agent project that answers questions whose
answer spans multiple documents and entities (for example, "which account
decision changed because of what the churn study found?") by combining
TF-IDF chunk retrieval with knowledge-graph traversal, and lets a researcher
agent and an analyst agent share findings through a common context graph
instead of passing whole transcripts — benchmarked fairly against chunk-only
RAG using the identical scorer and the identical document budget.

## The pain

Chunk RAG embeds documents, retrieves the most similar pieces, and answers.
That works for "find me relevant text". It struggles when the answer depends
on a relationship stated in a *different* document: document A reports a
problem, document B says that problem changed a decision. The question
mentions A; the answer lives in B, which may share almost no words with the
question. Similarity alone has no reason to fetch B. A graph does: A → problem
→ decision is a path.

## What is built

- **Entity/relationship extraction** (`extraction.py`): deterministic
  extractor (Title-Case entities + relation verbs, with per-edge document
  provenance) plus an optional LLM extractor via LiteLLM whose JSON output
  is parsed into typed schemas and validated.
- **Knowledge graph** (`graph.py`): pure-Python graph, BFS multi-hop
  traversal returning the exact entity path used.
- **Retrieval** (`retrieval.py`): TF-IDF chunk search (the baseline) and
  GraphRAG, which seeds traversal from entities in the question/top chunks
  and may swap in relationship-neighbor documents — capped at the same `k`.
- **Two agents, one shared context graph** (`agent.py`, prompts in
  `prompts.py`, typed tools in `tools.py`): the researcher searches,
  traverses, and writes findings into the shared context; the analyst reads
  that context and answers with citations. No transcript hand-off.
- **Guardrails**: scope lock (corpus questions only), prompt-injection
  screening of questions, documents, and shared-context notes, typed
  schemas for all input, deterministic deciding core, and citation
  validation (invented citations are dropped before display).
- **Provider-agnostic LLM layer**: LiteLLM, model from `GRAPHRAG_MODEL`
  (default `gemini/gemini-3.5-flash-lite`, free tier). Set
  `GRAPHRAG_LIVE_LLM=1` with a provider key for live synthesis; without it,
  answers are extractive and labeled `offline-deterministic`.

## Run it (one command, no key needed)

```bash
python3 examples/demo.py            # prompt + multi-hop answer + benchmark
python3 examples/demo.py benchmark  # benchmark only
python3 -m unittest discover -s tests -v
```

## Fair benchmark — honest numbers

Same corpus (20 documents with vocabulary-sharing distractors), same TF-IDF
scorer, same budget `k=4` documents for both methods. 6 multi-hop questions,
2 single-hop controls, 1 negative (not in corpus).

| Question type | Chunk-only RAG | GraphRAG |
|---|---|---|
| Multi-hop answer found | 5/6 (0.833) | 6/6 (1.0) |
| Multi-hop gold-doc recall | 0.917 | 1.0 |
| Single-hop answer found | 2/2 | 2/2 (graph adds nothing) |
| Negative (not in corpus) | not found | not found |

Read this honestly: chunk RAG is already strong here — it gets 5 of 6
multi-hop answers because the hop document often still ranks in the top 4.
The graph's win is the remaining case, where the answer document shares too
little vocabulary with the question, plus an explicit evidence path
(`Q3 Churn Study -> Slow Onboarding Delays -> Harbor Retail Renewal`) that
chunk retrieval cannot show. On single-hop questions the graph adds cost and
noise documents for zero benefit — use it when questions are relational,
not by default. This is a 20-document pilot, not a production benchmark;
extraction is pattern-based, so entities/relations phrased differently will
be missed (the LLM extractor exists for that, untested offline).

## Layout

```
src/agent_graphrag_lab/
  prompts.py     system prompts, separate and inspectable
  schemas.py     typed Document/Entity/Relationship/Question/Answer
  guardrails.py  scope lock + injection screening + citation gate
  extraction.py  deterministic + optional LLM extraction
  graph.py       knowledge graph + BFS traversal
  retrieval.py   TF-IDF baseline + GraphRAG (same budget)
  corpus.py      sample documents + benchmark questions
  benchmark.py   fair chunk-vs-graph comparison
  tools.py       typed tool definitions
  agent.py       researcher + analyst + shared context graph
  cli.py         demo CLI (shows the prompt)
tests/           17 unittest tests, no external dependencies
examples/demo.py one-command demo
```

Why no framework: the graph, traversal, and fairness contract are the point;
pure stdlib keeps every number reproducible with zero installs. LiteLLM is
the only optional dependency, for the live model layer.
