# Contributing

Thanks for helping make this lab more honest and more useful.

- Run tests first: `python3 -m unittest discover -s tests -v`
- Keep the fairness contract: same corpus, same scorer, same document
  budget for chunk-only RAG and GraphRAG. Report control/negative rows.
- New benchmark questions need gold document ids and a stated answer.
- Guardrails stay on: scope lock, injection screening, citation gate.
- No live-model claims without a live run; label offline results as such.
