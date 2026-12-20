"""Build an app on top in ~20 lines: python3 examples/build_your_app.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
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
print(answer.text)
print("Citations:", answer.citations)
print("Evidence paths:", answer.paths)
print("Chunk vs graph:", {k: v.doc_ids for k, v in
      app.compare("Who can request a deeper discount?").items()})
