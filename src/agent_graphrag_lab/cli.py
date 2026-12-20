"""CLI demo: shows the system prompt, runs a multi-hop question, benchmark."""
from __future__ import annotations
import sys
from .agent import ask
from .benchmark import format_benchmark, run_benchmark, run_hard_benchmark
from .prompts import RESEARCHER_SYSTEM_PROMPT


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    if argv and argv[0] == "benchmark":
        print("Standard set:")
        print(format_benchmark(run_benchmark()))
        print("\nHard set (vocabulary trap):")
        print(format_benchmark(run_hard_benchmark()))
        return 0
    question = " ".join(argv) or \
        "Which account decision changed because of what the Q3 Churn Study found?"
    print("=== Researcher system prompt ===")
    print(RESEARCHER_SYSTEM_PROMPT)
    print(f"=== Question ===\n{question}\n")
    ans = ask(question)
    print(f"=== Answer ({ans.mode}) ===\n{ans.text}")
    print(f"Citations: {ans.citations}")
    print(f"Paths: {ans.paths}")
    print("\n=== Baseline vs GraphRAG ===")
    print(format_benchmark(run_benchmark()))
    print("\n=== Hard set: where similarity search fails ===")
    print(format_benchmark(run_hard_benchmark()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
