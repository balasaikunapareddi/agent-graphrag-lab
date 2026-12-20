"""Local UI: python3 examples/ui.py  ->  http://127.0.0.1:8765
Live model: GRAPHRAG_LIVE_LLM=1 GEMINI_API_KEY=... python3 examples/ui.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from agent_graphrag_lab.ui import main

if __name__ == "__main__":
    raise SystemExit(main())
