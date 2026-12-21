"""Run the quickstart contract against a locally running Ollama model."""
import os
from pathlib import Path
from framelang import FrameLangEngine, parse_task
from framelang.adapters import OllamaAdapter

host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
model = os.getenv("OLLAMA_MODEL", "qwen3:1.7b")
task = parse_task(Path(__file__).with_name("quickstart.fl").read_text(encoding="utf-8"))
result = FrameLangEngine(OllamaAdapter(host=host, model=model)).run(
    task, "Invoice INV-204. Total INR 1,250. Currency INR."
)
print(result.to_dict())
raise SystemExit(0 if result.passed else 1)
