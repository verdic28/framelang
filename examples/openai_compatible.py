"""Run against an OpenAI-compatible endpoint; credentials are read from env."""
import os
from pathlib import Path
from framelang import FrameLangEngine, parse_task
from framelang.adapters import OpenAICompatibleAdapter

base_url = os.environ["FRAMELANG_BASE_URL"]  # e.g. your provider's documented /v1 base URL
model = os.environ["FRAMELANG_MODEL"]
api_key = os.getenv("FRAMELANG_API_KEY")
task = parse_task(Path(__file__).with_name("quickstart.fl").read_text(encoding="utf-8"))
result = FrameLangEngine(OpenAICompatibleAdapter(base_url, model, api_key)).run(
    task, "Invoice INV-204. Total INR 1,250. Currency INR."
)
print(result.to_dict())
raise SystemExit(0 if result.passed else 1)
