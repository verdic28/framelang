"""Run a simple FrameLang task through a native Gemini model.

Set GEMINI_API_KEY in the environment and install ``pip install -e '.[gemini]'``.
"""
import os

from framelang import FrameLangEngine, parse_task
from framelang.adapters import GeminiAdapter


def main() -> None:
    task = parse_task('''
    task "gemini-json-example" {
      objective = "Return a strict JSON object with a greeting and language."
      request = "Say hello in French. Return keys greeting and language."
      invariants = ["json", "json_schema"]
      output {
        format = "json"
        schema = {
          type: "object",
          required: ["greeting", "language"],
          properties: {greeting: {type: "string"}, language: {type: "string"}},
          additionalProperties: false
        }
      }
      budget { max_attempts = 2; max_output_tokens = 120; max_total_output_tokens = 240; max_wall_seconds = 60 }
    }
    ''')
    model = os.environ.get("GEMINI_MODEL")
    if not model:
        raise SystemExit("Set GEMINI_MODEL to a model identifier currently enabled for your Gemini API key.")
    adapter = GeminiAdapter(model=model)
    result = FrameLangEngine(adapter).run(task)
    print(result.to_dict())
    if not result.passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
