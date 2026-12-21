"""Minimal hosted playground. Never expose provider keys to the browser."""
from __future__ import annotations
import os
import gradio as gr
from framelang import FrameLangEngine, parse_task
from framelang.adapters import OpenAICompatibleAdapter

DEFAULT_SPEC = '''task "playground" {
  driver = "json"
  objective = "Return a valid JSON object with a short answer."
  request = "Answer the user's question as JSON with keys answer and confidence."
  output {
    format = "json"
    schema = {type: "object", required: ["answer", "confidence"], properties: {answer: {type: "string"}, confidence: {type: "number", minimum: 0, maximum: 1}}, additionalProperties: false}
  }
  budget { max_attempts = 2; max_output_tokens = 350; max_total_output_tokens = 700 }
}'''

def run_contract(spec_text: str, user_question: str):
    base_url = os.getenv("FRAMELANG_BASE_URL")
    model = os.getenv("FRAMELANG_MODEL")
    if not base_url or not model:
        return {"error": "Configure FRAMELANG_BASE_URL and FRAMELANG_MODEL in Space Settings."}
    try:
        if len(spec_text.encode("utf-8")) > 32 * 1024:
            return {"error": "Contract is too large for the public demo (32 KiB maximum)."}
        if len(user_question.encode("utf-8")) > 8 * 1024:
            return {"error": "Input is too large for the public demo (8 KiB maximum)."}
        task = parse_task(spec_text)
        # Demo-level caps protect the configured provider account from unbounded
        # budgets in a user-edited .fl file. This is not a substitute for auth/rate limits.
        if task.budget.max_attempts > 2 or task.budget.max_output_tokens > 500 or task.budget.max_total_output_tokens > 1000 or task.budget.max_wall_seconds > 45:
            return {"error": "Demo limits: at most 2 attempts, 500 tokens/call, 1,000 total tokens and 45 seconds."}
        adapter = OpenAICompatibleAdapter(base_url, model, os.getenv("FRAMELANG_API_KEY"))
        result = FrameLangEngine(adapter, request_timeout_seconds=45).run(task, user_question)
        return result.to_dict()
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}

with gr.Blocks(title="FrameLang Playground") as demo:
    gr.Markdown("# FrameLang Playground\nDescribe a task contract, send it to a configured model adapter, and inspect the runtime's validation decision. This demo does not guarantee correctness or security.")
    spec = gr.Code(label="FrameLang .fl contract", language="python", value=DEFAULT_SPEC, lines=18)
    question = gr.Textbox(label="Input data", placeholder="What is FrameLang?", lines=3)
    run = gr.Button("Run contract", variant="primary")
    output = gr.JSON(label="FrameLang result")
    run.click(run_contract, inputs=[spec, question], outputs=output)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")))
