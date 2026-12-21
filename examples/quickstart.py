"""Runnable CPU-only demonstration; no model, API key or network required."""
from pathlib import Path
from framelang import FrameLangEngine, parse_task
from framelang.adapters import CallableAdapter, GenerationResponse

source = Path(__file__).with_name("quickstart.fl").read_text(encoding="utf-8")
task = parse_task(source)

# Swap this function for any ModelAdapter implementation. Here the deterministic
# fake model demonstrates parsing, orchestration, extraction and validation only.
def fake_model(request):
    return GenerationResponse(
        text=(
            '<<<FL_OUT_BEGIN>>>\n'
            '{"invoice_number":"INV-204","currency":"INR","total":1250.0}'
            '\n<<<FL_OUT_END>>>'
        ),
        model="cpu-demo-model",
        output_tokens=18,
    )

engine = FrameLangEngine(CallableAdapter(fake_model, model_name="cpu-demo-model"))
result = engine.run(task, user_input="Invoice INV-204. Total INR 1,250.")
print(result.to_dict())
if not result.passed:
    raise SystemExit(1)
