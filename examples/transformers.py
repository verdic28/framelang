"""Adapter example: load any compatible causal LM with Transformers yourself."""
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from framelang import FrameLangEngine, parse_task
from framelang.adapters import SoftThinkBudget, TransformersAdapter

model_id = "Qwen/Qwen3-8B"  # replace with a model compatible with your hardware
# Configure device_map, dtype, quantization and trust_remote_code policy yourself.
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto")
task = parse_task(Path(__file__).with_name("quickstart.fl").read_text(encoding="utf-8"))
# Optional marker-aware soft landing for models/tokenizers that visibly emit
# <think> ... </think>. If the opening marker is never generated, it is a no-op.
# This is NOT a universal private-reasoning budget for API-only providers.
adapter = TransformersAdapter(
    model,
    tokenizer,
    logits_processor_factory=lambda prompt_len: SoftThinkBudget(
        tokenizer, prompt_len, max_think_tokens=1050
    ),
)
result = FrameLangEngine(adapter).run(task, "Invoice INV-204. Total INR 1,250.")
print(result.to_dict())
raise SystemExit(0 if result.passed else 1)
