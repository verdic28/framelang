"""Optional adapter for an already-loaded Hugging Face Transformers model.

This module imports neither torch nor transformers at import time. Install the
``transformers`` extra and pass a model/tokenizer loaded by the application. A per-call
``logits_processor_factory(prompt_length)`` can attach model-specific decoding controls.
"""
from __future__ import annotations
import time
from typing import Callable
from .base import GenerationRequest, GenerationResponse
from ..errors import AdapterError

class TransformersAdapter:
    def __init__(self, model, tokenizer, model_name: str | None = None, logits_processor_factory: Callable[[int], object] | None = None):
        self.model = model
        self.tokenizer = tokenizer
        self._model_name = model_name or getattr(getattr(model, "config", None), "_name_or_path", "transformers-model")
        self.logits_processor_factory = logits_processor_factory

    @property
    def model_name(self) -> str:
        return str(self._model_name)

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        try:
            import torch  # optional dependency, loaded only when this adapter is called
            messages = [
                {"role": "system", "content": request.system_prompt},
                {"role": "user", "content": request.user_prompt},
            ]
            try:
                rendered = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            except (AttributeError, TypeError):
                rendered = request.system_prompt + "\n\n" + request.user_prompt
            inputs = self.tokenizer(rendered, return_tensors="pt")
            device = getattr(self.model, "device", None)
            if device is None:
                device = self.model.get_input_embeddings().weight.device
            inputs = {k: v.to(device) for k, v in inputs.items()}
            prompt_len = inputs["input_ids"].shape[-1]
            pad_id = self.tokenizer.pad_token_id
            if pad_id is None:
                pad_id = self.tokenizer.eos_token_id
            if pad_id is None:
                raise AdapterError("tokenizer must define pad_token_id or eos_token_id")
            kwargs = {
                "max_new_tokens": request.max_output_tokens,
                "do_sample": request.temperature > 0,
                "pad_token_id": pad_id,
            }
            if request.temperature > 0:
                kwargs["temperature"] = request.temperature
                kwargs["top_p"] = request.top_p
            reserved = {
                "input_ids", "attention_mask", "max_length", "max_new_tokens",
                "min_new_tokens", "do_sample", "temperature", "top_p",
                "pad_token_id", "logits_processor", "stopping_criteria",
                "streamer", "num_return_sequences",
            }
            conflicts = reserved.intersection(request.native_options)
            if conflicts:
                raise AdapterError(f"native_options cannot override Transformers contract fields: {', '.join(sorted(conflicts))}")
            kwargs.update(dict(request.native_options))
            if self.logits_processor_factory is not None:
                from transformers import LogitsProcessorList
                processor = self.logits_processor_factory(prompt_len)
                processors = list(processor) if isinstance(processor, (list, tuple)) else [processor]
                kwargs["logits_processor"] = LogitsProcessorList(processors)
            started = time.perf_counter()
            previous_training_state = getattr(self.model, "training", None)
            self.model.eval()
            try:
                # fork_rng restores the caller's RNG state after seeded generation.
                devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
                with torch.random.fork_rng(devices=devices):
                    if request.seed is not None:
                        torch.manual_seed(request.seed)
                    with torch.inference_mode():
                        output = self.model.generate(**inputs, **kwargs)
            finally:
                if previous_training_state is not None:
                    self.model.train(bool(previous_training_state))
            generated = output[0][prompt_len:]
            text = self.tokenizer.decode(generated, skip_special_tokens=True)
            return GenerationResponse(
                text=text, model=self.model_name, input_tokens=int(prompt_len), output_tokens=int(generated.shape[-1]),
                latency_seconds=time.perf_counter() - started,
                metadata={"backend": "transformers", "device": str(device)},
            )
        except ImportError as exc:
            raise AdapterError("TransformersAdapter requires the optional 'transformers' extra") from exc
        except Exception as exc:
            raise AdapterError(f"Transformers generation failed: {type(exc).__name__}: {exc}") from exc
