"""Adapter for a user-supplied Python callable; useful for tests and custom SDKs."""
from __future__ import annotations
from typing import Callable
from .base import GenerationRequest, GenerationResponse
from ..errors import AdapterError

class CallableAdapter:
    def __init__(self, function: Callable[[GenerationRequest], str | GenerationResponse], model_name: str = "callable"):
        if not callable(function):
            raise TypeError("function must be callable")
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string")
        self._function = function
        self._model_name = model_name

    @property
    def model_name(self) -> str:
        return self._model_name

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        try:
            result = self._function(request)
        except AdapterError:
            raise
        except Exception as exc:
            raise AdapterError(f"callable adapter failed: {type(exc).__name__}: {exc}") from exc
        if isinstance(result, GenerationResponse):
            return result
        if isinstance(result, str):
            return GenerationResponse(text=result, model=self.model_name)
        raise AdapterError("callable adapter must return str or GenerationResponse")
